#!/usr/bin/env python3
"""SHA-256 verified ML model & 3D field asset catalog sync for Theia (Python 3.14+ stdlib only)."""

from collections.abc import Callable, Sequence
import hashlib
import json
import os
import shutil
import stat
import tempfile
from typing import Any
import urllib.error
import urllib.parse
import urllib.request
import zipfile


CATALOG_REL_PATH = os.path.join("core", "data", "model_catalog.json")
CATALOG_SCHEMA_VERSION = 1
SHA256_HEX_LEN = 64
SHA256_SHORT_PREFIX_LEN = 12
DOWNLOAD_CHUNK_BYTES = 256 * 1024
DEFAULT_SYNC_TIMEOUT_S = 30.0
AUTO_SYNC_CONNECT_TIMEOUT_S = 3.0
MAX_ZIP_EXTRACT_FILES = 256
MAX_ZIP_EXTRACT_BYTES = 512 * 1024 * 1024  # 512 MiB zip-bomb safety cap.
BYTES_PER_MIB = 1024.0 * 1024.0
COMPACT_MIB_THRESHOLD = 10.0
MIN_PRINTABLE_ASCII = 0x21
MAX_PRINTABLE_ASCII = 0x7E
DEFAULT_ASSET_BASE_REL = os.path.join(".config", "frc-vision")
ALLOWED_TARGET_DIRS = frozenset({"models", "fields"})
ALLOWED_KINDS = frozenset({"ml_depth", "ml_object", "field_3d"})
ALLOWED_MODEL_EXTENSIONS = (".mlpackage", ".mlmodelc", ".mlmodel", ".onnx")
ALLOWED_FIELD_EXTENSIONS = (".glb",)
HTTP_USER_AGENT = "theia-vision-cli/1.0"
MODE_FILE_PUBLIC = 0o644
ZIP_SYMLINK_MODE = stat.S_IFLNK
ZIP_MODE_MASK = 0o170000
ZIP_EXTERNAL_ATTR_MODE_SHIFT = 16


def default_models_dir(home: str | None = None) -> str:
    base = home if home is not None else os.path.expanduser("~")
    return os.path.join(base, DEFAULT_ASSET_BASE_REL, "models")


def default_fields_dir(home: str | None = None) -> str:
    base = home if home is not None else os.path.expanduser("~")
    return os.path.join(base, DEFAULT_ASSET_BASE_REL, "fields")


def resolve_catalog_path(repo_dir: str) -> str:
    if repo_dir:
        return os.path.join(repo_dir, CATALOG_REL_PATH)
    here = os.path.dirname(os.path.realpath(__file__))
    return os.path.join(os.path.dirname(here), CATALOG_REL_PATH)


def is_valid_sha256_hex(hex_digest: str) -> bool:
    if not isinstance(hex_digest, str) or len(hex_digest) != SHA256_HEX_LEN:
        return False
    return all(c in "0123456789abcdef" for c in hex_digest)


def is_safe_asset_name(name: str, target_dir: str) -> bool:
    if not isinstance(name, str) or not name or name in (".", ".."):
        return False
    if name.startswith(".") or name.startswith("-") or ".." in name:
        return False
    if any(ch in name for ch in ("/", "\\", ":", "\x00")) or any(
        ord(c) < MIN_PRINTABLE_ASCII or ord(c) > MAX_PRINTABLE_ASCII for c in name
    ):
        return False
    lower = name.lower()
    if target_dir == "models":
        return lower.endswith(ALLOWED_MODEL_EXTENSIONS)
    if target_dir == "fields":
        return lower.endswith(ALLOWED_FIELD_EXTENSIONS)
    return False


def is_safe_rel_path(rel_path: str) -> bool:
    if not isinstance(rel_path, str) or not rel_path:
        return False
    if rel_path.startswith("/") or rel_path.endswith("/"):
        return False
    if any(ch in rel_path for ch in ("\\", ":", "\x00")) or any(
        ord(c) < MIN_PRINTABLE_ASCII or ord(c) > MAX_PRINTABLE_ASCII for c in rel_path
    ):
        return False
    parts = rel_path.split("/")
    return all(part not in ("", ".", "..") for part in parts)


def is_allowed_download_url(url: str, *, allow_http_localhost: bool = False) -> bool:
    if not isinstance(url, str) or not url:
        return False
    if any(ord(c) < MIN_PRINTABLE_ASCII or ord(c) > MAX_PRINTABLE_ASCII for c in url):
        return False
    parsed = urllib.parse.urlsplit(url)
    if parsed.username is not None or parsed.password is not None:
        return False
    if not parsed.hostname or not parsed.path or parsed.path == "/":
        return False
    if parsed.scheme == "https":
        return True
    if allow_http_localhost and parsed.scheme == "http" and parsed.hostname in ("127.0.0.1", "localhost"):
        return True
    return False


def validate_catalog(doc: Any, *, allow_http_localhost: bool = False) -> dict[str, Any]:
    if not isinstance(doc, dict):
        raise ValueError("model catalog root must be a JSON object")
    if doc.get("schema_version") != CATALOG_SCHEMA_VERSION:
        raise ValueError(f"unsupported model catalog schema_version: {doc.get('schema_version')!r}")
    assets = doc.get("assets")
    if not isinstance(assets, list):
        raise ValueError("model catalog missing 'assets' list")

    seen_ids: set[str] = set()
    seen_targets: set[tuple[str, str]] = set()
    validated_assets: list[dict[str, Any]] = []

    for idx, entry in enumerate(assets):
        if not isinstance(entry, dict):
            raise ValueError(f"model catalog assets[{idx}] must be an object")
        asset_id = entry.get("id")
        name = entry.get("name")
        kind = entry.get("kind")
        target_dir = entry.get("target_dir")
        size_bytes = entry.get("size_bytes")
        default_sync = entry.get("default_sync")

        if not isinstance(asset_id, str) or not asset_id:
            raise ValueError(f"model catalog assets[{idx}] missing valid id")
        if kind not in ALLOWED_KINDS:
            raise ValueError(f"model catalog asset {asset_id!r} has invalid kind {kind!r}")
        if target_dir not in ALLOWED_TARGET_DIRS:
            raise ValueError(f"model catalog asset {asset_id!r} has invalid target_dir {target_dir!r}")
        if (kind == "field_3d") != (target_dir == "fields"):
            raise ValueError(f"model catalog asset {asset_id!r} kind/target_dir mismatch")
        if not is_safe_asset_name(str(name or ""), target_dir):
            raise ValueError(f"model catalog asset {asset_id!r} has unsafe name {name!r}")
        if not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes <= 0:
            raise ValueError(f"model catalog asset {asset_id!r} has invalid size_bytes")
        if not isinstance(default_sync, bool):
            raise ValueError(f"model catalog asset {asset_id!r} missing boolean default_sync")
        if asset_id in seen_ids:
            raise ValueError(f"duplicate model catalog asset id {asset_id!r}")
        if (target_dir, name) in seen_targets:
            raise ValueError(f"duplicate model catalog target {target_dir}/{name}")
        seen_ids.add(asset_id)
        seen_targets.add((target_dir, name))

        has_direct = "url" in entry or "sha256" in entry
        has_archive = "archive_url" in entry or "archive_sha256" in entry or "archive_size_bytes" in entry
        has_files = "files" in entry
        if sum(1 for x in (has_direct, has_archive, has_files) if x) != 1:
            raise ValueError(f"model catalog asset {asset_id!r} must specify exactly one source")

        if has_direct:
            if not is_allowed_download_url(str(entry.get("url") or ""), allow_http_localhost=allow_http_localhost):
                raise ValueError(f"model catalog asset {asset_id!r} has disallowed url")
            if not is_valid_sha256_hex(str(entry.get("sha256") or "")):
                raise ValueError(f"model catalog asset {asset_id!r} has invalid sha256")
        elif has_archive:
            if not is_allowed_download_url(
                str(entry.get("archive_url") or ""), allow_http_localhost=allow_http_localhost
            ):
                raise ValueError(f"model catalog asset {asset_id!r} has disallowed archive_url")
            if not is_valid_sha256_hex(str(entry.get("archive_sha256") or "")):
                raise ValueError(f"model catalog asset {asset_id!r} has invalid archive_sha256")
            asize = entry.get("archive_size_bytes")
            if not isinstance(asize, int) or isinstance(asize, bool) or asize <= 0:
                raise ValueError(f"model catalog asset {asset_id!r} has invalid archive_size_bytes")
        else:
            files = entry.get("files")
            if not isinstance(files, list) or not files:
                raise ValueError(f"model catalog asset {asset_id!r} files must be a non-empty list")
            seen_rels: set[str] = set()
            for fobj in files:
                if not isinstance(fobj, dict):
                    raise ValueError(f"model catalog asset {asset_id!r} has non-object file entry")
                rel = fobj.get("rel_path")
                if not is_safe_rel_path(str(rel or "")) or rel in seen_rels:
                    raise ValueError(f"model catalog asset {asset_id!r} has unsafe or duplicate rel_path {rel!r}")
                seen_rels.add(rel)
                if not is_allowed_download_url(
                    str(fobj.get("url") or ""), allow_http_localhost=allow_http_localhost
                ):
                    raise ValueError(f"model catalog asset {asset_id!r} has disallowed file url")
                if not is_valid_sha256_hex(str(fobj.get("sha256") or "")):
                    raise ValueError(f"model catalog asset {asset_id!r} has invalid file sha256")
                fsize = fobj.get("size_bytes")
                if not isinstance(fsize, int) or isinstance(fsize, bool) or fsize <= 0:
                    raise ValueError(f"model catalog asset {asset_id!r} has invalid file size_bytes")

        validated_assets.append(entry)

    return {"schema_version": CATALOG_SCHEMA_VERSION, "assets": validated_assets}


def load_catalog(repo_dir: str, *, allow_http_localhost: bool = False) -> dict[str, Any]:
    path = resolve_catalog_path(repo_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"model catalog not found at {path}")
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    return validate_catalog(doc, allow_http_localhost=allow_http_localhost)


def resolve_entry_path(entry: dict[str, Any], models_dir: str, fields_dir: str) -> str:
    root = fields_dir if entry["target_dir"] == "fields" else models_dir
    return os.path.join(root, entry["name"])


def compute_file_sha256(path: str) -> str:
    if os.path.islink(path) or not os.path.isfile(path):
        raise ValueError(f"refusing to hash missing or symlink file: {path}")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(DOWNLOAD_CHUNK_BYTES)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _is_non_symlink_regular_under_root(root: str, rel_path: str) -> bool:
    cur = root
    parts = rel_path.split("/")
    for idx, seg in enumerate(parts):
        cur = os.path.join(cur, seg)
        if os.path.islink(cur) or not os.path.exists(cur):
            return False
        if idx == len(parts) - 1:
            return os.path.isfile(cur) and os.path.getsize(cur) > 0
        if not os.path.isdir(cur):
            return False
    return False


def is_entry_installed(entry: dict[str, Any], models_dir: str, fields_dir: str) -> bool:
    target = resolve_entry_path(entry, models_dir, fields_dir)
    if os.path.islink(target) or not os.path.exists(target):
        return False
    if "url" in entry:
        return os.path.isfile(target) and os.path.getsize(target) > 0
    if "files" in entry:
        if not os.path.isdir(target):
            return False
        return all(_is_non_symlink_regular_under_root(target, f["rel_path"]) for f in entry["files"])
    # archive_url
    lower = entry["name"].lower()
    if lower.endswith(".mlpackage"):
        return os.path.isdir(target) and _is_non_symlink_regular_under_root(target, "Manifest.json")
    if lower.endswith(".mlmodelc"):
        return os.path.isdir(target) and bool(os.listdir(target))
    return os.path.isfile(target) and os.path.getsize(target) > 0


def verify_entry_integrity(entry: dict[str, Any], models_dir: str, fields_dir: str) -> tuple[bool, str]:
    if not is_entry_installed(entry, models_dir, fields_dir):
        return False, "not installed"
    target = resolve_entry_path(entry, models_dir, fields_dir)
    if "url" in entry:
        actual = compute_file_sha256(target)
        if actual != entry["sha256"]:
            return (
                False,
                f"sha256 mismatch (expected {entry['sha256'][:SHA256_SHORT_PREFIX_LEN]}..., "
                f"got {actual[:SHA256_SHORT_PREFIX_LEN]}...)",
            )
        return True, "ok (sha256 verified)"
    if "files" in entry:
        for fobj in entry["files"]:
            fpath = os.path.join(target, *fobj["rel_path"].split("/"))
            actual = compute_file_sha256(fpath)
            if actual != fobj["sha256"]:
                return (
                    False,
                    f"{fobj['rel_path']} sha256 mismatch "
                    f"(expected {fobj['sha256'][:SHA256_SHORT_PREFIX_LEN]}..., "
                    f"got {actual[:SHA256_SHORT_PREFIX_LEN]}...)",
                )
        return True, "ok (all bundle files sha256 verified)"
    return True, "ok (bundle present)"


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Fail-closed redirect handler validating destination URL before connecting."""

    def __init__(self, *, allow_http_localhost: bool) -> None:
        super().__init__()
        self._allow_http_localhost = allow_http_localhost

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[override]
        target = urllib.parse.urljoin(req.full_url, newurl)
        if not is_allowed_download_url(
            target, allow_http_localhost=self._allow_http_localhost
        ):
            raise ValueError(f"disallowed redirect URL: {target}")
        return super().redirect_request(req, fp, code, msg, headers, target)


def _download_verified_file(
    url: str,
    expected_sha256: str,
    dst_path: str,
    *,
    timeout_s: float,
    allow_http_localhost: bool = False,
) -> int:
    if not is_allowed_download_url(url, allow_http_localhost=allow_http_localhost):
        raise ValueError(f"disallowed download URL: {url}")
    if not is_valid_sha256_hex(expected_sha256):
        raise ValueError(f"invalid expected sha256: {expected_sha256}")

    parent = os.path.dirname(dst_path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(dst_path)}.tmp.", dir=parent)
    total_bytes = 0
    try:
        hasher = hashlib.sha256()
        req = urllib.request.Request(url, headers={"User-Agent": HTTP_USER_AGENT})
        parsed = urllib.parse.urlsplit(url)
        handlers: list[urllib.request.BaseHandler] = [
            _SafeRedirectHandler(allow_http_localhost=allow_http_localhost)
        ]
        if allow_http_localhost and parsed.hostname in ("127.0.0.1", "localhost"):
            handlers.append(urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*handlers)
        os.fchmod(fd, MODE_FILE_PUBLIC)
        with os.fdopen(fd, "wb") as out_f:
            fd = -1
            with opener.open(req, timeout=timeout_s) as resp:
                final_url = resp.geturl()
                if final_url and not is_allowed_download_url(
                    final_url, allow_http_localhost=allow_http_localhost
                ):
                    raise ValueError(f"disallowed redirect URL: {final_url}")
                while True:
                    chunk = resp.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    hasher.update(chunk)
                    out_f.write(chunk)
                    total_bytes += len(chunk)
            out_f.flush()
            os.fsync(out_f.fileno())
        actual = hasher.hexdigest()
        if actual != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {os.path.basename(dst_path)}: expected {expected_sha256}, got {actual}"
            )
        os.replace(tmp_path, dst_path)
        tmp_path = ""
        return total_bytes
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def _safe_extract_zip(zip_path: str, staging_dir: str, expected_root_name: str) -> str:
    """Safely extract zip archive with zip-slip, symlink, and zip-bomb checks."""
    extracted_files = 0
    declared_bytes = 0
    total_written_bytes = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        infos = zf.infolist()
        if not infos:
            raise ValueError("archive is empty")
        for info in infos:
            raw_name = info.filename
            if raw_name.endswith("/"):
                rel_check = raw_name.rstrip("/")
                if rel_check and not is_safe_rel_path(rel_check):
                    raise ValueError(f"unsafe directory path in zip: {raw_name!r}")
                continue
            if not is_safe_rel_path(raw_name):
                raise ValueError(f"unsafe member path in zip: {raw_name!r}")
            unix_mode = (info.external_attr >> ZIP_EXTERNAL_ATTR_MODE_SHIFT) & ZIP_MODE_MASK
            if unix_mode == ZIP_SYMLINK_MODE:
                raise ValueError(f"refusing symlink member in zip: {raw_name!r}")
            extracted_files += 1
            if extracted_files > MAX_ZIP_EXTRACT_FILES:
                raise ValueError(f"archive exceeds maximum file count ({MAX_ZIP_EXTRACT_FILES})")
            declared_bytes += info.file_size
            if declared_bytes > MAX_ZIP_EXTRACT_BYTES:
                raise ValueError("archive exceeds maximum uncompressed size limit")

            parts = raw_name.split("/")
            out_path = os.path.join(staging_dir, *parts)
            real_staging = os.path.realpath(staging_dir)
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            real_out = os.path.realpath(out_path)
            if real_out == real_staging or os.path.commonpath([real_staging, real_out]) != real_staging:
                raise ValueError(f"zip-slip escape detected: {raw_name!r}")

            with zf.open(info, "r") as src_f, open(out_path, "wb") as dst_f:
                while True:
                    chunk = src_f.read(DOWNLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_written_bytes += len(chunk)
                    if total_written_bytes > MAX_ZIP_EXTRACT_BYTES:
                        raise ValueError("archive exceeds maximum uncompressed size limit")
                    dst_f.write(chunk)

    nested_root = os.path.join(staging_dir, expected_root_name)
    if os.path.exists(nested_root) and not os.path.islink(nested_root):
        return nested_root
    # Fallback: if archive extracted bundle contents directly at staging root.
    if expected_root_name.lower().endswith(".mlpackage") and os.path.isfile(
        os.path.join(staging_dir, "Manifest.json")
    ):
        return staging_dir
    raise ValueError(f"archive did not contain expected bundle root {expected_root_name!r}")


def _atomic_replace_dir(src_dir: str, dst_dir: str) -> None:
    parent = os.path.dirname(dst_dir)
    os.makedirs(parent, exist_ok=True)
    backup = ""
    if os.path.lexists(dst_dir):
        backup = tempfile.mkdtemp(prefix=f".{os.path.basename(dst_dir)}.old.", dir=parent)
        os.rmdir(backup)
        os.replace(dst_dir, backup)
    try:
        os.replace(src_dir, dst_dir)
    except Exception:
        if backup and os.path.exists(backup) and not os.path.exists(dst_dir):
            os.replace(backup, dst_dir)
        raise
    if backup and os.path.lexists(backup):
        if os.path.isdir(backup) and not os.path.islink(backup):
            shutil.rmtree(backup, ignore_errors=True)
        else:
            try:
                os.unlink(backup)
            except OSError:
                pass


def sync_catalog_entry(
    entry: dict[str, Any],
    models_dir: str,
    fields_dir: str,
    *,
    timeout_s: float = DEFAULT_SYNC_TIMEOUT_S,
    allow_http_localhost: bool = False,
) -> str:
    """Download, SHA-256 verify, and atomically install a single catalog entry."""
    target = resolve_entry_path(entry, models_dir, fields_dir)
    target_root = os.path.dirname(target)
    os.makedirs(target_root, exist_ok=True)

    if "url" in entry:
        _download_verified_file(
            entry["url"],
            entry["sha256"],
            target,
            timeout_s=timeout_s,
            allow_http_localhost=allow_http_localhost,
        )
        return target

    if "files" in entry:
        staging = tempfile.mkdtemp(prefix=f".{entry['name']}.staging.", dir=target_root)
        try:
            for fobj in entry["files"]:
                rel_dst = os.path.join(staging, *fobj["rel_path"].split("/"))
                _download_verified_file(
                    fobj["url"],
                    fobj["sha256"],
                    rel_dst,
                    timeout_s=timeout_s,
                    allow_http_localhost=allow_http_localhost,
                )
            _atomic_replace_dir(staging, target)
            staging = ""
            return target
        finally:
            if staging and os.path.exists(staging):
                shutil.rmtree(staging, ignore_errors=True)

    # Zip archive entry.
    staging = tempfile.mkdtemp(prefix=f".{entry['name']}.staging.", dir=target_root)
    zip_tmp = os.path.join(staging, "archive.zip")
    extract_dir = os.path.join(staging, "extracted")
    os.makedirs(extract_dir, exist_ok=True)
    try:
        _download_verified_file(
            entry["archive_url"],
            entry["archive_sha256"],
            zip_tmp,
            timeout_s=timeout_s,
            allow_http_localhost=allow_http_localhost,
        )
        bundle_root = _safe_extract_zip(zip_tmp, extract_dir, entry["name"])
        if os.path.isdir(bundle_root):
            _atomic_replace_dir(bundle_root, target)
        else:
            os.replace(bundle_root, target)
        return target
    finally:
        if os.path.exists(staging):
            shutil.rmtree(staging, ignore_errors=True)


def select_catalog_entries(
    catalog: dict[str, Any],
    *,
    all_assets: bool = False,
    ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    assets = catalog["assets"]
    if ids:
        by_id = {e["id"]: e for e in assets}
        by_name = {e["name"]: e for e in assets}
        selected: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw in ids:
            entry = by_id.get(raw) or by_name.get(raw)
            if entry is None:
                valid = ", ".join(e["id"] for e in assets)
                raise ValueError(f"unknown catalog asset {raw!r}; available IDs: {valid}")
            if entry["id"] not in seen:
                seen.add(entry["id"])
                selected.append(entry)
        return selected
    if all_assets:
        return list(assets)
    return [e for e in assets if e["default_sync"]]


def format_size_mib(size_bytes: int) -> str:
    mib = size_bytes / BYTES_PER_MIB
    if mib >= COMPACT_MIB_THRESHOLD:
        return f"{mib:.1f} MiB"
    return f"{mib:.2f} MiB"


def sync_catalog(
    catalog: dict[str, Any],
    models_dir: str,
    fields_dir: str,
    *,
    all_assets: bool = False,
    ids: Sequence[str] | None = None,
    offline_check: bool = False,
    timeout_s: float = DEFAULT_SYNC_TIMEOUT_S,
    best_effort: bool = False,
    allow_http_localhost: bool = False,
    log_fn: Callable[[str], None] | None = None,
    warn_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Sync selected catalog assets into models_dir/fields_dir."""
    entries = select_catalog_entries(catalog, all_assets=all_assets, ids=ids)
    installed: list[str] = []
    downloaded: list[str] = []
    missing: list[str] = []
    errors: dict[str, str] = {}

    for entry in entries:
        aid = entry["id"]
        if offline_check:
            ok, detail = verify_entry_integrity(entry, models_dir, fields_dir)
            if ok:
                installed.append(aid)
                if log_fn:
                    log_fn(f"  [ok]      {aid} ({entry['name']}) — {detail}")
            else:
                missing.append(aid)
                errors[aid] = detail
                if warn_fn:
                    warn_fn(f"  [missing] {aid} ({entry['name']}) — {detail}")
            continue

        if is_entry_installed(entry, models_dir, fields_dir):
            installed.append(aid)
            continue

        if log_fn:
            log_fn(f"downloading {entry['name']} ({format_size_mib(entry['size_bytes'])})...")
        try:
            sync_catalog_entry(
                entry,
                models_dir,
                fields_dir,
                timeout_s=timeout_s,
                allow_http_localhost=allow_http_localhost,
            )
            downloaded.append(aid)
            if log_fn:
                log_fn(f"  installed {entry['name']} (SHA-256 verified)")
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, zipfile.BadZipFile) as exc:
            errors[aid] = str(exc)
            missing.append(aid)
            if best_effort:
                if warn_fn:
                    warn_fn(
                        f"asset auto-sync skipped for {entry['name']} (offline or unavailable: {exc}); "
                        "run `./vision models sync` when online"
                    )
            else:
                raise RuntimeError(f"failed to sync {aid} ({entry['name']}): {exc}") from exc

    return {
        "ok": len(missing) == 0 and len(errors) == 0,
        "installed": installed,
        "downloaded": downloaded,
        "missing": missing,
        "errors": errors,
    }


def auto_sync_default_assets(
    repo_dir: str,
    *,
    models_dir: str | None = None,
    fields_dir: str | None = None,
    timeout_s: float = AUTO_SYNC_CONNECT_TIMEOUT_S,
    allow_http_localhost: bool = False,
    log_fn: Callable[[str], None] | None = None,
    warn_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Best-effort fast-fail sync of missing default_sync assets for local dev/run."""
    catalog_path = resolve_catalog_path(repo_dir)
    if not os.path.isfile(catalog_path):
        return {"ok": True, "installed": [], "downloaded": [], "missing": [], "errors": {}}
    mdir = models_dir if models_dir is not None else default_models_dir()
    fdir = fields_dir if fields_dir is not None else default_fields_dir()
    try:
        catalog = load_catalog(repo_dir, allow_http_localhost=allow_http_localhost)
    except (OSError, ValueError) as exc:
        if warn_fn:
            warn_fn(f"model catalog invalid ({exc}); skipping automatic asset sync")
        return {"ok": False, "installed": [], "downloaded": [], "missing": [], "errors": {"catalog": str(exc)}}
    return sync_catalog(
        catalog,
        mdir,
        fdir,
        all_assets=False,
        ids=None,
        offline_check=False,
        timeout_s=timeout_s,
        best_effort=True,
        allow_http_localhost=allow_http_localhost,
        log_fn=log_fn,
        warn_fn=warn_fn,
    )
