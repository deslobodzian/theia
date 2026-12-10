#!/usr/bin/env python3
"""Guards against loading dev_dependency repos from public vision BUILD/.bzl files.

Runs under Python 3.9+ (stdlib-only) both inside Bazel sandboxed runfiles
(`bazel test //deploy:downstream_module_guard_test`) and via direct CLI
execution from any working directory (`python3 deploy/downstream_module_guard_test.py`).
"""

import argparse
import ast
import os
import pathlib
import sys
import tempfile
import unittest
from typing import Dict, List, Optional, Sequence, Set, Tuple

# Minimum number of public BUILD / *.BUILD.bazel files expected in this repository.
MIN_EXPECTED_PUBLIC_BUILD_FILES = 9

# Expected dev_dependency repositories declared in root MODULE.bazel.
EXPECTED_DEV_REPOS: Tuple[str, ...] = (
    "googletest",
    "python_3_14",
    "rules_python",
    "vision_pip",
)

# Intentional repo-relative exclusions: dev-only test harnesses and isolated nested modules.
EXCLUDED_PREFIXES: Tuple[Tuple[str, ...], ...] = (
    ("adapters", "networktables", "interop"),
    ("adapters", "talos"),
    ("third_party", "gpu-apriltags"),
)

# Directories never containing authored public Bazel packages.
SKIP_DIR_NAMES = frozenset({".git", "__pycache__", "node_modules", "dist"})
SKIP_DIR_PREFIXES: Tuple[str, ...] = ("bazel-",)

# Starlark build / extension file names checked by this guard.
BUILD_EXACT_NAMES = frozenset({"BUILD", "BUILD.bazel"})
EXTRA_STARLARK_SUFFIXES: Tuple[str, ...] = (".BUILD", ".BUILD.bazel", ".bzl")


def is_excluded_relpath(rel_parts: Tuple[str, ...]) -> bool:
    for prefix in EXCLUDED_PREFIXES:
        if rel_parts[: len(prefix)] == prefix:
            return True
    return False


def is_guarded_starlark_filename(filename: str) -> bool:
    if filename in BUILD_EXACT_NAMES:
        return True
    return any(filename.endswith(suffix) and len(filename) > len(suffix) for suffix in EXTRA_STARLARK_SUFFIXES)


def find_dev_repos(module_bazel_path: pathlib.Path) -> Set[str]:
    """Parse root MODULE.bazel and return all repo names marked dev_dependency = True."""
    tree = ast.parse(module_bazel_path.read_text(encoding="utf-8"), filename=str(module_bazel_path))
    dev_repos: Set[str] = set()
    dev_ext_vars: Set[str] = set()

    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id == "bazel_dep":
                kw = {k.arg: k.value for k in call.keywords}
                if (
                    isinstance(kw.get("dev_dependency"), ast.Constant)
                    and kw["dev_dependency"].value is True
                ):
                    for key in ("repo_name", "name"):
                        val = kw.get(key)
                        if isinstance(val, ast.Constant) and isinstance(val.value, str):
                            dev_repos.add(val.value)
                            break
            elif isinstance(call.func, ast.Name) and call.func.id == "use_repo":
                if call.args and isinstance(call.args[0], ast.Name):
                    if call.args[0].id in dev_ext_vars:
                        for arg in call.args[1:]:
                            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                                dev_repos.add(arg.value)
                        for kw_arg in call.keywords:
                            if kw_arg.arg:
                                dev_repos.add(kw_arg.arg)
        elif isinstance(node, ast.Assign) and isinstance(node.value, ast.Call):
            call = node.value
            if isinstance(call.func, ast.Name) and call.func.id == "use_extension":
                kw = {k.arg: k.value for k in call.keywords}
                if (
                    isinstance(kw.get("dev_dependency"), ast.Constant)
                    and kw["dev_dependency"].value is True
                ):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            dev_ext_vars.add(target.id)
    return dev_repos


def _extract_loaded_repo(label: str) -> Optional[str]:
    """Extract apparent or canonical repo name from a Starlark load() label."""
    if not label.startswith("@"):
        return None
    rest = label.lstrip("@")
    if not rest:
        return None
    # Handle @repo//pkg:file.bzl, @@repo//pkg:file.bzl, and @repo:file.bzl.
    repo = rest.split("/", 1)[0].split(":", 1)[0]
    return repo or None


def find_forbidden_loads(
    starlark_path: pathlib.Path,
    rel_posix: str,
    dev_repos: Set[str],
) -> List[str]:
    """Return human-readable errors for any forbidden dev_dependency load() in starlark_path."""
    try:
        tree = ast.parse(starlark_path.read_text(encoding="utf-8"), filename=rel_posix)
    except (OSError, SyntaxError) as exc:
        return [f"{rel_posix}: failed to parse Starlark ({exc})"]

    errors: List[str] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if not (isinstance(node.func, ast.Name) and node.func.id == "load" and node.args):
            continue
        arg0 = node.args[0]
        if not (isinstance(arg0, ast.Constant) and isinstance(arg0.value, str)):
            continue
        label = arg0.value
        repo = _extract_loaded_repo(label)
        if repo and repo in dev_repos:
            lineno = getattr(node, "lineno", 0)
            loc = f"{rel_posix}:{lineno}" if lineno else rel_posix
            errors.append(f"{loc}: loads dev_dependency repo '@{repo}' via {label!r}")
    return errors


def _discover_from_directory(root: pathlib.Path) -> Tuple[Optional[pathlib.Path], Dict[str, pathlib.Path]]:
    """Walk a workspace or runfiles directory tree safely without following directory symlinks."""
    module_file = root / "MODULE.bazel"
    found_module: Optional[pathlib.Path] = module_file if module_file.is_file() else None
    discovered: Dict[str, pathlib.Path] = {}

    for dirpath, dirnames, filenames in os.walk(str(root), followlinks=False):
        rel_dir = os.path.relpath(dirpath, str(root))
        rel_parts: Tuple[str, ...] = () if rel_dir == "." else tuple(pathlib.PurePath(rel_dir).parts)

        pruned: List[str] = []
        for dn in sorted(dirnames):
            if dn in SKIP_DIR_NAMES or any(dn.startswith(p) for p in SKIP_DIR_PREFIXES):
                continue
            cand_parts = rel_parts + (dn,)
            if is_excluded_relpath(cand_parts):
                continue
            pruned.append(dn)
        dirnames[:] = pruned

        for fn in sorted(filenames):
            if not is_guarded_starlark_filename(fn):
                continue
            file_parts = rel_parts + (fn,)
            if is_excluded_relpath(file_parts):
                continue
            full_path = pathlib.Path(dirpath) / fn
            if full_path.is_file():
                rel_posix = "/".join(file_parts)
                discovered[rel_posix] = full_path

    return found_module, discovered


def _discover_from_runfiles_manifest(
    manifest_path: pathlib.Path,
    workspace_names: Sequence[str],
) -> Tuple[Optional[pathlib.Path], Dict[str, pathlib.Path]]:
    """Discover MODULE.bazel and public BUILD/.bzl files from a Bazel runfiles manifest."""
    if not manifest_path.is_file():
        return None, {}
    prefixes = tuple(f"{ws}/" for ws in workspace_names if ws)
    found_module: Optional[pathlib.Path] = None
    discovered: Dict[str, pathlib.Path] = {}

    for raw_line in manifest_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or " " not in line:
            continue
        logical, physical = line.split(" ", 1)
        rel_posix: Optional[str] = None
        for pref in prefixes:
            if logical.startswith(pref):
                rel_posix = logical[len(pref):]
                break
        if not rel_posix:
            continue
        target_path = pathlib.Path(physical)
        if rel_posix == "MODULE.bazel" and target_path.is_file():
            found_module = target_path
            continue
        rel_parts = tuple(p for p in rel_posix.split("/") if p)
        if not rel_parts or is_excluded_relpath(rel_parts):
            continue
        if any(p in SKIP_DIR_NAMES or any(p.startswith(sp) for sp in SKIP_DIR_PREFIXES) for p in rel_parts[:-1]):
            continue
        if is_guarded_starlark_filename(rel_parts[-1]) and target_path.is_file():
            discovered[rel_posix] = target_path

    return found_module, discovered


def _find_cli_repo_root(start_path: pathlib.Path) -> Optional[pathlib.Path]:
    """Walk upward from start_path to locate the repository root containing MODULE.bazel."""
    cur = start_path.resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur,) + tuple(cur.parents):
        if (cand / "MODULE.bazel").is_file():
            return cand
    return None


def discover_inputs(
    explicit_root: Optional[pathlib.Path] = None,
    env: Optional[Dict[str, str]] = None,
) -> Tuple[pathlib.Path, Dict[str, pathlib.Path], bool]:
    """Locate MODULE.bazel and all public BUILD/.bzl files across Bazel runfiles or direct CLI.

    Returns (module_bazel_path, {repo_rel_posix: actual_path}, is_full_workspace).
    """
    eff_env = os.environ if env is None else env

    if explicit_root is not None:
        mod_file, files = _discover_from_directory(explicit_root)
        if mod_file is None:
            raise FileNotFoundError(f"MODULE.bazel not found under explicit root {explicit_root}")
        return mod_file, files, True

    # 1. Bazel test runfiles mode (manifest and/or runfiles directory).
    test_ws = eff_env.get("TEST_WORKSPACE", "")
    ws_candidates = tuple(dict.fromkeys([ws for ws in (test_ws, "_main", "vision") if ws]))
    runfiles_roots: List[pathlib.Path] = []
    for var_name in ("TEST_SRCDIR", "RUNFILES_DIR"):
        base = eff_env.get(var_name)
        if not base:
            continue
        base_path = pathlib.Path(base)
        matched_ws = False
        for ws in ws_candidates:
            cand = base_path / ws
            if cand.is_dir():
                runfiles_roots.append(cand)
                matched_ws = True
        if not matched_ws and (base_path / "MODULE.bazel").is_file():
            runfiles_roots.append(base_path)

    manifest_var = eff_env.get("RUNFILES_MANIFEST_FILE")
    in_bazel_runfiles = bool(manifest_var or eff_env.get("TEST_SRCDIR") or eff_env.get("RUNFILES_DIR"))

    if in_bazel_runfiles:
        found_mod: Optional[pathlib.Path] = None
        merged_files: Dict[str, pathlib.Path] = {}
        if manifest_var:
            m_mod, m_files = _discover_from_runfiles_manifest(pathlib.Path(manifest_var), ws_candidates)
            if m_mod is not None:
                found_mod = m_mod
            merged_files.update(m_files)
        for rf_root in runfiles_roots:
            d_mod, d_files = _discover_from_directory(rf_root)
            if d_mod is not None and found_mod is None:
                found_mod = d_mod
            for k, v in d_files.items():
                merged_files.setdefault(k, v)
        if found_mod is None and (pathlib.Path(".") / "MODULE.bazel").is_file():
            d_mod, d_files = _discover_from_directory(pathlib.Path("."))
            found_mod = d_mod
            for k, v in d_files.items():
                merged_files.setdefault(k, v)
        if found_mod is None:
            raise FileNotFoundError("MODULE.bazel not found in Bazel runfiles or manifest")
        return found_mod, merged_files, False

    # 2. Direct CLI execution (works from any cwd via BUILD_WORKSPACE_DIRECTORY or __file__).
    cli_root: Optional[pathlib.Path] = None
    bwd = eff_env.get("BUILD_WORKSPACE_DIRECTORY")
    if bwd and (pathlib.Path(bwd) / "MODULE.bazel").is_file():
        cli_root = pathlib.Path(bwd)
    if cli_root is None:
        cli_root = _find_cli_repo_root(pathlib.Path(__file__))
    if cli_root is None:
        cli_root = _find_cli_repo_root(pathlib.Path.cwd())
    if cli_root is None:
        raise FileNotFoundError("MODULE.bazel not found from __file__ or current working directory")
    mod_file, files = _discover_from_directory(cli_root)
    if mod_file is None:
        raise FileNotFoundError(f"MODULE.bazel not found under {cli_root}")
    return mod_file, files, True


def _label_to_deploy_relpath(label: str) -> Optional[str]:
    """Convert a Bazel label inside deploy/BUILD.bazel into a repo-relative POSIX path."""
    if label.startswith("//:"):
        return label[len("//:"):]
    if label.startswith("//"):
        body = label[len("//"):]
        if ":" in body:
            pkg, target = body.split(":", 1)
            return f"{pkg}/{target}" if pkg else target
        return None
    if label.startswith(":"):
        return f"deploy/{label[1:]}"
    if "/" not in label and ":" not in label:
        return f"deploy/{label}"
    return None


def _collect_string_literals(expr: ast.AST) -> List[str]:
    if isinstance(expr, ast.List) or isinstance(expr, ast.Tuple):
        out: List[str] = []
        for elt in expr.elts:
            if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                out.append(elt.value)
        return out
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        return _collect_string_literals(expr.left) + _collect_string_literals(expr.right)
    return []


def extract_guard_data_relpaths(deploy_build_path: pathlib.Path) -> Set[str]:
    """Parse deploy/BUILD.bazel and return repo-relative paths listed in downstream_module_guard_test.data."""
    tree = ast.parse(deploy_build_path.read_text(encoding="utf-8"), filename=str(deploy_build_path))
    relpaths: Set[str] = set()
    for node in tree.body:
        if not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)):
            continue
        call = node.value
        if not (isinstance(call.func, ast.Name) and call.func.id == "sh_test"):
            continue
        kw = {k.arg: k.value for k in call.keywords}
        name_val = kw.get("name")
        if not (isinstance(name_val, ast.Constant) and name_val.value == "downstream_module_guard_test"):
            continue
        data_expr = kw.get("data")
        if data_expr is None:
            return set()
        for label in _collect_string_literals(data_expr):
            rp = _label_to_deploy_relpath(label)
            if rp:
                relpaths.add(rp)
        return relpaths
    return set()


def _relpath_to_bazel_label(rel_posix: str) -> str:
    if "/" not in rel_posix:
        return f"//:{rel_posix}"
    pkg, name = rel_posix.rsplit("/", 1)
    return f"//{pkg}:{name}"


def check_repository(
    explicit_root: Optional[pathlib.Path] = None,
    env: Optional[Dict[str, str]] = None,
    min_expected_files: int = MIN_EXPECTED_PUBLIC_BUILD_FILES,
    expected_dev_repos: Sequence[str] = EXPECTED_DEV_REPOS,
    check_data_sync: Optional[bool] = None,
) -> Tuple[bool, List[str], Dict[str, pathlib.Path], Set[str]]:
    """Run the full downstream module guard check and return (ok, errors, files, dev_repos)."""
    try:
        module_file, public_files, is_full_workspace = discover_inputs(
            explicit_root=explicit_root,
            env=env,
        )
    except FileNotFoundError as exc:
        return False, [str(exc)], {}, set()

    dev_repos = find_dev_repos(module_file)
    missing_dev_repos = [r for r in expected_dev_repos if r not in dev_repos]
    if missing_dev_repos:
        return (
            False,
            [
                f"expected dev_dependency repos {tuple(expected_dev_repos)}, "
                f"missing {missing_dev_repos}, got {sorted(dev_repos)}"
            ],
            public_files,
            dev_repos,
        )

    if len(public_files) < min_expected_files:
        return (
            False,
            [
                f"expected at least {min_expected_files} public BUILD/.bzl files, "
                f"found {len(public_files)}: {sorted(public_files)}"
            ],
            public_files,
            dev_repos,
        )

    errors: List[str] = []
    for rel_posix in sorted(public_files):
        errors.extend(find_forbidden_loads(public_files[rel_posix], rel_posix, dev_repos))

    # Keep deploy/BUILD.bazel's runfiles data list synchronized with discovered public files.
    deploy_build = public_files.get("deploy/BUILD.bazel")
    if deploy_build is not None:
        declared = extract_guard_data_relpaths(deploy_build)
        declared_build_files = {p for p in declared if p != "MODULE.bazel"}
        # Under Bazel runfiles, fail closed if any declared data file was missed by discovery.
        for decl_rel in sorted(declared_build_files):
            if decl_rel not in public_files:
                errors.append(
                    f"runfiles discovery missed declared guard data file {decl_rel!r}"
                )
        # Under full-workspace direct CLI execution, fail closed if a newly added
        # BUILD / *.BUILD.bazel file is not declared in deploy/BUILD.bazel data.
        do_sync_check = is_full_workspace if check_data_sync is None else check_data_sync
        if do_sync_check:
            for rel_posix in sorted(public_files):
                if rel_posix.startswith("deploy/") and rel_posix.endswith(".bzl") and rel_posix.count("/") == 1:
                    continue  # Covered dynamically by glob(["*.bzl"]) in deploy/BUILD.bazel.
                if rel_posix not in declared_build_files:
                    errors.append(
                        f"deploy/BUILD.bazel: downstream_module_guard_test data is missing "
                        f"{rel_posix!r}; add {_relpath_to_bazel_label(rel_posix)!r} so Bazel runfiles check it"
                    )

    return (not errors), errors, public_files, dev_repos


class _GuardSelfTest(unittest.TestCase):
    """Hermetic regression tests verifying guard discovery, exclusions, and AST checks."""

    _SAMPLE_MODULE = (
        'module(name = "vision", version = "0.1.0")\n'
        'bazel_dep(name = "rules_cc", version = "0.2.22")\n'
        'bazel_dep(name = "googletest", version = "1.17.0", dev_dependency = True)\n'
        'bazel_dep(name = "rules_python", version = "2.0.1", dev_dependency = True)\n'
        'py = use_extension("@rules_python//python/extensions:python.bzl", "python", dev_dependency = True)\n'
        'use_repo(py, "python_3_14", py_alias = "python_3_14_host")\n'
        'pip = use_extension("@rules_python//python/extensions:pip.bzl", "pip", dev_dependency = True)\n'
        'use_repo(pip, "vision_pip")\n'
    )

    def _write_file(self, path: pathlib.Path, content: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")

    def _make_base_repo(self, root: pathlib.Path) -> None:
        self._write_file(root / "MODULE.bazel", self._SAMPLE_MODULE)
        self._write_file(root / "BUILD.bazel", 'exports_files(["BUILD.bazel", "MODULE.bazel"])\n')
        self._write_file(
            root / "deploy" / "BUILD.bazel",
            'sh_test(\n'
            '    name = "downstream_module_guard_test",\n'
            '    srcs = ["downstream_module_guard_test.py"],\n'
            '    data = [\n'
            '        "BUILD.bazel",\n'
            '        "//:BUILD.bazel",\n'
            '        "//:MODULE.bazel",\n'
            '        "//core:BUILD.bazel",\n'
            '    ],\n'
            ')\n',
        )
        self._write_file(root / "core" / "BUILD.bazel", 'load("@rules_cc//cc:cc_library.bzl", "cc_library")\n')

    def test_catches_new_build_files_canonical_and_root_loads_and_use_repo_aliases(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            self._make_base_repo(root)
            # Clean repo passes.
            ok, errs, files, dev_repos = check_repository(
                explicit_root=root,
                min_expected_files=3,
                check_data_sync=True,
            )
            self.assertTrue(ok, errs)
            self.assertIn("py_alias", dev_repos)
            self.assertEqual(sorted(files), ["BUILD.bazel", "core/BUILD.bazel", "deploy/BUILD.bazel"])

            # Excluded prefixes & node_modules/bazel-* with forbidden loads MUST NOT trigger false positives.
            for ignored in (
                "adapters/networktables/interop/BUILD.bazel",
                "adapters/talos/BUILD.bazel",
                "third_party/gpu-apriltags/BUILD.bazel",
                "web/node_modules/pkg/BUILD",
                "bazel-vision/external/foo/BUILD.bazel",
            ):
                self._write_file(root / ignored, 'load("@rules_python//python:defs.bzl", "py_test")\n')
            ok_ign, errs_ign, _, _ = check_repository(
                explicit_root=root,
                min_expected_files=3,
                check_data_sync=True,
            )
            self.assertTrue(ok_ign, errs_ign)

            # Newly added nested BUILD, canonical @@repo, root @repo:file.bzl, *.BUILD.bazel, and use_repo alias MUST fail!
            bad_cases = [
                ("new_pkg/sub/BUILD", 'load("@rules_python//python:defs.bzl", "py_binary")\n'),
                ("new_pkg/canon/BUILD.bazel", 'load("@@rules_python//python:defs.bzl", "py_binary")\n'),
                ("new_pkg/rootlbl/BUILD.bazel", 'load("@rules_python:defs.bzl", "py_binary")\n'),
                ("new_pkg/alias/BUILD.bazel", 'load("@py_alias//tools:defs.bzl", "x")\n'),
                ("third_party/extra.BUILD.bazel", 'load("@vision_pip//:requirements.bzl", "requirement")\n'),
            ]
            for rel_path, content in bad_cases:
                target = root / rel_path
                self._write_file(target, content)
                ok_bad, errs_bad, _, _ = check_repository(
                    explicit_root=root,
                    min_expected_files=3,
                    check_data_sync=False,
                )
                self.assertFalse(ok_bad, f"expected failure for {rel_path}")
                self.assertTrue(any(rel_path in e for e in errs_bad), errs_bad)
                target.unlink()

            # Newly added clean BUILD file missing from deploy/BUILD.bazel data MUST fail sync check!
            self._write_file(root / "new_clean" / "BUILD.bazel", 'load("@rules_cc//cc:cc_library.bzl", "cc_library")\n')
            ok_sync, errs_sync, _, _ = check_repository(
                explicit_root=root,
                min_expected_files=3,
                check_data_sync=True,
            )
            self.assertFalse(ok_sync)
            self.assertTrue(any("//new_clean:BUILD.bazel" in e for e in errs_sync), errs_sync)

    def test_runfiles_manifest_discovery_works_without_symlink_tree(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src_dir = root / "src"
            self._make_base_repo(src_dir)
            self._write_file(src_dir / "bad_pkg" / "BUILD", 'load("@rules_python//python:defs.bzl", "py_test")\n')

            manifest = root / "runfiles_manifest"
            manifest.write_text(
                "\n".join([
                    f"_main/MODULE.bazel {src_dir / 'MODULE.bazel'}",
                    f"_main/BUILD.bazel {src_dir / 'BUILD.bazel'}",
                    f"_main/core/BUILD.bazel {src_dir / 'core' / 'BUILD.bazel'}",
                    f"_main/deploy/BUILD.bazel {src_dir / 'deploy' / 'BUILD.bazel'}",
                    f"_main/bad_pkg/BUILD {src_dir / 'bad_pkg' / 'BUILD'}",
                    f"_main/adapters/networktables/interop/BUILD.bazel {src_dir / 'bad_pkg' / 'BUILD'}",
                ]) + "\n",
                encoding="utf-8",
            )
            env = {
                "RUNFILES_MANIFEST_FILE": str(manifest),
                "TEST_WORKSPACE": "_main",
            }
            ok, errs, files, _ = check_repository(env=env, min_expected_files=3)
            self.assertFalse(ok)
            self.assertIn("bad_pkg/BUILD", files)
            self.assertNotIn("adapters/networktables/interop/BUILD.bazel", files)
            self.assertTrue(any("bad_pkg/BUILD" in e for e in errs), errs)

    def test_runfiles_directory_does_not_duplicate_workspace_prefix(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            runfiles_root = pathlib.Path(td)
            ws_dir = runfiles_root / "_main"
            self._make_base_repo(ws_dir)
            env = {
                "TEST_SRCDIR": str(runfiles_root),
                "TEST_WORKSPACE": "_main",
            }
            ok, errs, files, _ = check_repository(env=env, min_expected_files=3)
            self.assertTrue(ok, errs)
            self.assertEqual(sorted(files), ["BUILD.bazel", "core/BUILD.bazel", "deploy/BUILD.bazel"])


def _run_self_tests() -> bool:
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(_GuardSelfTest)
    runner = unittest.TextTestRunner(stream=sys.stderr, verbosity=0)
    result = runner.run(suite)
    return result.wasSuccessful()


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify public vision BUILD/.bzl files load zero dev_dependency repos.",
    )
    parser.add_argument(
        "--root",
        type=pathlib.Path,
        default=None,
        help="Explicit repository root directory to scan",
    )
    parser.add_argument(
        "--skip-self-tests",
        action="store_true",
        help="Skip built-in synthetic regression tests",
    )
    args = parser.parse_args(argv)

    if not args.skip_self_tests and not _run_self_tests():
        print("FAIL: downstream_module_guard_test self-tests failed")
        return 1

    ok, errors, public_files, dev_repos = check_repository(explicit_root=args.root)
    if not ok:
        for err in errors:
            print("FAIL:", err)
        return 1
    print(
        f"OK: {len(public_files)} public BUILD/.bzl files load zero dev_dependency repos "
        f"({sorted(dev_repos)})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
