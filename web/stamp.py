#!/usr/bin/env python3
"""Deterministic SHA-256 content stamp for Theia's web UI (`web/`).

Matches `tools/robot_cli/web_prebuilt.py::compute_theia_web_stamp` in talOS
byte-for-byte so CI-published `theia-web-<stamp>.tar.gz` bundles verify
fail-closed on robot developer laptops.
"""

import argparse
import hashlib
import os
import sys

FIXED_INPUTS = (
    "index.html",
    "package.json",
    "pnpm-lock.yaml",
    "tsconfig.json",
    "vite.config.ts",
)


def compute_stamp(web_dir: str) -> str:
    web_abs = os.path.abspath(web_dir)
    paths = []
    for rel in FIXED_INPUTS:
        full = os.path.join(web_abs, rel)
        if not os.path.isfile(full):
            raise FileNotFoundError(f"missing Theia web input: {full}")
        paths.append(rel)

    src_dir = os.path.join(web_abs, "src")
    if not os.path.isdir(src_dir):
        raise FileNotFoundError(f"missing Theia web src directory: {src_dir}")
    for dirpath, dirnames, filenames in os.walk(src_dir, followlinks=False):
        dirnames.sort()
        for fname in sorted(filenames):
            full = os.path.join(dirpath, fname)
            if not os.path.isfile(full):
                continue
            rel = os.path.relpath(full, web_abs).replace(os.sep, "/")
            paths.append(rel)

    digest = hashlib.sha256()
    for rel in sorted(paths):
        full = os.path.join(web_abs, *rel.split("/"))
        with open(full, "rb") as fh:
            data = fh.read()
        digest.update(rel.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(len(data)).encode("ascii"))
        digest.update(b"\0")
        digest.update(data)
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Compute Theia web SHA-256 stamp.")
    parser.add_argument(
        "--web-dir",
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Path to theia/web directory",
    )
    parser.add_argument("--out", default="", help="Optional output file path")
    args = parser.parse_args()
    stamp = compute_stamp(args.web_dir)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(stamp + "\n")
    else:
        sys.stdout.write(stamp + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
