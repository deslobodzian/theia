#!/usr/bin/env python3
"""Guards against loading dev_dependency repos from public vision BUILD packages."""

import ast
import pathlib
import sys


def find_dev_repos(module_bazel_path: pathlib.Path) -> set[str]:
    tree = ast.parse(module_bazel_path.read_text(encoding="utf-8"))
    dev_repos: set[str] = set()
    dev_ext_vars: set[str] = set()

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


def main() -> int:
    root = pathlib.Path(".")
    module_file = root / "MODULE.bazel"
    dev_repos = find_dev_repos(module_file)
    expected_dev_repos = ("rules_python", "vision_pip", "python_3_14")
    missing_dev_repos = [r for r in expected_dev_repos if r not in dev_repos]
    if missing_dev_repos:
        print(
            f"FAIL: expected dev_dependency repos {expected_dev_repos}, "
            f"missing {missing_dev_repos}, got {sorted(dev_repos)}"
        )
        return 1

    excluded_prefixes = (
        pathlib.Path("adapters/networktables/interop"),
        pathlib.Path("adapters/talos"),
        pathlib.Path("third_party/gpu-apriltags"),
    )
    public_build_files = sorted(
        p
        for p in root.rglob("BUILD*")
        if p.name in ("BUILD", "BUILD.bazel")
        and p.is_file()
        and not any(
            p.relative_to(root).parts[: len(ex.parts)] == ex.parts
            for ex in excluded_prefixes
        )
    )
    if len(public_build_files) < 8:
        print(f"FAIL: expected at least 8 public BUILD files, found {public_build_files}")
        return 1
    errors: list[str] = []
    for bf in public_build_files:
        tree = ast.parse(bf.read_text(encoding="utf-8"), filename=str(bf))
        for node in tree.body:
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                call = node.value
                if isinstance(call.func, ast.Name) and call.func.id == "load" and call.args:
                    arg0 = call.args[0]
                    if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                        label = arg0.value
                        if label.startswith("@"):
                            repo = label[1:].split("/", 1)[0]
                            if repo in dev_repos:
                                errors.append(
                                    f"{bf}: loads dev_dependency repo '@{repo}' via {label!r}"
                                )
    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print(f"OK: {len(public_build_files)} public BUILD files load zero dev_dependency repos ({sorted(dev_repos)})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
