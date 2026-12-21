"""Measure locked runtime files with hypothetical changes to required dependencies."""

import argparse
import io
import json
import tarfile
from importlib.metadata import distributions
from pathlib import Path

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


def closure(packages, environment, server, omit):
    pending = [("timbal", "server" if server else "")]
    seen = set()
    while pending:
        parent, extra = pending.pop()
        if (parent, extra) in seen:
            continue
        seen.add((parent, extra))
        for spec in packages[parent].requires or ():
            dep = Requirement(spec)
            name = canonicalize_name(dep.name)
            if parent == "timbal" and name in omit:
                continue
            if dep.marker and not dep.marker.evaluate({**environment, "extra": extra}):
                continue
            extras = dep.extras
            if parent == "timbal" and name == "httpx" and "zstd" in omit:
                extras = extras - {"zstd"}
            pending.extend((name, e) for e in {"", *extras})
    return {name for name, _ in seen}


def measure(root, paths):
    total = 0
    compressed = io.BytesIO()
    with tarfile.open(fileobj=compressed, mode="w:gz", compresslevel=6) as archive:
        for path in sorted(paths):
            data = (root / path).read_bytes()
            info = tarfile.TarInfo(path)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
            total += len(data)
    return {"files": len(paths), "bytes": total, "tar_gz_bytes": compressed.tell()}


def report(root, linux):
    env = default_environment()
    if linux:
        env.update(sys_platform="linux", platform_system="Linux", platform_machine="x86_64", os_name="posix")
    packages = {canonicalize_name(d.name): d for d in distributions(path=[str(root)])}
    files = {name: {str(p) for p in dist.files if p.suffix != ".pyc"} for name, dist in packages.items()}
    if closure(packages, env, True, set()) != set(packages):
        raise ValueError("Expected a clean timbal[server] --target installation")
    sizes = {k: sum((root / p).stat().st_size for p in paths) for k, paths in files.items()}
    out = {"timbal": packages["timbal"].version, "package_bytes": dict(sorted(sizes.items()))}
    for server in [False, True]:
        current = closure(packages, env, server, set())
        profiles = {}
        for omitted in [(), ("openai",), ("anthropic",), ("openai", "anthropic"), ("mcp",), ("zstd",)]:
            selected = closure(packages, env, server, omitted)
            paths = set().union(*(files[pkg] for pkg in selected))
            label = "without_" + "_".join(omitted) if omitted else "default"
            profiles[label] = measure(root, paths) | {"removed": sorted(current - selected)}
        out["server" if server else "base"] = profiles
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path, help="Clean uv pip install --target directory")
    parser.add_argument("--linux", action="store_true", help="Target uses Linux x86_64 wheels")
    args = parser.parse_args()
    print(json.dumps(report(args.target, args.linux), indent=2))  # noqa: T201
