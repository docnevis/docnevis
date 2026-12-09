"""Build DocNevis as one program that needs nothing installed (no Python, no uv).

A Python build for the target (python-build-standalone) gets DocNevis's wheel and its locked
dependencies installed into it; PyApp wraps that in a single executable, which unpacks it on
its first run and needs no network. The release workflow runs this once per target:

    uv run --no-project python scripts/build_binary.py --wheel dist/docnevis-0.1.9-py3-none-any.whl
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import shutil
import subprocess
import sys
import tarfile
import urllib.request
from pathlib import Path

PYTHON = "3.14.10"
PBS_RELEASE = "20261201"  # python-build-standalone release with that Python
PYAPP = "0.31.0"
PBS_URL = f"https://github.com/astral-sh/python-build-standalone/releases/download/{PBS_RELEASE}"
PYAPP_URL = f"https://github.com/ofek/pyapp/releases/download/v{PYAPP}/source.tar.gz"


def host_target() -> str:
    machine = platform.machine().lower()
    arch = {"amd64": "x86_64", "x86_64": "x86_64", "arm64": "aarch64", "aarch64": "aarch64"}
    cpu = arch[machine]
    system = platform.system()
    if system == "Linux":
        return f"{cpu}-unknown-linux-gnu"
    if system == "Darwin":
        return f"{cpu}-apple-darwin"
    if system == "Windows":
        return f"{cpu}-pc-windows-msvc"
    raise SystemExit(f"No binary for {system}.")


def download(url: str, path: Path) -> Path:
    print(f"Downloading {url}", flush=True)
    with urllib.request.urlopen(url) as response, path.open("wb") as out:
        shutil.copyfileobj(response, out)
    return path


def python_build(target: str, work: Path) -> Path:
    """The Python build for the target, checked against the release's checksums."""
    name = f"cpython-{PYTHON}+{PBS_RELEASE}-{target}-install_only_stripped.tar.gz"
    archive = download(f"{PBS_URL}/{name}", work / name)
    sums = download(f"{PBS_URL}/SHA256SUMS", work / "SHA256SUMS").read_text(encoding="utf-8")
    expected = next(line.split()[0] for line in sums.splitlines() if line.endswith(f" {name}"))
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"{name}: checksum {actual} is not the published {expected}.")
    root = work / "dist"
    with tarfile.open(archive) as tar:
        tar.extractall(root, filter="data")
    return root  # holds python/


def install(root: Path, wheel: Path, work: Path, windows: bool) -> None:
    """DocNevis and exactly the dependency versions in uv.lock, into the Python build."""
    python = root / "python" / ("python.exe" if windows else "bin/python3")
    requirements = work / "requirements.txt"
    subprocess.run(
        [
            "uv",
            "export",
            "--frozen",
            "--no-dev",
            "--no-emit-project",
            "--format",
            "requirements-txt",
            "--output-file",
            str(requirements),
        ],
        check=True,
    )
    pip = ["uv", "pip", "install", "--python", str(python), "--compile-bytecode", "--no-deps"]
    # A Python build of our own, not the system's: installing into it is the point.
    pip.append("--break-system-packages")
    subprocess.run([*pip, "--require-hashes", "-r", str(requirements)], check=True)
    subprocess.run([*pip, str(wheel)], check=True)
    # Nothing to install at run time; pip only makes the program bigger.
    subprocess.run(["uv", "pip", "uninstall", "--python", str(python), "pip"], check=False)


def pack(root: Path, path: Path) -> Path:
    with tarfile.open(path, "w:gz") as tar:
        tar.add(root / "python", arcname="python")
    return path


def build(target: str, wheel: Path, out: Path, work: Path) -> Path:
    windows = "windows" in target
    version = wheel.name.split("-")[1]
    root = python_build(target, work)
    install(root, wheel, work, windows)
    source = work / "pyapp"
    with tarfile.open(download(PYAPP_URL, work / "pyapp.tar.gz")) as tar:
        tar.extractall(source, filter="data")
    (pyapp,) = source.iterdir()  # pyapp-v<version>/
    # PyApp embeds a local distribution only from inside its own source folder.
    pack(root, pyapp / "docnevis-python.tar.gz")
    site = "python/Lib/site-packages" if windows else f"python/lib/python{PYTHON[:4]}/site-packages"
    env = os.environ | {
        "PYAPP_PROJECT_NAME": "docnevis",
        "PYAPP_PROJECT_VERSION": version,
        "PYAPP_EXEC_SPEC": "docnevis.cli:entry",
        "PYAPP_DISTRIBUTION_PATH": "docnevis-python.tar.gz",
        "PYAPP_DISTRIBUTION_PYTHON_PATH": "python/python.exe" if windows else "python/bin/python3",
        "PYAPP_DISTRIBUTION_SITE_PACKAGES_PATH": site,
        # DocNevis is already in the distribution: the program installs nothing and needs no
        # network on its first run. Updates come from a new download (the install script).
        "PYAPP_SKIP_INSTALL": "1",
        # Run that Python itself: by default PyApp makes a virtual environment from it, which
        # does not see what is installed in it ("No module named 'docnevis'").
        "PYAPP_FULL_ISOLATION": "1",
        # `docnevis self cache dist --remove` deletes the packed copy PyApp keeps next to the
        # unpacked one (`self remove` deletes only the unpacked one).
        "PYAPP_EXPOSE_CACHE": "1",
    }
    subprocess.run(["cargo", "build", "--release", "--locked"], cwd=pyapp, env=env, check=True)
    exe = pyapp / "target" / "release" / ("pyapp.exe" if windows else "pyapp")
    out.mkdir(parents=True, exist_ok=True)
    result = out / (f"docnevis-{target}" + (".exe" if windows else ""))
    shutil.copy2(exe, result)
    result.chmod(0o755)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--wheel", type=Path, required=True)
    parser.add_argument("--target", default=None, help="default: this machine's")
    parser.add_argument("--out", type=Path, default=Path("dist/binaries"))
    parser.add_argument("--work", type=Path, default=Path("build/binary"))
    args = parser.parse_args()
    target = args.target or host_target()
    if args.work.exists():
        shutil.rmtree(args.work)
    args.work.mkdir(parents=True)
    result = build(target, args.wheel.resolve(), args.out, args.work.resolve())
    print(f"Built {result} ({result.stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    sys.exit(main())
