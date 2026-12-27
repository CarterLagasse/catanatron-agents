"""Fetch pinned research code outside the tracked tree and compile SmartSettlers."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess

ROOT = Path("runs/benchmark_sources")
SOURCES = {
    "catangrip": ("catangrip/catangrip", "6099af44024409d6ffe4e51e3c789d32686b6f29"),
    "stac": ("sorinMD/StacSettlers", "8185c5e8fb3d8feee5557e83d398423d92d9cc38"),
}


def source(name):
    path = ROOT / name
    rev = SOURCES[name][1]
    if (
        not (path / ".git").exists()
        or subprocess.check_output(
            ["git", "-C", path, "rev-parse", "HEAD"], text=True
        ).strip()
        != rev
    ):
        raise RuntimeError(f"Run python -m benchmarks.setup {name} with a clean cache")
    return path


def java(tool):
    for home in (os.getenv("JAVA_HOME"), "C:/Program Files/Android/Android Studio/jbr"):
        if home and (exe := shutil.which(tool, path=str(Path(home) / "bin"))):
            return exe
    return tool


def install(name):
    repo, rev = SOURCES[name]
    path = ROOT / name
    if not path.exists():
        path.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", path], check=True)
        subprocess.run(
            [
                "git",
                "-C",
                path,
                "fetch",
                "--depth=1",
                f"https://github.com/{repo}.git",
                rev,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", path, "checkout", "--detach", rev],
            env=dict(os.environ, GIT_LFS_SKIP_SMUDGE="1"),
            check=True,
        )
    source(name)
    if name == "stac":
        # The optional DeepCatan LFS file is unrelated to originalsmartsettlers.
        rel = Path("originalsmartsettlers/boardlayout/BoardLayout.java")
        modified = ROOT / "generated" / rel
        modified.parent.mkdir(exist_ok=True, parents=True)
        data = (path / "src" / rel).read_bytes()
        assert data.count(b"int N_IT = 1000;") == 1
        modified.write_bytes(
            data.replace(
                b"int N_IT = 1000;",
                b'int N_IT = Integer.getInteger("iterations", 1000);',
            )
        )
        actions = rel.with_name("ActionList.java")
        random_source = ROOT / "generated" / actions
        random_source.write_bytes(
            (path / "src" / actions)
            .read_bytes()
            .replace(b"new Random();", b'new Random(Long.getLong("gameSeed", 0L));')
        )
        subprocess.run(
            [
                java("javac"),
                "-encoding",
                "ISO-8859-1",
                "-d",
                ROOT / "classes",
                "-sourcepath",
                path / "src",
                modified,
                random_source,
                Path(__file__).with_name("Bridge.java"),
            ],
            check=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*")
    for name in parser.parse_args().names or SOURCES:
        install(name)
