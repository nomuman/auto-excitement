"""Install the optional prediction stack into the active virtual environment."""

import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from importlib.util import find_spec
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = {
    "tribev2": (
        "https://codeload.github.com/facebookresearch/tribev2/tar.gz/"
        "af58661791a351a448a489042a28f6c37e1c14b7",
        "d28ec13086c4d5fc192d2d9bf600e004957ecd8c9de591fd7c592ab53268c151",
    ),
    "neuralset": (
        "https://files.pythonhosted.org/packages/source/n/neuralset/neuralset-0.0.2.tar.gz",
        "6aacdc6f24cbf0ca26931df16505b380bf4372db9febe46afb0602434cbf3dd5",
    ),
    "exca": (
        "https://files.pythonhosted.org/packages/source/e/exca/exca-0.5.20.tar.gz",
        "1ebda10e0816e821868ef2b6cbb8eaeb82f3d83b5facf947524a5835fe2ccc5b",
    ),
}


def prepare(folder: Path) -> list[Path]:
    packages = []
    for name, (url, expected) in SOURCES.items():
        with urllib.request.urlopen(url, timeout=60) as response:
            archive = response.read()
        if hashlib.sha256(archive).hexdigest() != expected:
            raise ValueError(f"{name}: source checksum mismatch")
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as bundle:
            bundle.extractall(folder / name, filter="data")
        source, = (folder / name).iterdir()
        subprocess.run(
            ["patch", "-f", "-p1", "-F0", "-i", HERE / f"{name}.patch"],
            cwd=source,
            check=True,
        )
        packages.append(source)
    return packages


def main() -> None:
    if sys.prefix == sys.base_prefix or find_spec("orjson"):
        sys.exit("Use a new virtual environment for the prediction server.")
    if not hasattr(tarfile, "data_filter"):
        sys.exit("Use a current Python 3.11 patch release.")
    with tempfile.TemporaryDirectory() as work:
        sources = prepare(Path(work))
        subprocess.run(
            [
                "uv", "pip", "install", "--python", sys.executable,
                "--config-settings-package", "pillow:jpeg2000=disable",
                "-r", HERE.parent / "requirements-model.txt", *sources,
            ],
            check=True,
        )
        subprocess.run(["uv", "pip", "check", "--python", sys.executable], check=True)


if __name__ == "__main__":
    main()
