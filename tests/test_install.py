import hashlib
import io
from pathlib import Path
import subprocess
import tarfile
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from patches import install


class InstallTest(unittest.TestCase):
    def test_rejects_a_global_environment_before_downloading(self):
        with patch.object(install.sys, "prefix", install.sys.base_prefix), patch.object(
            install.urllib.request, "urlopen"
        ) as download:
            with self.assertRaisesRegex(SystemExit, "virtual environment"):
                install.main()
            download.assert_not_called()

    def test_bad_checksum_stops_before_extraction(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            source = root / "source.tar.gz"
            source.write_bytes(b"incomplete")
            with patch.object(install, "SOURCES", {"exca": (source.as_uri(), "0" * 64)}):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    install.prepare(root)
            self.assertFalse((root / "exca").exists())

    def test_failed_patch_stops_before_install(self):
        with TemporaryDirectory() as work:
            root = Path(work)
            archive = root / "source.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                info = tarfile.TarInfo("test/pyproject.toml")
                info.size = 1
                stream.addfile(info, io.BytesIO(b"\n"))
            source = archive.as_uri(), hashlib.sha256(archive.read_bytes()).hexdigest()
            with (
                patch.object(install.sys, "prefix", str(root)),
                patch.object(install, "find_spec", return_value=None),
                patch.object(install, "SOURCES", {"exca": source}),
                patch.object(subprocess, "run", side_effect=subprocess.CalledProcessError(1, "patch")) as run,
            ):
                with self.assertRaises(subprocess.CalledProcessError):
                    install.main()
                run.assert_called_once()
                self.assertEqual(run.call_args.args[0][0], "patch")
                self.assertTrue(run.call_args.kwargs["check"])
