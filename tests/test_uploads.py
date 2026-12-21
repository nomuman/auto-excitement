import io
import json
from pathlib import Path
import queue
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

import numpy as np

import server


run_job = server._run_job


class UploadTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "videos").mkdir()
        self.client = TestClient(server.app, base_url="http://127.0.0.1:8000")
        self.addCleanup(self.client.close)
        self.requests = queue.Queue()
        self.enterContext(patch.object(server, "STATIC", self.root))
        self.enterContext(patch.dict(server.jobs, {}, clear=True))
        self.enterContext(patch.object(server, "_run_job", side_effect=self.record))
        self.addCleanup(self.clean_jobs)

    def clean_jobs(self):
        for job in server.jobs.values():
            job.temp.cleanup()

    def record(self, job_id, path, language):
        self.requests.put((job_id, path, language))

    def upload(self, contents, name="sample.mp4", language="english"):
        return self.client.post("/predict", files={"video": (name, contents, "video/mp4")},
                                data={"language": language})

    def test_local_viewer_accepts_the_forwarded_port(self):
        for host in ("127.0.0.1:18000", "localhost:8000"):
            with self.subTest(host=host):
                headers = {"Host": host, "Origin": "http://" + host, "Sec-Fetch-Site": "same-origin"}
                response = self.client.post("/predict", headers=headers, files={"video": ("clip.mp4", b"local")})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(self.client.get(response.json()["video_url"], headers=headers).content, b"local")

    def test_other_sites_cannot_start_jobs_or_read_a_video(self):
        for headers in ({"Origin": "https://example.org"}, {"Origin": "http://127.0.0.1:9000"},
                        {"Origin": "null"}, {"Sec-Fetch-Site": "cross-site"}, {"Sec-Fetch-Site": "same-site"}):
            with self.subTest(headers=headers):
                response = self.client.post("/predict", headers=headers, files={"video": ("clip.mp4", b"video")})
                self.assertEqual(response.status_code, 403)
        self.assertFalse(server.jobs)
        self.assertTrue(self.requests.empty())
        path = self.upload(b"local").json()["video_url"]
        self.assertEqual(self.client.get(path, headers={"Sec-Fetch-Site": "cross-site"}).status_code, 403)
        self.assertEqual(self.client.get(path).content, b"local")

    def test_viewer_only_serves_loopback_hosts(self):
        response = self.client.get("/openapi.json", headers={"Host": "example.org"})
        self.assertEqual(response.status_code, 400)

    def test_two_jobs_keep_their_original_video_until_expiry(self):
        first = self.upload(b"first").json()
        first_id, first_path, _ = self.requests.get(timeout=5)
        second = self.upload(b"second", language="japanese").json()
        second_id, second_path, language = self.requests.get(timeout=5)
        self.assertEqual(first_id, first["job_id"])
        self.assertEqual(second_id, second["job_id"])
        self.assertEqual(language, "japanese")
        self.assertNotEqual(first["video_url"], second["video_url"])
        self.assertEqual(first_path.read_bytes(), b"first")
        self.assertEqual(second_path.read_bytes(), b"second")
        self.assertFalse(first_path.is_relative_to(self.root))
        original = self.client.get(first["video_url"])
        self.assertEqual(original.content, b"first")
        self.assertEqual(original.headers["cache-control"], "no-store")
        chunk = self.client.get(second["video_url"], headers={"Range": "bytes=1-3"})
        self.assertEqual((chunk.status_code, chunk.content), (206, b"eco"))
        job = server.jobs[first_id]
        job.done = True
        job.last_access = 0
        server.remove_expired(server.RETENTION_SECONDS + 1)
        self.assertFalse(first_path.exists())
        self.assertEqual(self.client.get(first["video_url"]).status_code, 404)
        self.assertEqual(self.client.get(second["video_url"]).content, b"second")

    def test_only_declared_viewer_files_are_served(self):
        for name in server.VIEWER_ASSETS:
            self.assertTrue((server.ROOT / "static" / name).is_file())
            (self.root / name).write_bytes(b"asset")
            response = self.client.get("/" + name)
            self.assertEqual((response.status_code, response.content), (200, b"asset"))
        for name in ("private.mp4", "testing.js", "videos/old.mp4"):
            (self.root / name).write_bytes(b"old")
            for prefix in ("/", "/static/"):
                self.assertEqual(self.client.get(prefix + name).status_code, 404)

    def test_preview_only_exposes_the_normalized_file_after_processing(self):
        item = self.upload(b"first", name="sample.mov").json()
        job_id, path, _ = self.requests.get(timeout=5)
        route = f"/jobs/{job_id}/preview"
        self.assertEqual(self.client.get(route).status_code, 404)
        normalized = path.with_suffix(".norm.mp4")
        normalized.write_bytes(b"encoded")
        self.assertEqual(self.client.get(route).status_code, 404)
        job = server.jobs[job_id]
        job.result = {"n_segments": 2}
        job.done = True
        response = self.client.get(route, headers={"Range": "bytes=0-2"})
        self.assertEqual((response.status_code, response.content), (206, b"enc"))
        self.assertEqual(response.headers["content-type"], "video/mp4")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(self.client.get(item["video_url"]).content, b"first")
        server.remove_expired(float("inf"))
        self.assertEqual(self.client.get(route).status_code, 404)

    def test_inactive_limit_does_not_interrupt_running_jobs_or_open_streams(self):
        item = self.upload(b"clip").json()
        job_id, path, _ = self.requests.get(timeout=5)
        job = server.jobs[job_id]
        job.last_access = 0
        server.remove_expired(server.RETENTION_SECONDS + 1)
        self.assertTrue(path.exists())
        job.done = True
        job.readers = 1
        server.remove_expired(server.RETENTION_SECONDS + 1)
        self.assertTrue(path.exists())
        job.readers = 0
        self.assertEqual(self.client.get(item["video_url"]).content, b"clip")
        self.assertGreater(job.last_access, 0)
        self.assertEqual(job.readers, 0)

    def test_rejects_empty_input_unsupported_extensions_and_unknown_languages(self):
        for response in (self.upload(b""), self.upload(b"x", "note.txt"),
                         self.upload(b"x", language="unknown")):
            self.assertEqual(response.status_code, 400)
        self.assertFalse(server.jobs)
        self.assertTrue(self.requests.empty())
        self.assertEqual(self.client.get("/static/videos/latest_upload.mp4").status_code, 404)

    def test_result_includes_files_from_only_its_own_directory(self):
        self.upload(b"first")
        job_id, path, _ = self.requests.get(timeout=5)
        job = server.jobs[job_id]
        (job.folder / "predictions.bin").write_bytes(b"result")
        (job.folder / "thumbs").mkdir()
        (job.folder / "thumbs/0001.jpg").write_bytes(b"frame")
        url = f"/jobs/{job_id}"
        job.result = {"n_segments": 2}
        job.done = True
        self.assertEqual(self.client.get(url + "/predictions").content, b"result")
        self.assertEqual(self.client.get(url + "/thumbs/0001.jpg").content, b"frame")
        self.assertEqual(self.client.get(url + "/thumbs/0002.jpg").status_code, 404)
        events = self.client.get(f"/events/{job_id}")
        self.assertIn('event: result\ndata: {"n_segments": 2}', events.text)
        self.assertEqual(job.readers, 0)
        server.remove_expired(float("inf"))
        self.assertFalse(path.parent.exists())
        self.assertEqual(self.client.get(f"/events/{job_id}").status_code, 404)

    def test_missing_normalized_output_never_reaches_the_model(self):
        self.upload(b"clip")
        job_id, path, _ = self.requests.get(timeout=5)
        model = Mock()
        with patch.dict(server.state, lock=threading.Lock(), ffmpeg="ffmpeg", model=model), \
                patch.object(server.subprocess, "run"), self.assertLogs(server.log, "ERROR"):
            run_job(job_id, path)
        model.get_events_dataframe.assert_not_called()
        self.assertTrue(server.jobs[job_id].error)
        self.assertEqual(self.client.get(f"/jobs/{job_id}/preview").status_code, 404)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_audio_only_mp4_is_rejected_before_inference(self):
        source = self.root / "audio.mp4"
        ffmpeg = shutil.which("ffmpeg")
        subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i",
                        "sine=duration=0.3", "-c:a", "aac", str(source)], check=True, timeout=30)
        with patch.dict(server.state, ffmpeg=ffmpeg), self.assertRaises(subprocess.CalledProcessError):
            server._normalize_video(source)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_silent_video_is_normalized_without_source_metadata(self):
        source = self.root / "silent.mov"
        ffmpeg = shutil.which("ffmpeg")
        subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=s=160x80:d=0.3", "-metadata", "title=Camera Sample",
                        "-c:v", "libx264", str(source)], check=True, timeout=30)
        self.assertIn(b"Camera Sample", source.read_bytes())
        with patch.dict(server.state, ffmpeg=ffmpeg):
            output = server._normalize_video(source)
        self.assertGreater(output.stat().st_size, 0)
        self.assertNotIn(b"Camera Sample", output.read_bytes())

    def test_processing_error_does_not_return_local_paths(self):
        self.upload(b"clip")
        job_id, path, _ = self.requests.get(timeout=5)
        with patch.dict(server.state, lock=threading.Lock()), \
                patch.object(server, "_normalize_video", side_effect=ValueError("private-path")), \
                self.assertLogs(server.log, "ERROR"):
            run_job(job_id, path)
        events = self.client.get(f"/events/{job_id}").text
        self.assertIn("event: error", events)
        self.assertNotIn("private-path", events)
        self.assertNotIn("Traceback", events)
        self.assertTrue(server.jobs[job_id].done)

    def test_constant_predictions_produce_finite_zero_series(self):
        names = ["", "Visual", "Somatomotor", "DorsalAttn", "VentralAttn",
                 "Limbic", "FrontoParietal", "Default"]
        with patch.dict(server.state, labels=np.arange(8), network_names=names):
            result = server._reduce(np.ones((2, 8)), [
                SimpleNamespace(start=0, duration=1), SimpleNamespace(start=1, duration=1)
            ])
        json.dumps(result, allow_nan=False)
        self.assertEqual(result["times"], [0, 1])
        self.assertEqual(result["axes"]["excitement"], [0, 0])
        self.assertEqual(result["pca_var"], [0])

    def test_progress_does_not_copy_local_log_text(self):
        messages = queue.Queue()
        tee = server.StderrTee(messages, io.StringIO())
        tee.write("INFO Loading private file\n")
        tee.write("private path: 50%|...\r")
        self.assertEqual(messages.get_nowait(), {"type": "progress", "phase": "Predicting", "percent": 50})
        self.assertTrue(messages.empty())

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg required")
    def test_normalization_audio_and_thumbnail_extraction(self):
        original = self.root / "synthetic.mp4"
        ffmpeg = shutil.which("ffmpeg")
        subprocess.run([ffmpeg, "-loglevel", "error", "-f", "lavfi", "-i",
                        "color=c=black:s=160x80:d=0.6", "-f", "lavfi", "-i",
                        "sine=frequency=440:duration=0.6", "-c:v", "libx264", "-c:a", "aac",
                        str(original)], check=True, timeout=30)
        self.upload(original.read_bytes())
        job_id, path, _ = self.requests.get(timeout=5)
        with patch.dict(server.state, ffmpeg=ffmpeg):
            normalized = server._normalize_video(path)
            self.assertEqual(normalized.parent, path.parent)
            self.assertNotEqual(path, normalized)
            waveform = server._audio_envelope(normalized, n_bins=12)
            self.assertEqual(len(waveform), 12)
            self.assertEqual(max(waveform), 1)
            thumbs = server._extract_thumbs(job_id, normalized, [0, 0.25], queue.Queue())
            for frame in thumbs:
                self.assertTrue(self.client.get(frame["url"]).content.startswith(b"\xff\xd8"))
