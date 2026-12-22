"""Check the prediction dependencies without downloading model weights."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from exca.cachedict.dumpcontext import DumpContext
from moviepy import VideoFileClip
import numpy as np
import pandas as pd
from neuralset.events.transforms.text import AddText
import torch
from torchvision.transforms import functional as vision
from tribev2.eventstransforms import ExtractWordsFromAudio
from tribev2.plotting.utils import robust_normalize

from server import STATIC, _patch_video_extractor_autocast, _timed_text


class PredictionStack(unittest.TestCase):
    def test_video_frame_and_audio(self):
        _patch_video_extractor_autocast()
        with VideoFileClip(str(STATIC / "scene.mp4")) as clip:
            self.assertIsNotNone(clip.audio)
            self.assertAlmostEqual(clip.duration, 18, delta=0.1)
            image = vision.to_pil_image(clip.get_frame(1))
            frame = vision.to_tensor(vision.resize(image, [64, 96]))
        self.assertEqual(frame.shape, (3, 64, 96))
        self.assertTrue(torch.isfinite(frame).all())
        values = robust_normalize(frame.numpy())
        self.assertTrue(np.isfinite(values).all())
        self.assertGreater(values.max(), values.min())

    def test_utf8_cache_and_offsets(self):
        with TemporaryDirectory() as work:
            values = [{"短": "駅"}, ["海辺の列車"] * 200, {"波形": list(range(500))}]
            with DumpContext(Path(work)) as cache:
                entries = [cache.dump(v, cache_type="Json") for v in values]
                with self.assertRaises(TypeError):
                    cache.dump([{"data": {1: 2}}], cache_type="Json")
            self.assertEqual([cache.load(item) for item in entries], values)

    def test_japanese_text_keeps_punctuation_and_word_boundaries(self):
        fragments = ["公", "園", "に", "行く。", "また", "明日。"]
        events = pd.DataFrame([
            {
                "type": "Word", "language": "japanese", "text": text,
                "timeline": "sample", "start": i, "duration": 1.0, "stop": i + 1,
            }
            for i, text in enumerate(fragments)
        ])
        with patch("spacy.cli.download", side_effect=AssertionError("unexpected download")):
            text = AddText()(events)
        self.assertEqual(text.loc[text.type == "Text", "text"].tolist(), ["公園に行く。また明日。"])

    def test_caption_uses_sentence_timing_without_splitting_japanese_words(self):
        events = pd.DataFrame([
            {"type": "Sentence", "text": "公園へ。 ", "start": -1e-6, "duration": 1.000002},
            {"type": "Word", "text": "公", "start": 0, "duration": 0.3},
            {"type": "Word", "text": "園", "start": 0.3, "duration": 0.2},
            {"type": "Word", "text": "へ。", "start": 0.5, "duration": 0.5},
            {"type": "Sentence", "text": "  ", "start": 2, "duration": 0.4},
            {"type": "Sentence", "text": "欠損", "start": float("nan"), "duration": 1},
        ])
        captions = _timed_text(events, "Sentence")
        self.assertEqual([item["text"] for item in captions], ["公園へ。"])
        self.assertEqual(captions[0]["t"], 0)
        self.assertAlmostEqual(captions[0]["d"], 1, places=5)
        self.assertEqual([word["t"] for word in _timed_text(events, "Word")], [0, 0.3, 0.5])

    def test_local_whisper_word_and_translation_times(self):
        def transcribe(cmd, **kwargs):
            self.assertEqual(cmd[:3], [sys.executable, "-m", "whisper"])
            options = dict(zip(cmd[4::2], cmd[5::2], strict=True))
            self.assertEqual(options["--language"], "ja")
            self.assertEqual(options["--model"], "large-v3")
            translate = options["--task"] == "translate"
            self.assertEqual(options["--word_timestamps"], str(not translate))
            segment = {"text": "Blue sky", "start": 1, "end": 4} if translate else {
                "text": "青空",
                "words": [
                    {"word": " ", "start": 0.0, "end": 0.5},
                    {"word": "青空", "start": 0.5, "end": 1.2},
                ],
            }
            output = Path(options["--output_dir"]) / "test.json"
            output.write_text(json.dumps({"segments": [segment]}), encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0)

        extract = ExtractWordsFromAudio._get_transcript_from_audio
        with patch("subprocess.run", side_effect=transcribe):
            original = extract(Path("test.wav"), "japanese", "transcribe")
            translated = extract(Path("test.wav"), "japanese", "translate")
        self.assertEqual(original.text.tolist(), ["青空"])
        self.assertEqual(original.start.tolist(), [0.5])
        self.assertEqual(translated.text.tolist(), ["Blue", "sky"])
        self.assertEqual(translated.start.tolist(), [1, 2.5])
        self.assertEqual(translated.duration.tolist(), [1.5, 1.5])


if __name__ == "__main__":
    unittest.main()
