import base64
import unittest
from html.parser import HTMLParser
from pathlib import Path

import pack_demo


class Assets(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.scripts = 0
        self.server_enabled = False

    def handle_starttag(self, tag, attrs):
        if tag == "meta" and dict(attrs).get("name") == "tribev2":
            self.server_enabled = True
        if tag == "script":
            self.scripts += 1
        for key, value in attrs:
            if key in ("src", "href", "poster"):
                self.urls.append(value)


class PackTest(unittest.TestCase):
    def test_portable_copy_embeds_the_same_player_and_movie_without_server_mode(self):
        html = pack_demo.bundle()
        parser = Assets()
        parser.feed(html)
        self.assertFalse(parser.server_enabled)
        self.assertTrue(all(url.startswith(("data:", "#")) for url in parser.urls))
        root = Path(__file__).resolve().parents[1] / "static"
        self.assertEqual(parser.scripts, len(list(root.glob("*.js"))))
        media = [url for url in parser.urls if url.startswith("data:video/mp4")]
        self.assertEqual(len(media), 1)
        self.assertEqual(base64.b64decode(media[0].split(",")[1]), (root / "scene.mp4").read_bytes())
        self.assertNotRegex(html, r"(?i)https?://(?:cdn|unpkg)\.")
