import base64
from pathlib import Path
import re
import sys

STATIC = Path(__file__).resolve().parent / "static"


def bundle() -> str:
    def script(match: re.Match) -> str:
        source = (STATIC / match[1]).read_text(encoding="utf-8")
        if "</script" in source.lower():
            raise ValueError(f"Unsafe script delimiter in {match[1]}")
        return f"<script>{source}</script>"

    def embed(match: re.Match) -> str:
        name = match[1]
        mime = "image/jpeg" if name.endswith(".jpg") else "video/mp4"
        payload = base64.b64encode((STATIC / name).read_bytes()).decode("ascii")
        return f'"data:{mime};base64,{payload}"'

    html = (STATIC / "index.html").read_text(encoding="utf-8")
    css = (STATIC / "viewer.css").read_text(encoding="utf-8")
    html = re.sub(r'<link rel="stylesheet" href="viewer.css"\s*/?>', lambda _: f"<style>{css}</style>", html)
    html = re.sub(r'"(scene\.jpg|scene\.mp4)"', embed, html)
    scripts = re.compile(r'<script defer src="([a-z]+\.js)"></script>')
    code = "\n".join(script(match) for match in scripts.finditer(html))
    return scripts.sub("", html).replace("</body>", f"{code}\n</body>")


if __name__ == "__main__":
    sys.stdout.buffer.write(bundle().encode("utf-8"))
