#!/usr/bin/env python3
"""
Package the playground as ONE self-contained HTML file for distribution.

Inlines embeddings.js and app.js into index.html and writes
dist/embedding-playground.html. The result opens by double-click from
file:// with no server, no install, no network — hand it to participants
by email or shared drive.

Run:  python3 build/make_dist.py   (after preprocess.py if data changed)
"""

import base64
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "embedding-playground.html"

html = (ROOT / "index.html").read_text(encoding="utf-8")

for name in ("embeddings.js", "app.js"):
    src = (ROOT / name).read_text(encoding="utf-8")
    if "</script" in src.lower():
        sys.exit(f"{name} contains '</script' — would break inlining; fix before packaging.")
    tag = f'<script src="{name}"></script>'
    if tag not in html:
        sys.exit(f"index.html is missing the expected tag: {tag}")
    html = html.replace(tag, f"<script>\n/* inlined {name} */\n{src}\n</script>")

# the offline file has no siblings on disk, so it carries its icon inline
icon = '<link rel="icon" href="favicon.svg" type="image/svg+xml" />'
touch = '<link rel="apple-touch-icon" href="apple-touch-icon.png" />\n'
for tag in (icon, touch):
    if tag not in html:
        sys.exit(f"index.html is missing the expected tag: {tag.strip()}")
b64 = base64.b64encode((ROOT / "favicon.svg").read_bytes()).decode()
html = html.replace(icon, icon.replace("favicon.svg", f"data:image/svg+xml;base64,{b64}"))
html = html.replace(touch, "")

OUT.parent.mkdir(exist_ok=True)
OUT.write_text(html, encoding="utf-8")
print(f"Wrote {OUT} ({OUT.stat().st_size / 1024:.0f} KB)")
