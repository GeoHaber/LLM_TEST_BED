"""The UI as the browser receives it: model_comparator.html plus every local
script it loads with <script src="...">. The JS moved out of the HTML into
app.js, so a test that reads the HTML alone cannot see the UI's code."""

import os
import re

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HTML_PATH = os.path.join(REPO_ROOT, "model_comparator.html")


def frontend_source() -> str:
    with open(HTML_PATH, encoding="utf-8") as f:
        html = f.read()
    parts = [html]
    for src in re.findall(r'<script\s+src="([^":]+?\.js)"', html):
        with open(os.path.join(REPO_ROOT, src), encoding="utf-8") as f:
            parts.append(f.read())
    return "\n".join(parts)
