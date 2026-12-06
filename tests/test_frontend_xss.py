"""Strings that come from outside the app must not become markup or script.

GGUF headers are written by whoever published the model file, and example
skill names are directory names. Both reach innerHTML.
"""

import json
import os
import re
import shutil
import subprocess

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_JS = os.path.join(REPO_ROOT, "app.js")
HTML = os.path.join(REPO_ROOT, "model_comparator.html")

NODE = shutil.which("node")


def _read(path: str) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


def _js_function(src: str, name: str) -> str:
    m = re.search(r"^(?:async )?function " + re.escape(name) + r"\(.*?^\}", src, re.S | re.M)
    assert m, f"function {name} not found"
    return m.group(0)


def test_gguf_quantization_is_escaped_in_the_local_model_table():
    # m.quantization is general.file_type from the GGUF header, verbatim.
    src = _read(APP_JS)
    assert "${quant}" not in src
    assert "${escHtml(quant)}" in src


def test_example_buttons_go_through_the_shared_helper():
    html = _read(HTML)
    assert "slExampleButton(ex.name)" in html
    assert "onclick=\"slLoadExample(\\'' + escHtml(ex.name)" not in html


# A dynamic value hand-quoted inside an event handler: '${x}' in a template,
# or \'' + x + '\' in a concatenation. escHtml does not make either safe.
_HAND_QUOTED = re.compile(r"'[^']*\$\{|\\'' *\+")
_HANDLER_VALUE = re.compile(r"\bon[a-z]+=\"([^\"]*)")
_JSARG_CALL = re.compile(r"jsArg\((?:[^()]|\([^()]*\))*\)")


def test_no_event_handler_hand_quotes_a_dynamic_value():
    offenders = []
    for path in (APP_JS, HTML):
        for n, line in enumerate(_read(path).splitlines(), 1):
            for value in _HANDLER_VALUE.findall(line):
                if _HAND_QUOTED.search(_JSARG_CALL.sub("ARG", value)):
                    offenders.append(f"{os.path.basename(path)}:{n}: {line.strip()[:120]}")
    assert not offenders, "use ${jsArg(x)} / ' + jsArg(x) + ' instead:\n" + "\n".join(offenders)


@pytest.mark.parametrize(
    "name",
    [
        "plain",
        "it's",
        "a');alert(1);//",
        'x"><img src=x onerror=alert(1)>',
        "&amp;<b>",
        r"C:\Models\Bob's');alert(1);//.gguf",
    ],
)
def test_example_button_passes_the_name_through_unchanged(name):
    """Decode the onclick attribute the way a browser does, run it, and check
    slLoadExample received exactly the name and nothing else ran."""
    assert NODE, "node is required (CI's ubuntu runner has it)"
    src = _read(APP_JS)
    script = "\n".join(
        [
            _js_function(src, "escHtml"),
            _js_function(src, "jsArg"),
            _js_function(src, "slExampleButton"),
            """
const name = JSON.parse(process.argv[1]);
const html = slExampleButton(name);
const m = html.match(/^<button onclick="([^"]*)"[^>]*>([^<]*)<\\/button>$/);
if (!m) { console.log(JSON.stringify({error: 'shape', html})); process.exit(0); }
const decode = s => s.replace(/&quot;/g, '"').replace(/&#39;/g, "'")
  .replace(/&lt;/g, '<').replace(/&gt;/g, '>').replace(/&amp;/g, '&');
const calls = [];
let ran = 'ok';
try { new Function('slLoadExample', 'alert', decode(m[1]))(a => calls.push(a), () => { ran = 'alert'; }); }
catch (e) { ran = 'syntax: ' + e.message; }
console.log(JSON.stringify({calls, ran, label: decode(m[2])}));
""",
        ]
    )
    out = subprocess.run(
        [NODE, "-e", script, json.dumps(name)], capture_output=True, text=True, timeout=30
    )
    assert out.returncode == 0, out.stderr
    got = json.loads(out.stdout)
    assert got.get("error") is None, got
    assert got["ran"] == "ok"
    assert got["calls"] == [name]
    assert got["label"] == name
