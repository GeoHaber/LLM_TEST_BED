"""requirements.txt mirrors pyproject.toml: one dependency list, two formats."""

import os
import re
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _norm(spec: str) -> str:
    name, rest = re.match(r"([A-Za-z0-9_.\-]+)(.*)", spec.strip()).groups()
    return re.sub(r"[-_.]+", "-", name).lower() + rest.replace(" ", "")


def _pyproject() -> set[str]:
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        deps = tomllib.load(f)["project"]["dependencies"]
    # zen-core-libs is the sibling checkout, not a PyPI package
    return {_norm(d) for d in deps if not d.startswith("zen-core-libs")}


def _requirements() -> set[str]:
    with open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8") as f:
        lines = [ln.split("#")[0].strip() for ln in f]
    return {_norm(ln) for ln in lines if ln}


def test_requirements_mirror_pyproject():
    assert _requirements() == _pyproject()


def test_gguf_is_not_declared():
    # zen_core_libs uses its built-in struct GGUF header parser; gguf is not needed.
    assert not any(d.startswith("gguf") for d in _pyproject())
    assert not any(d.startswith("gguf") for d in _requirements())


def test_no_doc_lives_in_two_places():
    # docs/ once held byte-identical copies of root docs; one drifts the moment it is edited
    root_docs = {f for f in os.listdir(ROOT) if f.endswith(".md")}
    copies = root_docs & set(os.listdir(os.path.join(ROOT, "docs")))
    assert not copies


def _read(name: str) -> str:
    with open(os.path.join(ROOT, name), encoding="utf-8") as f:
        return f.read()


def test_docs_state_the_model_limit_the_ui_enforces():
    cap = int(re.search(r"selectedModels\.length >= (\d+)\)", _read("app.js")).group(1))
    for doc in ("README.md", "HOW_TO_USE.md"):
        claims = {int(n) for n in re.findall(r"1[–-](\d+) model", _read(doc))}
        claims |= {int(n) for n in re.findall(r"up to (\d+) local GGUF models", _read(doc))}
        assert claims == {cap}, f"{doc} says {claims}, the UI allows {cap}"


def test_docs_do_not_claim_zena_reads_how_to_use():
    # Zena's persona is _CHAT_SYSTEM in app.js; nothing loads HOW_TO_USE.md
    assert "const _CHAT_SYSTEM" in _read("app.js")
    for doc in ("README.md", "HOW_TO_USE.md"):
        text = _read(doc)
        assert "Zena's system prompt" not in text
        assert "the full content of this HOW_TO_USE document" not in text
