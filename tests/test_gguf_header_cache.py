"""The model list and the context cap read the real GGUF header.

A file name says little (no trained context length). The header says it, and
the backend fills a header cache in a background thread. That thread needs the
`gguf` package; without it the thread died on the first model and the context
cap never applied.
"""

import os
import threading

import gguf
from conftest import START_GGUF_FILL, SUITE_STORE, wait_until
from zen_core_libs.llm import gguf_utils

import comparator_backend as cb


def _tiny_gguf(path: str, arch: str, ctx: int) -> str:
    w = gguf.GGUFWriter(path, arch)
    w.add_context_length(ctx)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


def test_the_background_fill_reads_the_header(tmp_path):
    path = _tiny_gguf(str(tmp_path / "plain.gguf"), "llama", 2048)  # nothing in the name
    assert cb._effective_n_ctx_for_path(path, 8192) == 8192  # name only: no cap known yet
    cb.background_fill_gguf_cache([path])
    meta = cb.extract_gguf_metadata(path)
    assert meta["architecture"] == "llama" and meta["context_length"] == 2048
    assert cb._effective_n_ctx_for_path(path, 8192) == 2048


def test_the_header_cache_is_written_to_the_suite_store(tmp_path):
    path = _tiny_gguf(str(tmp_path / "other.gguf"), "llama", 512)
    cb.background_fill_gguf_cache([path])
    cache = gguf_utils._GGUF_META_CACHE_PATH
    assert os.path.abspath(cache).startswith(os.path.abspath(SUITE_STORE)), cache
    assert os.path.exists(cache)


def test_one_header_fill_runs_at_a_time(monkeypatch):
    # every model scan asks for a fill; overlapping fills re-read the same headers
    release = threading.Event()
    started = []

    def slow_fill(paths):
        started.append(paths)
        release.wait(5)

    monkeypatch.setattr(cb, "background_fill_gguf_cache", slow_fill)
    for _ in range(3):
        START_GGUF_FILL(["a.gguf"])
    wait_until(lambda: started, what="the fill started")
    assert len(started) == 1
    release.set()
    wait_until(lambda: not cb._gguf_fill_thread.is_alive(), what="the fill finished")
    START_GGUF_FILL(["b.gguf"])  # a later scan fills again
    wait_until(lambda: len(started) == 2, what="the second fill started")
