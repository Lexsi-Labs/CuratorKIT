"""An HTTP error from Ollama is not reported as "Is Ollama running?"."""

from __future__ import annotations

import io
import urllib.error
import urllib.request

import pytest

from curatorkit.llm.ollama import OllamaBackend


def _raise(exc):
    def urlopen(*args, **kwargs):
        raise exc

    return urlopen


def test_unknown_model_is_reported_with_its_status(monkeypatch):
    err = urllib.error.HTTPError(
        "http://localhost:11434/api/chat", 404, "Not Found", {}, io.BytesIO(b'{"error": "model \'x\' not found"}')
    )
    monkeypatch.setattr(urllib.request, "urlopen", _raise(err))
    with pytest.raises(RuntimeError, match=r"HTTP 404.*model 'x' not found") as info:
        OllamaBackend(model="x")._call([{"role": "user", "content": "hi"}])
    assert not isinstance(info.value, ConnectionError)
    assert info.value.__cause__ is err  # headers (Retry-After) stay reachable


def test_refused_connection_still_says_ollama_may_not_be_running(monkeypatch):
    monkeypatch.setattr(urllib.request, "urlopen", _raise(urllib.error.URLError("refused")))
    with pytest.raises(ConnectionError, match="Is Ollama running"):
        OllamaBackend(model="x")._call([{"role": "user", "content": "hi"}])
