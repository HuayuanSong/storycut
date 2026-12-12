import hashlib
from contextlib import contextmanager

import httpx
import numpy as np
import pytest
import soundfile as sf

from storycut import download, speech


@pytest.fixture(autouse=True)
def clear_speech_cache():
    speech.synthesize.cache_clear()
    yield
    speech.synthesize.cache_clear()


def test_overlong_scene_stops_at_the_first_oversized_chunk(monkeypatch):
    calls = []

    class Voice:
        def create(self, text, **kwargs):
            calls.append(text)
            return np.ones(2100), 100

    monkeypatch.setattr(speech, "load_voice", Voice)
    with pytest.raises(ValueError, match="too long"):
        speech.synthesize("First. Second. Third.", "Emma · British")
    assert calls == ["First.", "Second."]


def test_corrupt_voice_cache_is_replaced_only_after_verification(tmp_path, monkeypatch):
    bank = tmp_path / "voices-v1.0.bin"
    bank.write_bytes(b"partial")
    monkeypatch.setenv("STORYCUT_CACHE", str(tmp_path))
    monkeypatch.setattr(download, "VOICE_SHA256", hashlib.sha256(b"complete").hexdigest())
    responses = iter([b"incomplete", b"complete"])

    @contextmanager
    def fetch(method, url, **kwargs):
        yield httpx.Response(200, content=next(responses), request=httpx.Request(method, url))

    monkeypatch.setattr(httpx, "stream", fetch)
    with pytest.raises(ValueError, match="integrity"):
        download.cached_release(bank.name)
    assert bank.read_bytes() == b"partial" and not bank.with_suffix(".part").exists()
    assert download.cached_release(bank.name).read_bytes() == b"complete"
    assert download.cached_release(bank.name) == bank


def test_measurement_and_render_share_speech_but_voice_and_edits_invalidate_it(tmp_path, monkeypatch):
    calls = []
    class Voice:
        def create(self, text, **kwargs):
            calls.append((text, kwargs["voice"]))
            return np.ones(12000, dtype=np.float32) * 0.1, 24000
    monkeypatch.setattr(speech, "load_voice", Voice)
    texts = ["First scene.", "Second scene."]
    preview = tmp_path / "preview.wav"
    durations = speech.measure_narration(texts, "Heart · American", preview)
    assert durations == [0.62, 0.62]
    assert sf.info(preview).duration == pytest.approx(1.24)
    duration, captions = speech.narrate(texts[0], "Heart · American", tmp_path / "scene.wav")
    assert duration == 0.62
    assert captions == [(0.0, 0.5, texts[0])]
    assert len(calls) == 2
    speech.measure_narration(texts[:1], "Emma · British")
    speech.measure_narration(["Edited scene."], "Heart · American")
    assert len(calls) == 4
