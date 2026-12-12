from unittest.mock import Mock

import gradio as gr
import httpx
import pytest

import app
from storycut import media, render
from storycut.storyboard import EXAMPLE


def test_unavailable_motion_is_reported_before_spending_time_on_a_render(monkeypatch):
    monkeypatch.setattr(app, "MOTION_AVAILABLE", False)
    render_job = Mock()
    monkeypatch.setattr(app, "render_storyboard", render_job)
    with pytest.raises(gr.Error, match="AI motion is temporarily unavailable"):
        app.make_video(EXAMPLE.title, EXAMPLE.rows(), next(iter(app.VOICES)), "Portrait · 9:16", None, True)
    render_job.assert_not_called()


def test_image_search_failure_cannot_be_misreported_as_gpu_failure(tmp_path, monkeypatch):
    monkeypatch.setattr(render, "OUTPUTS", tmp_path)
    monkeypatch.setattr(render, "narrate", lambda *_: (7.5, [(0., 7., "Test")]))
    monkeypatch.setattr(media, "search_commons", Mock(side_effect=httpx.ReadTimeout("timeout")))
    motion = Mock()
    monkeypatch.setattr(render, "make_motion_clip", motion)
    with pytest.raises(gr.Error, match="Wikimedia Commons.*upload") as error:
        app.make_video(EXAMPLE.title, EXAMPLE.rows(), next(iter(app.VOICES)), next(iter(app.FORMATS)), None, True)
    assert "GPU" not in str(error.value)
    motion.assert_not_called()
    assert not list(tmp_path.iterdir())


def test_writer_outage_preserves_timing_and_example(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "WRITER_AVAILABLE", False)
    monkeypatch.setattr(app, "OUTPUTS", tmp_path)
    monkeypatch.setattr(app, "clean_old_exports", lambda: None)
    monkeypatch.setattr(app, "measure_narration", lambda *_: [7.5] * 4)
    args = EXAMPLE.title, EXAMPLE.rows(), next(iter(app.VOICES)), 30
    assert "Ready to fit" in app.check_narration(*args)[0]
    with pytest.raises(gr.Error, match="temporarily unavailable"):
        app.suggest_revision(*args, None)


@pytest.mark.parametrize("change", ["narration", "voice", "seconds", "title"])
def test_stale_suggestion_cannot_overwrite_edits(change):
    voice, seconds, title = next(iter(app.VOICES)), 45, EXAMPLE.title
    rows = EXAMPLE.rows()
    revision = {"base": app.revision_key(EXAMPLE, voice, seconds), "rows": rows}
    if change == "narration":
        rows[0][1] = "An edit I want to keep."
    elif change == "voice":
        voice = "Emma · British"
    elif change == "seconds":
        seconds = 60
    else:
        title = "My new title"
    with pytest.raises(gr.Error, match="changed after"):
        app.accept_revision(title, rows, voice, seconds, revision)


def test_revision_requires_explicit_acceptance(monkeypatch):
    revised = EXAMPLE.model_copy(update={"scenes": [
        scene.model_copy(update={"narration": "A suggested change."}) for scene in EXAMPLE.scenes
    ]})
    monkeypatch.setattr(app, "measure_narration", lambda *_: [10, 10, 10, 10])
    monkeypatch.setattr(app, "revise_storyboard", lambda *_: revised)
    rows = EXAMPLE.rows()
    voice = next(iter(app.VOICES))
    panel, suggestions, message, state = app.suggest_revision(EXAMPLE.title, rows, voice, 45, None)
    assert rows == EXAMPLE.rows()
    assert suggestions[0][1] == "A suggested change."
    assert "current script is unchanged" in message
    applied, _, cleared, hidden = app.accept_revision(EXAMPLE.title, rows, voice, 45, state)
    assert applied == revised.rows()
    assert cleared is None and hidden["visible"] is False


def test_render_receives_the_selected_target(monkeypatch):
    received = []
    def render(*args, **kwargs):
        received.append(kwargs["target_seconds"])
        return "video", "bundle", [], {"duration_seconds": 60, "render_seconds": 2}
    monkeypatch.setattr(app, "render_storyboard", render)
    app.make_video(EXAMPLE.title, EXAMPLE.rows(), next(iter(app.VOICES)), "Portrait · 9:16", None, False, 60)
    assert received == [60]
