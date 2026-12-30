"""Gradio entrypoint, ready for a Hugging Face ZeroGPU Space."""

import json
import logging
import os
from pathlib import Path
import shutil
import tempfile
import time

import gradio as gr
from pydantic import ValidationError

from storycut.models import IS_SPACE, WRITER_AVAILABLE, WRITER_UNAVAILABLE, revise_storyboard, write_storyboard
from storycut.motion import prepare_motion
from storycut.render import FORMATS, OUTPUTS, MotionError, clean_old_exports, render_storyboard
from storycut.speech import VOICES, measure_narration
from storycut.storyboard import EXAMPLE, MAX_WORDS, from_editor
from storycut.timing import DurationMismatch, LENGTHS, plan_timing, validate_target, word_budget

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
MOTION_AVAILABLE = prepare_motion() if IS_SPACE else True
SCENE_HEADERS = ["On-screen heading", "Spoken narration", "Image search"]
REVISION_HEADERS = ["Scene", "Suggested narration"]
EXAMPLE_MESSAGE = "This example uses a prewritten script. You can edit each scene before making your video."


def editor_job(name, button, feedback, message, fn, inputs, staged, outputs, *, lane=None):
    """Run the typed API, then publish its processed values in the originating tab."""
    markup = ('<div class="job-status" role="status" aria-live="polite">'
              '<span class="job-spinner" aria-hidden="true"></span>'
              f'<span>{message}</span></div>')
    start_outputs = [button, feedback]
    if name == "suggest_revision":
        start_outputs.append(outputs[0])  # Hide the earlier suggestion while its replacement runs.
    start = button.click(
        fn=None, outputs=start_outputs, queue=False,
        js=f'() => window.storycutJobs.begin("{name}", {json.dumps(markup)})',
    )
    job = start.then(
        fn, inputs, staged, api_name=name, api_visibility="public" if lane else "private",
        concurrency_limit=1, concurrency_id=lane, queue=bool(lane),
        show_progress="minimal", show_progress_on=[feedback], trigger_mode="once",
    )
    # Layout selections and server-side State have no browser value to copy.
    values = [component for component in staged if not isinstance(component, (gr.Tabs, gr.Column, gr.State))]
    job.success(
        fn=None, inputs=values, outputs=[*outputs, button, feedback], queue=False,
        js=f'(...values) => window.storycutJobs.finish("{name}", {len(outputs)}, ...values)',
    )
    job.failure(
        fn=None, outputs=[button, feedback], queue=False,
        js=f'() => window.storycutJobs.release("{name}")',
    )


def draft(topic, notes, tone, seconds, progress=gr.Progress()):
    progress(0, desc="Writing your storyboard · first run may need to load the model")
    start = time.monotonic()
    try:
        board = write_storyboard(topic, notes, tone, int(seconds))
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        logger.exception("Storyboard generation failed")
        raise gr.Error("The script model could not finish. If your GPU allowance is exhausted, try later; you can still edit and render an existing storyboard.") from exc
    status = (f"Draft ready · {board.word_count} words · generated in {time.monotonic()-start:.0f}s. "
              "Review the wording and facts, then check the narration length.")
    if abs(board.word_count - word_budget(int(seconds))) > word_budget(int(seconds)) * 0.1:
        status += " The draft is outside the estimated word budget; a timing check will show whether it needs revision."
    return board.title, board.rows(), status, gr.Tabs(selected="edit"), seconds


def timing_message(durations, seconds):
    summary = f"**Narration: {sum(durations):.1f} seconds · Target: {seconds} seconds.** "
    try:
        plan = plan_timing(durations, seconds)
    except DurationMismatch:
        action = "Expand" if sum(durations) < seconds else "Shorten"
        return summary + f"{action} the script to fit, edit it yourself, or choose another length."
    return summary + f"Ready to fit with gentle pacing adjustments. Expected export: {sum(plan.scene_seconds):.1f} seconds."


def check_narration(title, rows, voice, seconds, progress=gr.Progress()):
    job = None
    try:
        validate_target(seconds)
        board = from_editor(title, rows)
        progress(0, desc="Measuring narration with your selected voice")
        clean_old_exports()
        job = Path(tempfile.mkdtemp(prefix="video-", dir=OUTPUTS))
        audio = job / "narration.wav"
        durations = measure_narration([scene.narration for scene in board.scenes], voice, audio)
        try:
            plan_timing(durations, seconds)
            revision_button = gr.update(value="Script fits target", interactive=False)
        except DurationMismatch:
            action = "Expand" if sum(durations) < seconds else "Shorten"
            revision_button = gr.update(value=f"{action} script to fit", interactive=True)
        return timing_message(durations, seconds), gr.update(value=str(audio), visible=True), revision_button
    except Exception as exc:
        if job is not None:
            shutil.rmtree(job, ignore_errors=True)
        logger.exception("Narration check failed")
        raise gr.Error(str(exc) if isinstance(exc, ValueError) else "Narration could not be measured. Please try again.") from exc


def revision_key(board, voice, seconds):
    return board.model_dump_json(), voice, seconds


def suggest_revision(title, rows, voice, seconds, notes, progress=gr.Progress()):
    try:
        if not WRITER_AVAILABLE:
            raise ValueError(WRITER_UNAVAILABLE)
        validate_target(seconds)
        board = from_editor(title, rows)
        progress(0, desc="Measuring your script before revising it")
        durations = measure_narration([scene.narration for scene in board.scenes], voice)
        progress(0.3, desc="Revising narration to fit · waiting for the script model")
        revised = revise_storyboard(board, seconds, sum(durations), notes)
        progress(0.8, desc="Measuring the suggested revision")
        revised_durations = measure_narration([scene.narration for scene in revised.scenes], voice)
        state = {"base": revision_key(board, voice, seconds), "rows": revised.rows()}
        review = "**Suggested revision — your current script is unchanged.** " + timing_message(revised_durations, seconds)
        return gr.update(visible=True), [[scene.heading, scene.narration] for scene in revised.scenes], review, state
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except Exception as exc:
        logger.exception("Script revision failed")
        raise gr.Error("The revision could not finish. Your script is unchanged. If your GPU allowance is exhausted, try later or edit it yourself.") from exc


def accept_revision(title, rows, voice, seconds, revision):
    board = from_editor(title, rows)
    if not revision or revision.get("base") != revision_key(board, voice, seconds):
        raise gr.Error("The script, voice or target changed after this revision was requested. Generate a fresh suggestion to keep your edits safe.")
    return revision["rows"], "Revision applied. Review your script before rendering.", None, gr.update(visible=False)


def make_video(title, rows, voice, aspect, uploads, ai_motion=False, target_seconds=30, progress=gr.Progress()):
    if ai_motion and not MOTION_AVAILABLE:
        raise gr.Error("AI motion is temporarily unavailable. Turn it off to make a photo video.")
    try:
        board = from_editor(title, rows)
        video, bundle, gallery, stats = render_storyboard(
            board, voice, aspect, uploads,
            progress=lambda value, description: progress(value, desc=description),
            ai_motion=ai_motion,
            target_seconds=target_seconds,
        )
    except ValidationError as exc:
        raise gr.Error(f"Check the storyboard: every scene needs a heading, narration, and image search. Keep it to {MAX_WORDS} spoken words or fewer.") from exc
    except ValueError as exc:
        raise gr.Error(str(exc)) from exc
    except MotionError as exc:
        logger.exception("AI motion failed")
        raise gr.Error("AI motion could not finish. The GPU may be busy or your daily allowance may be exhausted. Try later, or turn off AI motion to make a photo video.") from exc
    except Exception as exc:
        logger.exception("Video render failed")
        raise gr.Error("The video could not be completed. Please retry in a moment.") from exc
    info = (f"**Your video is ready.** {stats['duration_seconds']:.0f} seconds · "
            f"{target_seconds}-second target · "
            f"{len(board.scenes)} scenes · rendered in {stats['render_seconds']:.0f}s. "
            "Download the bundle for your MP4, captions, storyboard, and image credits.")
    if ai_motion:
        info += " **AI motion enabled:** each image was animated with LTX-Video and adjusted to fit its narration. Review the generated visuals before sharing."
    return video, bundle, gallery, info, gr.Tabs(selected="watch")


def build_app():
    gr.set_static_paths(paths=[ASSETS / "example", ASSETS / "Figtree.ttf"])
    with gr.Blocks(title="Storycut · Short video maker", analytics_enabled=False,
                   delete_cache=(3600, 86400)) as demo:
        demo.load(fn=None, js=(ASSETS / "editor-jobs.js").read_text(), queue=False)
        with gr.Row(elem_id="masthead"):
            gr.HTML((ASSETS / "header.html").read_text(), apply_default_css=False, min_width=0,
                    js_on_load="""element.querySelector('.guide').onclick = () => element.querySelector('dialog').showModal()""")
            if IS_SPACE:
                gr.LoginButton(value="Sign in", size="sm", scale=0, min_width=0, elem_id="login")
        with gr.Tabs(selected="idea", elem_id="workspace") as tabs:
            with gr.Tab("Idea", id="idea", elem_id="idea-panel"):
                with gr.Row(elem_id="start"):
                    with gr.Column(elem_id="brief", min_width=0):
                        gr.HTML('<h1>Start with an idea</h1><p>Turn a topic into a narrated short video with photos and captions.</p>',
                                apply_default_css=False, elem_classes="intro")
                        topic = gr.Textbox(label="What is your video about?", elem_id="story-topic",
                                           placeholder="Why does a walk in the woods feel so good?",
                                           lines=3, max_lines=8)
                        with gr.Accordion("Add source notes", open=False, elem_id="notes-toggle"):
                            notes = gr.Textbox(label="Facts you want the script to use", elem_id="source-notes",
                                               placeholder="Paste facts or an excerpt you can use. Links alone are not fetched.",
                                               lines=4)
                        with gr.Row(elem_classes="settings"):
                            tone = gr.Dropdown(["Clear & curious", "Warm & reflective", "Punchy & upbeat"],
                                               value="Clear & curious", label="Story tone", min_width=0,
                                               filterable=False)
                            seconds = gr.Radio(list(LENGTHS), value=30, label="Duration", min_width=0,
                                               elem_classes="duration")
                        if not WRITER_AVAILABLE:
                            gr.Markdown(WRITER_UNAVAILABLE)
                        write = gr.Button("Write my storyboard", variant="primary", size="lg",
                                          interactive=WRITER_AVAILABLE, elem_id="write")
                        write_feedback = gr.HTML("", elem_id="storyboard-progress", elem_classes="job-feedback")
                    with gr.Column(elem_id="sample", min_width=0):
                        with gr.Row(elem_id="sample-head"):
                            gr.HTML('<h2>Example video</h2>', apply_default_css=False, min_width=0)
                            example = gr.Button("Edit this example", variant="secondary", scale=0,
                                                min_width=0, elem_id="example-button")
                        gr.HTML((ASSETS / "preview.html").read_text(), elem_id="sample-player",
                                apply_default_css=False, js_on_load=(ASSETS / "preview.js").read_text())
            with gr.Tab("Storyboard", id="edit", elem_id="edit-panel"):
                gr.HTML("<h1>Shape your story</h1>", apply_default_css=False, elem_classes="intro")
                status = gr.Markdown("Write a storyboard from the Idea tab, load the example or fill in the scenes below.")
                title = gr.Textbox(label="Video title", elem_id="story-title", placeholder="Your title")
                editor = gr.Dataframe(headers=SCENE_HEADERS, elem_id="storyboard-editor",
                                      datatype="str", type="array", row_count=4,
                                      column_count=3, wrap=True, interactive=True,
                                      column_widths=["22%", "53%", "25%"], show_row_numbers=True,
                                      label="Your storyboard · double-click to edit", max_height=1200)
                with gr.Row(elem_classes="settings"):
                    voice = gr.Dropdown(list(VOICES), value=next(iter(VOICES)), label="Narrator", filterable=False)
                    aspect = gr.Radio(list(FORMATS), value=next(iter(FORMATS)), label="Video format", scale=2)
                    edit_seconds = gr.Radio(list(LENGTHS), value=30, label="Duration", elem_classes="duration")
                length_status = gr.Markdown("Check the narration length to hear your script and see whether it fits.")
                with gr.Row():
                    check = gr.Button("Check narration length", variant="secondary")
                    revise = gr.Button("Revise script to fit", variant="secondary", interactive=False, visible=WRITER_AVAILABLE)
                length_feedback = gr.HTML("", elem_classes="job-feedback")
                revision_feedback = gr.HTML("", elem_classes="job-feedback")
                narration = gr.Audio(label="Narration preview · before pacing adjustments", type="filepath", interactive=False, visible=False)
                revision_state = gr.State(None)
                with gr.Column(visible=False) as revision_panel:
                    revision_status = gr.Markdown()
                    revision_rows = gr.Dataframe(headers=REVISION_HEADERS,
                                                 datatype="str", type="array", interactive=False, wrap=True)
                    with gr.Row():
                        accept = gr.Button("Use this revision", variant="primary")
                        discard = gr.Button("Keep my current script", variant="secondary")
                gr.Markdown("Checking the length uses no GPU time. Revising uses the script model. You can review changes before accepting them."
                            if WRITER_AVAILABLE else WRITER_UNAVAILABLE)
                gr.Markdown("Photos come from Wikimedia Commons. If its search stays busy, Storycut sends the image search terms to Openverse to find Commons files.")
                with gr.Accordion("Use your own images · optional", open=False):
                    uploads = gr.File(label="One image for each scene, in scene order", file_count="multiple", file_types=[".jpg", ".jpeg", ".png", ".webp"], type="filepath")
                    gr.Markdown("Upload images you have permission to use, or leave this empty for Wikimedia Commons.")
                ai_motion = gr.Checkbox(value=False, label="Animate images with AI · experimental",
                                        interactive=MOTION_AVAILABLE,
                                        info="Generate moving footage from each image and its storyboard text. Slower; uses your free GPU allowance.")
                motion_info = gr.Markdown(
                    "LTX-Video creates about **4 seconds of motion per scene**, then playback is adjusted to fit the narration. "
                    "Clips are generated at 512 × 288 (or portrait) and exported at 720p. "
                    "Generated details can differ from the original photo. "
                    "By enabling AI motion, you agree to the [LTX model use terms](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt).",
                    visible=False)
                ai_motion.change(fn=None, inputs=ai_motion, outputs=motion_info, queue=False,
                                 js='enabled => [{__type__: "update", visible: enabled}]')
                if not MOTION_AVAILABLE:
                    gr.Markdown("AI motion is temporarily unavailable. You can still create photo videos.")
                render = gr.Button("Make my video", variant="primary", size="lg")
                render_feedback = gr.HTML("", elem_id="video-progress", elem_classes="job-feedback")
                gr.Markdown("Your video will fit the selected length with small pacing changes. If the script needs a substantial rewrite, we’ll flag it before rendering.")
            with gr.Tab("Export", id="watch", elem_id="watch-panel"):
                gr.HTML("<h1>Watch and download</h1>", apply_default_css=False, elem_classes="intro")
                result = gr.Markdown("Choose **Make my video** in the storyboard editor to create your MP4 and download bundle.")
                back = gr.Button("Open storyboard", elem_id="return-to-edit")
                back.click(fn=None, outputs=tabs, queue=False, js="() => ({__type__: 'update', selected: 'edit'})")
                with gr.Column(elem_id="export-media"):
                    video = gr.Video(label="Your short video", elem_id="export-video", interactive=False, height=520, buttons=["download"])
                    bundle = gr.File(label="Download the full bundle · MP4 + captions + storyboard + credits", interactive=False)
                    with gr.Accordion("Images used in this video", open=False):
                        gallery = gr.Gallery(label="Scene images", columns=4, height=230, interactive=False)
                    gr.Markdown("Keep **credits.txt** with your video when sharing Commons images. Save your files before the temporary downloads expire.")
        gr.HTML((ASSETS / "footer.html").read_text(), apply_default_css=False, elem_id="app-footer")
        # Typed staging retains Gradio's normal file processing and the public API
        # response formats. No queued job writes directly to an editable field.
        with gr.Column(visible=False):
            staging_tabs = gr.Tabs()
            staging_panel = gr.Column()
            draft_outputs = [gr.Textbox(label=title.label), gr.Dataframe(headers=SCENE_HEADERS, label=editor.label),
                             gr.Markdown(), staging_tabs, gr.Radio(list(LENGTHS), label=edit_seconds.label)]
            timing_outputs = [gr.Markdown(), gr.Audio(type="filepath", label=narration.label), gr.Button()]
            revision_outputs = [staging_panel, gr.Dataframe(headers=REVISION_HEADERS), gr.Markdown(), revision_state]
            accepted_outputs = [gr.Dataframe(headers=SCENE_HEADERS), gr.Markdown(), revision_state, staging_panel]
            render_outputs = [gr.Video(label=video.label), gr.File(label=bundle.label),
                              gr.Gallery(label=gallery.label), gr.Markdown(), staging_tabs]

        video_fields = [video, bundle, gallery, result]
        timing_fields = [length_status, narration, revise]
        edited_fields = [*video_fields, *timing_fields, revision_panel]
        project_fields = [title, editor, status, tabs, edit_seconds, uploads, ai_motion, *edited_fields]
        script_inputs = [title, editor, voice, edit_seconds]
        editor_job("draft", write, write_feedback, "Writing your storyboard… A GPU may need to become available first.",
                   draft, [topic, notes, tone, seconds], draft_outputs, project_fields, lane="writer")
        editor_job("check_narration", check, length_feedback, "Checking narration length with your selected voice…",
                   check_narration, script_inputs, timing_outputs, timing_fields, lane="renderer")
        editor_job("suggest_revision", revise, revision_feedback, "Preparing a suggested revision…",
                   suggest_revision, [*script_inputs, notes], revision_outputs,
                   [revision_panel, revision_rows, revision_status], lane="renderer")
        editor_job("accept_revision", accept, revision_feedback, "Applying your revision…",
                   accept_revision, [*script_inputs, revision_state], accepted_outputs, [editor, status, *edited_fields])
        editor_job("render", render, render_feedback,
                   "Making your video… Preparing your scenes. AI motion may also need to wait for a GPU.",
                   make_video, [title, editor, voice, aspect, uploads, ai_motion, edit_seconds],
                   render_outputs, [*video_fields, tabs], lane="renderer")

        example_values = [EXAMPLE.title, {"headers": SCENE_HEADERS, "data": EXAMPLE.rows(), "metadata": None},
                          EXAMPLE_MESSAGE, 30]
        example.click(fn=None, outputs=project_fields, queue=False,
                      js=f'() => window.storycutJobs.project(...{json.dumps(example_values)})')
        # Invalidate in the tab. Replacing a project also clears dependent fields
        # explicitly so loading an identical example still resets the workspace.
        gr.on([control.change for control in script_inputs] + [seconds.input], fn=None, outputs=edited_fields,
              js="() => window.storycutJobs.scriptChanged()", queue=False)
        gr.on([aspect.change, uploads.change, ai_motion.change], fn=None, outputs=video_fields,
              js="() => window.storycutJobs.mediaChanged()", queue=False)
        gr.on([topic.change, tone.change], fn=None, js='() => window.storycutJobs.invalidate("draft")', queue=False)
        notes.change(fn=None, outputs=revision_panel, js='() => window.storycutJobs.notesChanged()', queue=False)
        discard.click(fn=None, outputs=revision_panel, js='() => window.storycutJobs.discard()', queue=False)
        seconds.input(fn=None, inputs=seconds, outputs=edit_seconds, js="value => value", queue=False)
        edit_seconds.change(fn=None, inputs=edit_seconds, outputs=seconds, js="value => value", queue=False)
    return demo


if __name__ == "__main__":
    OUTPUTS.mkdir(exist_ok=True)
    theme = gr.themes.Base(primary_hue="lime", secondary_hue="slate", neutral_hue="stone",
                           font=["Figtree", "Arial", "sans-serif"], text_size="lg")
    build_app().queue(max_size=12).launch(
        server_name="0.0.0.0" if IS_SPACE else "127.0.0.1",
        server_port=int(os.getenv("PORT", "7865" if not IS_SPACE else "7860")),
        theme=theme, css_paths=ASSETS / "style.css", max_file_size="15mb",
        js=(ASSETS / "resize-embed.js").read_text(),
        allowed_paths=[str(OUTPUTS)], footer_links=[], show_error=False,
    )
