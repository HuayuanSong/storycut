---
title: Storycut
emoji: 🎞️
colorFrom: green
colorTo: yellow
sdk: gradio
sdk_version: 6.31.0
python_version: "3.12.12"
app_file: app.py
pinned: false
license: mit
hf_oauth: true
models:
  - Qwen/Qwen3-4B-Instruct-2507
  - hexgrad/Kokoro-82M
  - Lightricks/LTX-Video
---

# Storycut

**[Try Storycut on Hugging Face Spaces](https://huggingface.co/spaces/huathedev/storycut)**

Turn a topic into an editable, narrated short video, with a Gradio interface and a small pipeline designed for Hugging Face ZeroGPU.

**39-second demo** · See how Storycut turns an edited Qwen3 storyboard and four photos into *Morning in Copenhagen*, a 30-second film with Kokoro narration and captions. [Photo credits](https://github.com/HuayuanSong/storycut/blob/main/docs/morning-in-copenhagen.md)

https://github.com/user-attachments/assets/7bb1408a-1797-4c23-8fd2-84b3dde648ec

Write a topic, review the AI storyboard, then export a portrait or landscape MP4 with photography, gentle motion, speech, and captions. The download bundle includes the storyboard, SRT subtitles, and image credits. The example storyboard is explicitly labelled as prewritten.

Choose a 30-, 45-, or 60-second target. **Check narration length** measures real speech with your selected voice and provides a listening preview. Small differences are fitted with pitch-preserving tempo changes of at most 10% and, when needed, up to 0.35 seconds of extra pause per scene. Larger mismatches stop before images or video generation. **Expand/Shorten script to fit** proposes a revision for review; **Use this revision** applies it. Your existing script remains intact until then.

Enable **Animate images with AI** in the editor for generated moving footage. LTX-Video uses each source image and its scene's heading, narration and image-search subject to create a short shot. The option is off by default; photo mode remains available without a video-generation GPU call.

You can keep editing while a job runs. The editor applies a result only while it matches your current work. Loading the example or generating a replacement storyboard clears uploaded images and resets AI motion. Revising the current story keeps its images. Script expansion filters out sentences already spoken or added elsewhere in the suggestion.

## How it works

```mermaid
flowchart TD
    U[Topic + optional source notes] --> UI[Gradio interface on Hugging Face Spaces]
    UI --> Q[Qwen3 4B Instruct · ZeroGPU]
    Q --> V[Validate JSON and word budget · at most one correction]
    V --> E[User edits headings, narration and image searches]
    E --> I[Wikimedia Commons API or uploaded images]
    I -. Search still busy after retry .-> O[Openverse index of Commons photos]
    O -. File IDs for verification .-> I
    E --> K[Kokoro 82M ONNX · CPU narration]
    I --> P[Pillow · crop images and draw overlays]
    I --> L[Optional LTX-Video 2B distilled · ZeroGPU]
    E --> L
    K --> C[Measure speech against selected duration]
    C --> R[Large mismatch · offer a revision for review]
    R --> Q
    C --> T[Fit small gaps · adjust speech and caption timings]
    P --> F[FFmpeg · CPU video assembly]
    L --> F
    T --> F
    F --> D[MP4 preview + downloadable ZIP]
```

Storyboard generation and optional AI motion lease a GPU. AI motion requests one bounded lease per scene; downloads, speech and encoding stay outside those leases. No Cloudflare account, paid inference API, or stock-media key is needed at runtime. Hosting still requires an eligible Hugging Face account; visitor GPU quotas and queues apply to both text and video generation.

## Run locally

Use Python 3.12 or 3.13 (Kokoro ONNX currently requires Python below 3.14). The Space uses Python 3.12.12 and a PyTorch version supported by ZeroGPU:

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python app.py
```

Open **http://127.0.0.1:7865**. The first generation downloads roughly 8 GB of text-model weights; narration downloads a roughly 330 MB ONNX model and a voice bank. Weights are cached outside the repository. Apple Silicon uses MPS; ordinary CPU inference is possible but slower. Local inference does not consume a Hugging Face hosted-inference quota.

The first AI-motion run also downloads roughly 6 GB of video weights and 19 GB of T5 text-encoder weights. Hosted ZeroGPU preloads the models at startup as required by its CUDA allocation system; local development loads the video model on demand. LTX uses the revision-pinned `ltxv-2b-0.9.8-distilled.safetensors` checkpoint, eight distilled timesteps, and Diffusers' `LTXConditionPipeline`. The 0.9.5 repository supplies the compatible 2B configs and T5/tokenizer; the transformer and VAE weights both come from the 0.9.8 checkpoint.

## Deploy to Hugging Face

The deployment check verifies the runtime files and compiles the Python sources before upload. When adding a Python module or asset, include it in `scripts/deploy.py`. If the script model fails to load at startup, the editor, example, narration and photo exports remain available. A successful restart restores AI writing.

```sh
.venv/bin/python scripts/deploy.py --check
.venv/bin/hf auth login
.venv/bin/python scripts/deploy.py
```

Authenticate locally with a token that can create and write your Space; never commit or paste it into this app. The deployment script creates `<your-account>/storycut` as a public **ZeroGPU** Space and uploads only application files. It refuses to overwrite an unrelated existing Space or switch to paid hardware. `zero-a10g` is Hugging Face's API identifier for ZeroGPU, not a request to rent a dedicated A10G.

Free ZeroGPU hosting requires an eligible personal account with verified email and an account older than 30 days. Check the [current ZeroGPU requirements](https://huggingface.co/docs/hub/spaces-zerogpu). The first build/start downloads model weights. Deployment is verified only when the Space reaches `RUNNING` and completes a generation; local timings do not establish hosted performance.

## Scope and limits

- English narration, 2–6 editable scenes, at most 220 spoken words, 720p portrait or landscape at 24 fps. The initial word budget estimates Kokoro's speaking pace; real audio determines whether the script fits. Accepted scripts fit the chosen length within 0.25 seconds of scene-frame rounding. A script that cannot fit with modest pacing changes must be revised or given another target; it is never silently exported at a substantially different length.
- Photo mode adds gentle zoom. Optional AI motion generates 97 frames at 24 fps per scene (about four seconds), at 512×288 or 288×512, then adjusts playback to the narration and upscales to the 720p export. This is not native 720p generation. It can change image details and is labelled as AI-generated in the video. It does not include music, stock-video search, or video uploads.
- Automatic visuals come from Wikimedia Commons. If its full-text search reports overload twice, Storycut sends the scene’s image search terms to [Openverse](https://api.openverse.org/v1/) to find Commons file IDs. Storycut checks each file’s metadata with Commons and downloads only from Wikimedia. It can also try a broader subject. Only public-domain, CC0, or CC BY images qualify. Results are illustrative and need visual review. Upload one JPEG/PNG/WebP per scene to control the images.
- Source notes are optional pasted text; URLs are not fetched. The script is a draft, not a fact-checked report.
- Captions align to short generated speech chunks, not individual words, and follow any tempo adjustment. Re-rendering edited scenes does not call the LLM. Drafting may make one correction pass within its existing GPU lease; requesting a suggested revision uses a separate bounded call. A suggested revision can still need editing, so its actual narration length is measured and shown before acceptance.
- Speech is cached for up to 16 scene/voice combinations in memory, so checking length and then rendering usually reuses the same audio. Changing narration or narrator generates fresh speech. The listening preview uses natural pacing; the final export applies the indicated timing adjustments. Every bundle includes `timing.json` with the target, measured narration, tempo and scene timings.
- Temporary exports are removed after 24 hours when another render begins. The Gradio file cache also expires. Save your downloads; Spaces storage is ephemeral.
- Rendering is queued one job at a time. Storyboard writing has a separate queue. AI motion releases the GPU after each scene's inference; photo mode never requests one. If AI motion fails or quota runs out, the app reports the failure rather than silently substituting photos. Turn the option off to render without video-model inference.
- AI-motion bundles also contain `motion.json` with checkpoint revision, prompts, seeds and clip settings. Generated visuals are interpretations of the source photographs; keep their credits. They are not documentary footage.

## Development

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

Tests cover malformed model responses, bounded correction, revision acceptance, speech-cache invalidation, timing mismatch rejection, image validation, licensing filters, caption timestamps, failed-job cleanup, and actual FFmpeg exports. Timed exports check 30/45/60-second output, subtitle retiming, preserved audio pitch and the final spoken audio. Offline AI-motion tests use synthetic moving frames; an actual hosted model generation is a separate smoke test.

Suggested revisions use a unique number for each original scene. The app preserves scene order, headings and image searches and rejects suggestions with missing, duplicate or unknown scene numbers.

With Playwright Chromium installed, run `.venv/bin/python tests/check_editor_jobs.py` to exercise edits during queued jobs and the revision and download flow in a local browser. Run `.venv/bin/python tests/check_scrolling.py` against the public Space to check scrolling, uploads and motion controls without generating a video. Both scripts accept `PLAYWRIGHT_EXECUTABLE_PATH` for an existing Chrome installation.

[December 2026 audit](docs/code-review-2026-12-12.md) · [November 2026 code review](docs/code-review-2026-11-18.md)

`STORYCUT_MODEL` and `STORYCUT_MODEL_REVISION` can select another compatible Transformers model. The default text and speech models use pinned revisions. The Hugging Face builder supplies its exact ZeroGPU SDK version. Local development pins the tested SDK in `requirements-dev.txt`. `STORYCUT_DEVICE` overrides local device selection. `PORT` changes the local listening port.

## Credits

Application code: MIT. [Qwen3](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) and [Kokoro](https://huggingface.co/hexgrad/Kokoro-82M) weights: Apache 2.0. [Kokoro ONNX](https://github.com/thewh1teagle/kokoro-onnx): MIT. Figtree font: SIL Open Font License, included in `assets/FONT-LICENSE.txt`. Commons photographs retain their individual licenses; keep the generated `credits.txt` with your video when sharing.

Optional LTX-Video weights are subject to the [LTXV Open Weights License](https://huggingface.co/Lightricks/LTX-Video/blob/main/LTX-Video-Open-Weights-License-0.X.txt), including its use restrictions. Enabling AI motion is subject to those terms; the application's MIT license does not replace the model license. AI-generated visuals carry an on-screen label and a note in the credits.
