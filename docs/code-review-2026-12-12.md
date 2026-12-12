# StoryCut audit · 12 December 2026

The highest-impact finding was a silent mix-up during script revision. A valid response in reverse order attached the orchard narration to the train scene. Both expansion and rewriting could produce this error. Revised scripts now carry explicit scene numbers.

## Scope

The starting point was GitHub `2521862` and Hugging Face `2716b80`. All 20 files in the original deployment manifest matched byte for byte. The review followed a topic through Qwen, the Gradio editor, Kokoro speech, image acquisition, optional LTX motion, FFmpeg and the downloadable archive. It also covered the embed, concurrency, error handling, caching and deployment.

## Findings and changes

| Priority | Observed behavior | Change and verification |
| --- | --- | --- |
| High | A reordered model response changed what was said over each image. | Match narration to original scene numbers. Keep the title, headings, order and image searches. Reject incomplete, repeated, noninteger and unknown numbers. Exercise reversed responses for both kinds of revision. |
| High | A simulated Qwen startup failure stopped the app before the editor loaded. | Isolate the hosted writer preload. An injected load error now leaves the editor and example available. A successful restart is needed to restore writing. |
| Medium | A simulated Commons HTTP 503 with motion enabled suggested the GPU quota was exhausted. The job had made zero GPU calls. | Report image search failures and damaged uploads at their source. Only a failure during animation suggests disabling motion. An API error returned with HTTP 200 no longer becomes a cached empty search. |
| Medium | Deployment validation passed after removing the entire Python package. | Use the same explicit manifest for validation and upload. Check for empty or missing files, unlisted Python modules and syntax errors before connecting. |
| Medium | The cached voice file bypassed the integrity check used at download time. | Stream the checksum of existing and downloaded files at voice loading time. Replace damaged files only after the replacement passes verification. |
| Low | Overlong scenes continued synthesizing speech after exceeding the 40-second limit. | Stop at the first chunk that crosses the limit. Test that subsequent chunks are skipped. |
| Low | On a narrow screen, the workspace moved about 369 pixels when the introduction appeared. | Reserve space while Gradio mounts the introduction. Keep the final layout intact. Check the motion label, visible instructions and reachability of the export button in the embedded editor. |

## Checks and measurements

- All 70 existing automated tests passed on the starting revision. The expanded suite passed 88 tests. Local dependency checks passed. Browser checks exercised queued edits, new projects, rejected and accepted suggestions, late responses, download and title contrast in light and dark themes.
- A real local Qwen3 4B and Kokoro run expanded a 61-word, 20.73-second bridge draft to 132 words and 45.81 seconds for a 45-second target. A separate 60-second suggestion measured 58.84 seconds. These are individual examples. Model output can still contain stray text or unsupported claims.
- The local 45-second landscape export used the revised bridge script. The 60-second portrait test repeated the example narration as a timing fixture. Both used four supplied test images. The checks decoded audio, confirmed signal in the last second, compared the archived MP4 and storyboard to the source files, and checked all subtitle text.
- The public photo path used the example and four Commons images. Before deployment, it produced a 721-frame MP4 with credits and timing information.

| Target | Source | Frames at 24 fps | Video length | Decoded audio |
| --- | --- | ---: | ---: | ---: |
| 30 s | Hosted photo baseline | 721 | 30.04 s | — |
| 45 s | Local landscape | 1,082 | 45.08 s | 45.10 s |
| 60 s | Local portrait | 1,442 | 60.08 s | 60.10 s |

On the direct Space, three cold Chromium loads at 390 × 844, 1.6 Mbit/s, 150 ms latency and 4× CPU slowdown gave a median initial layout shift score of 0.349 and a median largest contentful paint of 5.36 seconds. These are lab baselines. They exclude the outer Hugging Face page and generation queues.

## How to verify a release

1. Run the tests and both browser scripts listed in the [README](../README.md). Check the public embed at 1440 × 900, 1280 × 720 and 390 × 844.
2. Run `python scripts/deploy.py --check` and confirm the Space runs the submitted revision on ZeroGPU. Compare each uploaded file with GitHub and check the public API inputs and outputs.
3. Render the example with Commons and with uploaded images. Verify the player, archive, credits, subtitles, duration and reset behavior. Test writing, revision and motion separately within the included GPU allowance.
4. Repeat the cold mobile measurements on the direct Space under the same conditions.

## Remaining limits

- Scene numbers protect the association between records. Review the actual text for meaning, factual accuracy, typos and pronunciation. Check the measured duration before accepting a suggestion.
- Commons search results can be visually unrelated. Inspect the gallery, keep the credits and replace poor matches with your own images. Generated motion can change details.
- A few test runs cannot estimate queue latency, uptime, model quality or throughput under sustained load. Browser coverage was Chromium. Actual Safari and Firefox behavior remains unverified.
