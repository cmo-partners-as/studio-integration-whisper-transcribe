# Speech to text with faster-whisper

A Python command line tool that transcribes a video or audio file on your own computer and writes short-line `.srt` subtitles (good for Reels and Shorts) and a plain `.txt`. Nothing is sent to a cloud service.

Part of the CMO Studio integrations catalog. MIT licensed. Python 3.12.

## When to use it

You have speech in a video or audio file and need subtitles, a transcript for a post, or text to edit by hand. It works for many languages; we use it for Ukrainian and Norwegian short videos.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt       # faster-whisper
```

You do not need to install ffmpeg: faster-whisper decodes audio with its own bundled libraries. The first run downloads the model (the `large-v3-turbo` model is a large download, several GB of disk and a few GB of memory on CPU). For a quick draft use `--model small`.

## Run locally

```bash
python transcribe.py interview.mp4                       # language is detected
python transcribe.py clip.mp4 --language uk --max-words 4
python transcribe.py talk.mp3 --prompt "Claude, Anthropic, CMO Studio"
python -m unittest                                       # tests the subtitle formatting, no model needed
```

Output: `interview.srt` and `interview.txt` next to the input. If the `.srt` already exists the tool stops, because you may have fixed words by hand. Pass `--force` to transcribe again.

## What the options do

- `--prompt` gives spelling hints for names and brands. It nudges the model, it does not guarantee the spelling: read the result.
- `--max-words` and `--max-chars` control the line length. The defaults (4 words, 22 characters) fit vertical video, where the subtitle is big and sits in the middle of the frame.
- The code uses `vad_filter` (skips long silence), `word_timestamps` (needed for short lines), `compute_type="int8"` on CPU and `condition_on_previous_text=False` (one wrong sentence does not drag the next ones with it).

## Deploy on CMO Studio

This is a local tool, not a web app, so it has no Deploy button and it is not meant for a small hosted container: the model is heavy and transcribing takes real CPU time. Browse the template gallery at https://studio.cmopartners.co/templates/ . Run it on your own computer or a build machine and upload the `.srt` where you need it.

## For AI agents

- Files to adapt: `transcribe.py`. `chunk_words` (grouping words into lines) and `write_srt` are pure functions you can reuse. To burn subtitles into a video, use ffmpeg's `subtitles` filter on the `.srt`.
- No environment variables are needed, so there is nothing to set with `request_env_values`.
- Pitfalls:
  - `model.transcribe` returns a generator. Nothing happens until you loop over it; do not time or catch errors around the call alone.
  - Always read the text yourself. Names, numbers and mixed-language sentences are where speech models make mistakes.
  - Do not run this on a small web server: use it where CPU time is cheap.
  - Do not transcribe people's voices without a reason and their knowledge; keep files private.
  - If the file has no speech, the `.srt` is empty and the tool says so.

## Docs this example is written from

- faster-whisper (install, `WhisperModel`, `transcribe`, `vad_filter`, `word_timestamps`, `int8`, no ffmpeg needed): https://github.com/SYSTRAN/faster-whisper

## Credit

Simplified from the subtitle script we use for short vertical videos.
