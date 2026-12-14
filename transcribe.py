#!/usr/bin/env python3
"""Speech to text on your own computer with faster-whisper. Writes an .srt subtitle file and a plain .txt.

  python transcribe.py interview.mp4
  python transcribe.py clip.mp4 --language uk --model large-v3-turbo --max-words 4
  python transcribe.py talk.mp3 --out talk.srt --prompt "Claude, Anthropic, CMO Studio"

Without --language the language is detected. The first run downloads the model.
Docs: https://github.com/SYSTRAN/faster-whisper
"""
import argparse
import re
import sys
from pathlib import Path

DEFAULT_MODEL = "large-v3-turbo"  # good for many languages; use "small" for a fast draft
GAP_BREAK = 0.7  # seconds of silence that start a new subtitle line


# ---------- SRT ----------
def fmt_ts(t: float) -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(path: Path, cues: list[tuple[float, float, str]]) -> None:
    blocks = [f"{i}\n{fmt_ts(a)} --> {fmt_ts(b)}\n{text}\n" for i, (a, b, text) in enumerate(cues, 1)]
    path.write_text("\n".join(blocks), encoding="utf-8")


# ---------- grouping words into short lines ----------
def chunk_words(words: list[tuple[float, float, str]], max_words: int = 4, max_chars: int = 22) -> list[tuple[float, float, str]]:
    """Group (start, end, word) into short subtitle lines.

    A line ends at a sentence end, at a comma once it has 2 words, at a pause longer than GAP_BREAK,
    at max_words, or when the next word would pass max_chars. Short gaps between lines are closed so
    the text does not flicker, and every line stays on screen at least 0.3 seconds.
    """
    chunks: list[list[tuple[float, float, str]]] = []
    cur: list[tuple[float, float, str]] = []
    for i, w in enumerate(words):
        cur.append(w)
        text = " ".join(x[2] for x in cur)
        nxt = words[i + 1] if i + 1 < len(words) else None
        end_sentence = w[2][-1] in ".!?\u2026"
        end_clause = w[2][-1] in ",;:" and len(cur) >= 2
        big_gap = nxt is not None and nxt[0] - w[1] > GAP_BREAK
        too_long = nxt is not None and len(text) + 1 + len(nxt[2]) > max_chars
        if len(cur) >= max_words or end_sentence or end_clause or big_gap or too_long:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)

    cues = [[c[0][0], c[-1][1], " ".join(x[2] for x in c).rstrip(",;:.")] for c in chunks]
    for i, cue in enumerate(cues):
        nxt_start = cues[i + 1][0] if i + 1 < len(cues) else None
        if nxt_start is not None and 0 < nxt_start - cue[1] < 0.3:
            cue[1] = nxt_start
        if cue[1] - cue[0] < 0.3:
            cue[1] = cue[0] + 0.3 if nxt_start is None else min(cue[0] + 0.3, nxt_start)
    return [(a, b, t) for a, b, t in cues]


# ---------- transcription ----------
def transcribe(path: Path, model_name: str, language: str | None, prompt: str | None):
    from faster_whisper import WhisperModel  # imported here so the rest works without the package

    model = WhisperModel(model_name, device="cpu", compute_type="int8")  # int8 on CPU: fast, little memory
    # transcribe() returns a generator: the work happens while we loop over it.
    segments, info = model.transcribe(
        str(path), language=language, word_timestamps=True, beam_size=5,
        vad_filter=True,                      # skip long silences, fewer invented words
        condition_on_previous_text=False,     # stops one bad guess from spreading to the next sentences
        initial_prompt=prompt,                # spelling hints for names and terms
    )
    words, texts = [], []
    for seg in segments:
        texts.append(seg.text.strip())
        for w in seg.words or []:
            t = w.word.strip()
            if t:
                words.append((w.start, w.end, t))
    return words, texts, info


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="video or audio file (anything ffmpeg-style decoders read: mp4, mov, mp3, wav, m4a)")
    ap.add_argument("--out", help="subtitle file (default: next to the input, .srt)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"model size or name (default {DEFAULT_MODEL})")
    ap.add_argument("--language", help="language code such as uk, no, en (default: detect)")
    ap.add_argument("--prompt", help="words to spell right: names, brands, terms")
    ap.add_argument("--max-words", type=int, default=4, help="most words per subtitle line (default 4)")
    ap.add_argument("--max-chars", type=int, default=22, help="soft limit of characters per line (default 22)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing .srt (you may have edited it by hand)")
    a = ap.parse_args()

    src = Path(a.input).expanduser()
    if not src.exists():
        sys.exit(f"File not found: {src}")
    srt = Path(a.out).expanduser() if a.out else src.with_suffix(".srt")
    if srt.exists() and not a.force:
        sys.exit(f"{srt} already exists. Edit it by hand, or pass --force to transcribe again.")

    words, texts, info = transcribe(src, a.model, a.language, a.prompt)
    if not words:
        print("No speech found; the subtitle file is empty.", file=sys.stderr)
    cues = chunk_words(words, a.max_words, a.max_chars)
    write_srt(srt, cues)
    srt.with_suffix(".txt").write_text(" ".join(texts).strip() + "\n", encoding="utf-8")
    print(f"language={info.language} ({info.language_probability:.0%}), {len(words)} words, {len(cues)} lines -> {srt}, {srt.with_suffix('.txt')}")


if __name__ == "__main__":
    main()
