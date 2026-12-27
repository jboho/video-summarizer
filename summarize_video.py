#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["anthropic>=1.0", "openai>=1.0"]
# ///
"""
Fetch a video's transcript, format it, summarize it with Claude, and save
everything to one folder per video.

Usage:
    ./summarize_video.py <video-url> [--model MODEL] [--out DIR] [--no-summary]

Requires:
    - yt-dlp on PATH (brew install yt-dlp)
    - ANTHROPIC_API_KEY set (unless --no-summary)

Output (one subfolder per video under the output dir):
    <date>_<slug>/
        metadata.json      video details + run info
        transcript.md      formatted transcript with chapters and paragraphs
        transcript.txt     plain transcript, timestamp every 30s (fed to Claude)
        transcript.raw.vtt original subtitle file from yt-dlp
        summary.md         the Claude summary
"""

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

__version__ = "0.3.1"

# Default model. Override per-run with --model or the VIDEO_SUMMARY_MODEL env var.
# Sonnet is the default: cheaper and plenty for summarization. Use
# --model claude-opus-5 when a video needs sharper reasoning.
DEFAULT_MODEL = os.environ.get("VIDEO_SUMMARY_MODEL", "claude-sonnet-5")
DEFAULT_OUT = os.environ.get(
    "VIDEO_SUMMARY_DIR", str(Path.home() / "Documents" / "video-summaries")
)

# YouTube rate-limits (HTTP 429) caption requests that carry no browser cookies,
# so Chrome's cookies go along by default. An empty env value or --no-cookies
# turns this off.
DEFAULT_COOKIES_BROWSER = os.environ.get("VIDEO_SUMMARY_COOKIES_BROWSER", "chrome")

# Emit a timestamp marker in the formatted transcript at least this often.
TIMESTAMP_EVERY_SECONDS = 30


def resolve_provider(model: str, provider_arg: str, base_url: str | None) -> str:
    """Pick the summarizer provider. Explicit flag wins; a base URL forces the
    OpenAI-compatible path; otherwise infer from the model name."""
    if provider_arg and provider_arg != "auto":
        return provider_arg
    if base_url or os.environ.get("OPENAI_BASE_URL"):
        return "openai"
    return "anthropic" if model.startswith("claude") else "openai"


def die(msg: str, code: int = 1) -> None:
    print(f"error: {msg}", file=sys.stderr)
    sys.exit(code)


def check_yt_dlp() -> None:
    from shutil import which

    if which("yt-dlp") is None:
        die("yt-dlp not found on PATH. Install it with: brew install yt-dlp")


def _cookie_args(browser: str | None) -> list[str]:
    """yt-dlp args to send a browser's cookies (helps when YouTube returns 429)."""
    return ["--cookies-from-browser", browser] if browser else []


# yt-dlp's errors for a browser whose cookies it can't read (yt_dlp/cookies.py,
# yt_dlp/__init__.py). A bare "cookie" match would also catch YouTube's "Sign in
# to confirm you're not a bot" message, which suggests --cookies-from-browser.
_COOKIE_READ_RE = re.compile(
    r"could not find \w+ cookies database|failed to load cookies"
    r"|unsupported browser|unknown browser|failed to read from keyring",
    re.IGNORECASE,
)


def _cookie_hint(err: str, browser: str | None) -> str:
    """Point at the opt-outs when yt-dlp fails to read the browser's cookies."""
    if browser and _COOKIE_READ_RE.search(err):
        return (
            f"\nCould not read {browser}'s cookies. Pass --cookies-from-browser "
            "with another browser, or --no-cookies to send none."
        )
    return ""


def fetch_metadata(url: str, cookies_browser: str | None = None) -> dict:
    """Get video metadata as a dict via yt-dlp -J (no download)."""
    try:
        out = subprocess.run(
            [
                "yt-dlp",
                "-J",
                "--skip-download",
                "--no-warnings",
                *_cookie_args(cookies_browser),
                url,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except subprocess.CalledProcessError as e:
        err = e.stderr.strip()
        hint = _cookie_hint(err, cookies_browser)
        die(f"yt-dlp could not read the video:\n{err}{hint}")
    return json.loads(out)


_RATE_LIMIT_RE = re.compile(r"HTTP Error 429|Too Many Requests", re.IGNORECASE)


def _run_yt_dlp_subs(
    url: str, workdir: Path, cookies_browser: str | None, sub_langs: str
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "yt-dlp",
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--sub-langs",
            sub_langs,
            "--sub-format",
            "vtt",
            "--convert-subs",
            "vtt",
            "--no-warnings",
            *_cookie_args(cookies_browser),
            "-o",
            str(workdir / "%(id)s.%(ext)s"),
            url,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def download_subs(
    url: str, workdir: Path, cookies_browser: str | None = None
) -> Path | None:
    """
    Download subtitles as VTT. Prefers manual English subs; falls back to
    auto-generated captions. Returns the path to the .vtt file, or None if the
    video has no captions in any English variant.
    """
    # en.* also matches en-US, en-GB, and YouTube's "en-orig" auto track.
    proc = _run_yt_dlp_subs(url, workdir, cookies_browser, "en.*")
    vtts = sorted(workdir.glob("*.vtt"))
    if not vtts and proc.returncode != 0 and _RATE_LIMIT_RE.search(proc.stderr or ""):
        # yt-dlp stops at the first failed track, and YouTube throttles some
        # tracks (the translated "en", en-de) while serving en-orig. Retry
        # with the original-language track alone.
        retry = _run_yt_dlp_subs(url, workdir, cookies_browser, "en-orig")
        vtts = sorted(workdir.glob("*.vtt"))
        # With no en-orig track yt-dlp exits 0 and saves nothing: keep the 429.
        if vtts or retry.returncode != 0:
            proc = retry
    if not vtts:
        if proc.returncode != 0:
            # A failed download is not the same as a video without captions.
            err = (proc.stderr or "").strip() or f"yt-dlp exited with {proc.returncode}"
            hint = _cookie_hint(err, cookies_browser)
            # Match yt-dlp's wording, not a bare "429": video IDs can contain it.
            if _RATE_LIMIT_RE.search(err) and not cookies_browser:
                hint = (
                    "\nYouTube rate-limited the request (HTTP 429). Retry later or "
                    "pass --cookies-from-browser BROWSER (e.g. chrome)."
                )
            die(f"yt-dlp failed to download subtitles:\n{err}{hint}")
        return None
    # Prefer a plain "en" track over region/auto variants when several exist.
    for v in vtts:
        if re.search(r"\.en\.vtt$", v.name):
            return v
    return vtts[0]


_TAG_RE = re.compile(r"<[^>]+>")
_TS_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2})[.,](\d{3})")


def _ts_to_seconds(ts: str) -> float:
    m = _TS_RE.search(ts)
    if not m:
        return 0.0
    h, mnt, s, ms = m.groups()
    return int(h) * 3600 + int(mnt) * 60 + int(s) + int(ms) / 1000.0


def parse_vtt(path: Path) -> list[tuple[float, str]]:
    """
    Parse a WebVTT file into (start_seconds, line) pairs.

    YouTube auto-captions repeat the previous line in each new cue (a rolling
    window), so consecutive duplicate lines are dropped. This keeps the reading
    order and the start time of the cue where each line first appeared.
    """
    raw = path.read_text(encoding="utf-8", errors="replace")
    # Cues are separated by blank lines.
    blocks = re.split(r"\n\s*\n", raw)
    kept: list[tuple[float, str]] = []
    last_line: str | None = None

    for block in blocks:
        lines = block.strip().splitlines()
        if not lines:
            continue
        # A block without a timing line (the WEBVTT header, NOTE metadata,
        # stray text) holds no cue. A cue may follow the header in the same
        # block, so look for the timing line rather than checking line 0.
        timing_idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if timing_idx is None:
            continue

        start = _ts_to_seconds(lines[timing_idx].split("-->")[0])
        for text_line in lines[timing_idx + 1 :]:
            cleaned = _TAG_RE.sub("", text_line).strip()
            # Collapse repeated inner whitespace.
            cleaned = re.sub(r"\s+", " ", cleaned)
            if not cleaned:
                continue
            if cleaned == last_line:
                continue
            kept.append((start, cleaned))
            last_line = cleaned

    return kept


def _fmt_clock(seconds: float) -> str:
    total = int(seconds)
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def format_transcript(segments: list[tuple[float, str]]) -> str:
    """
    Turn (start, line) pairs into readable text with a [HH:MM:SS] marker at
    least every TIMESTAMP_EVERY_SECONDS, each followed by a paragraph.
    """
    if not segments:
        return "(no transcript text)"
    out: list[str] = []
    para: list[str] = []
    last_marker = -TIMESTAMP_EVERY_SECONDS  # pragma: no mutate

    def flush() -> None:
        if para:
            out.append(" ".join(para))
            para.clear()

    for start, line in segments:
        if start - last_marker >= TIMESTAMP_EVERY_SECONDS:
            flush()
            out.append("")
            out.append(f"[{_fmt_clock(start)}]")
            last_marker = start
        para.append(line)
    flush()
    return "\n".join(out).strip() + "\n"


_SENTENCE_END_RE = re.compile(r"""[.!?]["'”’)\]]?$""")


def group_paragraphs(
    segments: list[tuple[float, str]],
    boundaries: list[float] | None = None,
    soft_words: int = 70,
    hard_words: int = 110,
) -> list[tuple[float, str]]:
    """
    Merge caption lines into readable paragraphs. Once a paragraph passes
    soft_words it ends at the next line that finishes a sentence; hard_words is
    a ceiling for captions with no punctuation (auto-generated ones). A chapter
    boundary always forces a break so no paragraph straddles a chapter.
    Caption start-to-start gaps are not a reliable pause signal, so they are not
    used. Returns (start_seconds, text) pairs.
    """
    bounds = sorted(boundaries or [])
    paras: list[tuple[float, str]] = []
    cur: list[tuple[float, str]] = []
    bi = 0
    prev_text: str | None = None

    def flush() -> None:
        if cur:
            paras.append((cur[0][0], " ".join(t for _, t in cur)))
            cur.clear()

    for start, text in segments:
        forced = False
        while bi < len(bounds) and start >= bounds[bi]:  # pragma: no mutate
            forced = True
            bi += 1
        words = sum(len(t.split()) for _, t in cur)
        sentence_end = prev_text is not None and _SENTENCE_END_RE.search(prev_text)
        if cur and (
            forced or words >= hard_words or (words >= soft_words and sentence_end)
        ):
            flush()
        cur.append((start, text))
        prev_text = text
    flush()
    return paras


def build_transcript_md(meta: dict, segments: list[tuple[float, str]]) -> str:
    """
    Readable Markdown transcript: video header, chapter headings when the video
    has them, and pause/length-based paragraphs. Each paragraph is prefixed with
    its start timestamp so a reader can jump to that spot in the video.
    """
    title = meta.get("title") or meta.get("id") or "Video"
    channel = meta.get("uploader") or meta.get("channel") or ""
    url = meta.get("webpage_url") or ""
    dur = _fmt_clock(meta.get("duration") or 0)

    out = [f"# {title}", "", f"[Watch]({url}) · {channel} · {dur}", ""]

    if not segments:
        out.append("_(no transcript text)_")
        return "\n".join(out) + "\n"

    chapters = [
        c for c in (meta.get("chapters") or []) if c.get("start_time") is not None
    ]

    def emit(paras: list[tuple[float, str]]) -> None:
        for pstart, ptext in paras:
            out.append(f"**[{_fmt_clock(pstart)}]** {ptext}")
            out.append("")

    if chapters:
        paras = group_paragraphs(
            segments, boundaries=[c["start_time"] for c in chapters]
        )
        for c in chapters:
            cs = c["start_time"]
            ce = c.get("end_time")
            out.append(f"## [{_fmt_clock(cs)}] {c.get('title') or 'Chapter'}")
            out.append("")
            emit([p for p in paras if p[0] >= cs and (ce is None or p[0] < ce)])
    else:
        emit(group_paragraphs(segments))

    return "\n".join(out).strip() + "\n"


def slugify(title: str) -> str:
    slug = re.sub(r"[^\w\s-]", "", title.lower())
    slug = re.sub(r"[\s_-]+", "-", slug).strip("-")
    return slug[:60] or "video"


SUMMARY_SYSTEM = (
    "You summarize video transcripts so a reader gets the high points without "
    "watching. The transcript is machine-generated and may have small errors "
    "or missing punctuation; read past those. When a claim maps to a moment in "
    "the video, cite the nearest [HH:MM:SS] marker from the transcript. Be "
    "accurate to what was actually said; do not invent details."
)

# One instruction block per summary section, in output order. --sections picks a
# subset; the order here always wins over the order the user typed.
SECTION_PROMPTS = {
    "tldr": """\
## TL;DR
Two or three sentences capturing the whole video.
""",
    "actionable": """\
## Actionable summary
The part a viewer would act on, in the form that fits the video:
- A list video ("5 supplements you need"): a numbered list of every item, each
  named specifically, with the reason, dose or detail the speaker gave.
- A how-to: any prerequisites or materials first, then numbered steps in
  order. Include the tools, settings, amounts and commands mentioned, so the
  steps could be turned into an implementation plan.
- A ranking or comparison: a list from best to worst, each with a one-line
  reason, and the criteria used if the speaker stated them.
- Anything else (opinion, news, explainer): the specific conclusions or
  recommendations, stated plainly.
Name the actual things. Write "magnesium glycinate, 200-400 mg before bed",
not "the speaker recommends a few supplements". Include only what the video
says. If it has nothing actionable, write one line saying so.
""",
    "key-points": """\
## Key points
The main points as bullets, in the order they come up. Add a [HH:MM:SS]
marker to a bullet when it clearly maps to one spot.
""",
    "walkthrough": """\
## Section walkthrough
The video broken into its natural segments. For each: a [HH:MM:SS] range or
start marker, a short heading, and one or two sentences on what it covers.
""",
    "quotes": """\
## Notable quotes
Up to five short, verbatim quotes worth keeping, each with its [HH:MM:SS]
marker. Skip this section if nothing stands out.
""",
}

DEFAULT_SECTIONS = os.environ.get(
    "VIDEO_SUMMARY_SECTIONS", "tldr,actionable,key-points,walkthrough"
)


def parse_sections(value: str) -> list[str]:
    """Turn a comma-separated list (or 'all') into section names in prompt order."""
    names = [n.strip().lower() for n in value.split(",") if n.strip()]
    if names == ["all"]:
        return list(SECTION_PROMPTS)
    unknown = [n for n in names if n not in SECTION_PROMPTS]
    if unknown or not names:
        die(
            f"invalid --sections value {value!r}"
            + (f" (unknown: {', '.join(unknown)})" if unknown else "")
            + f". Valid names: {', '.join(SECTION_PROMPTS)}, or 'all'."
        )
    return [n for n in SECTION_PROMPTS if n in names]


def build_instructions(sections: list[str] | None = None) -> str:
    chosen = sections or parse_sections(DEFAULT_SECTIONS)
    body = "\n".join(SECTION_PROMPTS[n] for n in chosen)
    return (
        "Write a summary of this video transcript as Markdown with these "
        f"sections:\n\n{body}"
    )


def build_user_content(
    meta: dict, transcript: str, sections: list[str] | None = None
) -> str:
    header = (
        f"Title: {meta.get('title')}\n"
        f"Channel: {meta.get('uploader') or meta.get('channel')}\n"
        f"Duration: {_fmt_clock(meta.get('duration') or 0)}\n"
        f"URL: {meta.get('webpage_url')}\n"
    )
    return (
        f"{build_instructions(sections)}\n"
        f"---\nVideo details:\n{header}\n"
        f"---\nTranscript:\n\n{transcript}"
    )


def summarize_anthropic(
    model: str, meta: dict, transcript: str, sections: list[str] | None = None
) -> tuple[str, object]:
    import anthropic

    client = anthropic.Anthropic()
    user_content = build_user_content(meta, transcript, sections)

    # Stream because a long transcript is a long request; get_final_message()
    # returns the assembled response. Adaptive thinking improves structure.
    with client.messages.stream(
        model=model,
        max_tokens=16000,
        thinking={"type": "adaptive"},
        system=SUMMARY_SYSTEM,
        messages=[{"role": "user", "content": user_content}],
    ) as stream:
        response = stream.get_final_message()

    if response.stop_reason == "refusal":
        detail = getattr(response, "stop_details", None)
        cat = getattr(detail, "category", None) if detail else None
        die(f"Claude declined to summarize this video (category: {cat}).")

    text = "".join(b.text for b in response.content if b.type == "text").strip()
    return text, response.usage


def summarize_openai(
    model: str,
    meta: dict,
    transcript: str,
    base_url: str | None,
    sections: list[str] | None = None,
) -> tuple[str, object]:
    from openai import OpenAI

    resolved_base = base_url or os.environ.get("OPENAI_BASE_URL") or None
    client = OpenAI(base_url=resolved_base)
    user_content = build_user_content(meta, transcript, sections)

    stream = client.chat.completions.create(
        model=model,
        # see plan: newer OpenAI reasoning models want max_completion_tokens
        max_tokens=16000,
        stream=True,
        stream_options={"include_usage": True},
        messages=[
            {"role": "system", "content": SUMMARY_SYSTEM},
            {"role": "user", "content": user_content},
        ],
    )

    parts: list[str] = []
    usage = None
    finish = None
    refused = False
    for event in stream:
        if event.choices:
            choice = event.choices[0]  # pragma: no mutate
            delta = getattr(choice, "delta", None)
            if delta is not None:
                if getattr(delta, "content", None):
                    parts.append(delta.content)
                if getattr(delta, "refusal", None):
                    refused = True
            if choice.finish_reason:
                finish = choice.finish_reason
        if getattr(event, "usage", None):
            usage = event.usage

    if refused or finish == "content_filter":
        die(f"The model declined to summarize this video (finish_reason: {finish}).")

    text = "".join(parts).strip()
    return text, usage


def summarize(
    provider: str,
    model: str,
    meta: dict,
    transcript: str,
    base_url: str | None,
    sections: list[str] | None = None,
) -> tuple[str, object]:
    if provider == "anthropic":
        return summarize_anthropic(model, meta, transcript, sections)
    return summarize_openai(model, meta, transcript, base_url, sections)


def normalize_usage(provider: str, usage) -> tuple[int, int] | None:
    """Collapse the two SDKs' usage objects into one (input, output) tuple."""
    if usage is None:
        return None
    if provider == "anthropic":
        return (usage.input_tokens, usage.output_tokens)
    return (usage.prompt_tokens, usage.completion_tokens)


# input/output $ per 1M tokens for common models. Unknown models -> no estimate.
PRICES = {
    "claude-opus-5": (5.0, 25.0),
    "claude-sonnet-5": (2.0, 10.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "gpt-4o": (2.5, 10.0),
    "gpt-4o-mini": (0.15, 0.6),
    "gpt-4.1-mini": (0.4, 1.6),
}


def estimate_cost(
    model: str,
    usage: tuple[int, int] | None,
    price_override: tuple[float, float] | None,
) -> str | None:
    if usage is None:
        return None
    price = price_override or PRICES.get(model)
    if price is None:
        return None
    tin, tout = usage
    pin, pout = price
    cost = (tin * pin + tout * pout) / 1_000_000
    return f"${cost:.3f} ({tin} in / {tout} out)"


def main() -> None:
    ap = argparse.ArgumentParser(description="Summarize a video transcript.")
    ap.add_argument("url", help="Video URL (YouTube or any yt-dlp-supported site)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"default: {DEFAULT_MODEL}")
    ap.add_argument("--out", default=DEFAULT_OUT, help=f"default: {DEFAULT_OUT}")
    ap.add_argument(
        "--provider",
        choices=["auto", "anthropic", "openai"],
        default="auto",
        help="Model provider. 'auto' infers from --model/--base-url (default: auto).",
    )
    ap.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible endpoint (e.g. http://localhost:11434/v1 for Ollama, "
        "https://openrouter.ai/api/v1 for OpenRouter). Forces the openai provider.",
    )
    ap.add_argument(
        "--price-in",
        type=float,
        default=None,
        help="$ per 1M input tokens (cost override)",
    )
    ap.add_argument(
        "--price-out",
        type=float,
        default=None,
        help="$ per 1M output tokens (cost override)",
    )
    ap.add_argument(
        "--sections",
        default=DEFAULT_SECTIONS,
        metavar="LIST",
        help="Comma-separated summary sections: "
        f"{', '.join(SECTION_PROMPTS)}, or 'all'. default: {DEFAULT_SECTIONS}",
    )
    ap.add_argument(
        "--no-summary",
        action="store_true",
        help="Fetch and format the transcript only; skip the Claude summary.",
    )
    ap.add_argument(
        "--cookies-from-browser",
        metavar="BROWSER",
        default=DEFAULT_COOKIES_BROWSER,
        help="Send this browser's cookies to yt-dlp; YouTube rate-limits "
        f"requests without them. default: {DEFAULT_COOKIES_BROWSER or 'none'}",
    )
    ap.add_argument(
        "--no-cookies",
        dest="cookies_from_browser",
        action="store_const",
        const=None,
        help="Send no browser cookies to yt-dlp.",
    )
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    args = ap.parse_args()

    sections = parse_sections(args.sections)
    provider = resolve_provider(args.model, args.provider, args.base_url)
    price_override = (
        (args.price_in, args.price_out)
        if args.price_in is not None and args.price_out is not None
        else None
    )

    check_yt_dlp()

    print("Fetching video details...")
    meta = fetch_metadata(args.url, args.cookies_from_browser)
    title = meta.get("title") or meta.get("id") or "video"
    print(f"  {title}")

    with tempfile.TemporaryDirectory() as td:
        workdir = Path(td)
        print("Downloading transcript...")
        vtt = download_subs(args.url, workdir, args.cookies_from_browser)
        if vtt is None:
            die(
                "No captions found for this video. This tool reads existing "
                "subtitles; it does not transcribe audio. Try a video that has "
                "captions, or ask to add local Whisper transcription."
            )
        segments = parse_vtt(vtt)
        transcript = format_transcript(segments)
        raw_vtt_text = vtt.read_text(encoding="utf-8", errors="replace")

    # Build the output folder.
    upload = meta.get("upload_date")  # YYYYMMDD
    date_prefix = (
        f"{upload[:4]}-{upload[4:6]}-{upload[6:8]}"
        if upload and len(upload) == 8
        else datetime.now().strftime("%Y-%m-%d")
    )
    folder = Path(args.out) / f"{date_prefix}_{slugify(title)}"
    folder.mkdir(parents=True, exist_ok=True)

    chapters = [
        c for c in (meta.get("chapters") or []) if c.get("start_time") is not None
    ]
    (folder / "transcript.txt").write_text(transcript, encoding="utf-8")
    (folder / "transcript.raw.vtt").write_text(raw_vtt_text, encoding="utf-8")
    (folder / "transcript.md").write_text(
        build_transcript_md(meta, segments), encoding="utf-8"
    )

    run_info = {
        "tool_version": __version__,
        "source_url": args.url,
        "title": title,
        "channel": meta.get("uploader") or meta.get("channel"),
        "duration_seconds": meta.get("duration"),
        "duration": _fmt_clock(meta.get("duration") or 0),
        "video_id": meta.get("id"),
        "upload_date": date_prefix,
        "view_count": meta.get("view_count"),
        "webpage_url": meta.get("webpage_url"),
        "fetched_at": datetime.now(UTC).isoformat(),
        "transcript_segments": len(segments),
        "chapters": len(chapters),
        "summary_model": None if args.no_summary else args.model,
        "summary_provider": None if args.no_summary else provider,
        "summary_sections": None if args.no_summary else sections,
    }
    (folder / "metadata.json").write_text(
        json.dumps(run_info, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(
        f"Transcript saved: {len(segments)} segments"
        + (f", {len(chapters)} chapters" if chapters else ", no chapters")
    )

    if not args.no_summary:
        if provider == "anthropic":
            key_name = "ANTHROPIC_API_KEY"
        else:
            key_name = "OPENAI_API_KEY"
            # Local runtimes (Ollama/LM Studio/vLLM) ignore the key but the SDK
            # still requires one; supply a harmless placeholder when a base URL
            # is set and no key is present.
            base = args.base_url or os.environ.get("OPENAI_BASE_URL")
            if base and not os.environ.get("OPENAI_API_KEY"):
                os.environ["OPENAI_API_KEY"] = "not-needed"

        if not os.environ.get(key_name):
            print(
                f"warning: {key_name} not set; skipping summary. "
                "Transcript files were still saved.",
                file=sys.stderr,
            )
        else:
            print(f"Summarizing with {args.model} ({provider})...")
            summary, usage = summarize(
                provider, args.model, meta, transcript, args.base_url, sections
            )
            (folder / "summary.md").write_text(
                f"# {title}\n\n"
                f"[Watch]({meta.get('webpage_url')}) · "
                f"{run_info['channel']} · {run_info['duration']}\n\n"
                f"{summary}\n",
                encoding="utf-8",
            )
            cost = estimate_cost(
                args.model, normalize_usage(provider, usage), price_override
            )
            print("Summary saved" + (f" (~{cost})" if cost else ""))

    print(f"\nDone: {folder}")


if __name__ == "__main__":
    main()
