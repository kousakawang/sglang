#!/usr/bin/env python3
"""Run OpenAI-compatible chat requests stored in a JSONL batch file.

Each input row must contain:
  {"custom_id": "...", "method": "POST",
   "url": "/v1/chat/completions", "body": {...}}

The runner uses only the Python standard library. Each worker keeps one HTTP
connection alive, so it is suitable for smoke tests and moderate-concurrency
SGLang benchmarks without installing an extra client package.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import http.client
import json
import math
import os
import random
import shutil
import ssl
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit


_THREAD_LOCAL = threading.local()

TEXT_CACHE_VERSION = "v1"
SHARED_PREFIX_CACHE_VERSION = "v1"
DEFAULT_TEXT_PROMPT_WORDS = 2048
DEFAULT_TEXT_SEED = 20260826
# Common English words keep the generated prompt close to one tokenizer token
# per word. The server-reported input_tokens remains the source of truth.
TEXT_WORDS = (
    "time",
    "people",
    "world",
    "work",
    "system",
    "model",
    "data",
    "service",
    "request",
    "process",
    "memory",
    "compute",
    "network",
    "future",
    "change",
    "result",
    "value",
    "state",
    "group",
    "point",
    "number",
    "place",
    "order",
    "level",
    "layer",
    "token",
    "weight",
    "cache",
    "batch",
    "stream",
    "input",
    "output",
    "start",
    "finish",
    "open",
    "close",
    "large",
    "small",
    "local",
    "remote",
    "current",
    "different",
    "possible",
    "simple",
    "random",
    "common",
    "first",
    "last",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        help="Directory to cache media or generated unique-text prompts",
    )
    parser.add_argument(
        "--workload-mode",
        choices=("original", "unique-text"),
        default="original",
        help=(
            "original preserves the input JSONL; unique-text replaces each "
            "request with deterministic cached text and removes media"
        ),
    )
    parser.add_argument(
        "--text-prompt-words",
        type=int,
        default=DEFAULT_TEXT_PROMPT_WORDS,
        help=(
            "Per-request unique suffix length for --workload-mode unique-text"
        ),
    )
    parser.add_argument(
        "--text-shared-prefix-words",
        type=int,
        default=0,
        help=(
            "Shared prefix length prepended to every unique-text request; "
            "the prefix is cached in one reusable text file"
        ),
    )
    parser.add_argument(
        "--text-seed",
        type=int,
        default=DEFAULT_TEXT_SEED,
        help="Global deterministic seed for cached unique-text prompts",
    )
    parser.add_argument("--model", help="Override body.model")
    parser.add_argument(
        "--max-completion-tokens",
        type=int,
        help="Override body.max_completion_tokens; useful for a short smoke test",
    )
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Force every selected request to decode to max_completion_tokens.",
    )
    parser.add_argument(
        "--api-key-env",
        help="Read a Bearer token from this environment variable",
    )
    parser.add_argument("--progress-every", type=int, default=10)
    parser.add_argument(
        "--discard-response",
        action="store_true",
        help="Do not store full response payloads in the result JSONL",
    )
    parser.add_argument(
        "--expect-cache-report",
        action="store_true",
        help=(
            "Assert that the server uses --enable-cache-report. SGLang omits "
            "prompt_tokens_details for zero hits, which is then counted as 0."
        ),
    )
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.offset < 0:
        parser.error("--offset cannot be negative")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.text_prompt_words < 1:
        parser.error("--text-prompt-words must be at least 1")
    if args.text_shared_prefix_words < 0:
        parser.error("--text-shared-prefix-words cannot be negative")
    if args.workload_mode == "unique-text" and args.cache_dir is None:
        parser.error("--workload-mode unique-text requires --cache-dir")
    return args


def read_records(path: Path, offset: int, limit: int | None) -> list[tuple[int, dict]]:
    records: list[tuple[int, dict]] = []
    with path.open("r", encoding="utf-8", newline="") as source:
        for zero_based_index, raw_line in enumerate(source):
            if zero_based_index < offset:
                continue
            if limit is not None and len(records) >= limit:
                break
            if not raw_line.strip():
                continue
            try:
                record = json.loads(raw_line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{zero_based_index + 1}: invalid JSON: {exc}") from exc
            if record.get("method", "POST").upper() != "POST":
                raise SystemExit(
                    f"{path}:{zero_based_index + 1}: only POST requests are supported"
                )
            if not isinstance(record.get("body"), dict):
                raise SystemExit(f"{path}:{zero_based_index + 1}: body must be an object")
            if record["body"].get("stream"):
                raise SystemExit(
                    f"{path}:{zero_based_index + 1}: stream=true is not supported"
                )
            records.append((zero_based_index, record))
    if not records:
        raise SystemExit("No input records selected")
    return records


class Endpoint:
    def __init__(self, base_url: str, timeout: float):
        parsed = urlsplit(base_url.rstrip("/"))
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise SystemExit("--base-url must be an http:// or https:// URL")
        self.scheme = parsed.scheme
        self.host = parsed.hostname
        self.port = parsed.port or (443 if parsed.scheme == "https" else 80)
        self.base_path = parsed.path.rstrip("/")
        self.timeout = timeout

    def path(self, request_path: str) -> str:
        return f"{self.base_path}/{request_path.lstrip('/')}"

    def connection(self) -> http.client.HTTPConnection:
        connection = getattr(_THREAD_LOCAL, "connection", None)
        if connection is None:
            if self.scheme == "https":
                connection = http.client.HTTPSConnection(
                    self.host,
                    self.port,
                    timeout=self.timeout,
                    context=ssl.create_default_context(),
                )
            else:
                connection = http.client.HTTPConnection(
                    self.host,
                    self.port,
                    timeout=self.timeout,
                )
            _THREAD_LOCAL.connection = connection
        return connection

    @staticmethod
    def reset_connection() -> None:
        connection = getattr(_THREAD_LOCAL, "connection", None)
        if connection is not None:
            try:
                connection.close()
            except Exception:
                pass
            _THREAD_LOCAL.connection = None


def request_one(
    endpoint: Endpoint,
    index: int,
    record: dict,
    token: str | None,
    model_override: str | None,
    max_tokens_override: int | None,
    ignore_eos: bool,
    discard_response: bool,
    expect_cache_report: bool,
) -> dict:
    body = dict(record["body"])
    if model_override:
        body["model"] = model_override
    if max_tokens_override is not None:
        body["max_completion_tokens"] = max_tokens_override
    if ignore_eos:
        body["ignore_eos"] = True
    encoded_body = json.dumps(
        body, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Content-Length": str(len(encoded_body)),
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    started = time.perf_counter()
    status_code = None
    response_bytes = b""
    try:
        connection = endpoint.connection()
        connection.request(
            "POST",
            endpoint.path(record.get("url", "/v1/chat/completions")),
            body=encoded_body,
            headers=headers,
        )
        response = connection.getresponse()
        status_code = response.status
        response_bytes = response.read()
        if response.getheader("Connection", "").lower() == "close":
            endpoint.reset_connection()
        text = response_bytes.decode("utf-8", errors="replace")
        try:
            response_payload: object = json.loads(text)
        except json.JSONDecodeError:
            response_payload = text
        ok = 200 <= status_code < 300
        error = None if ok else response_payload
    except Exception as exc:
        endpoint.reset_connection()
        ok = False
        response_payload = None
        error = f"{type(exc).__name__}: {exc}"

    latency_ms = (time.perf_counter() - started) * 1000
    result = {
        "index": index,
        "custom_id": record.get("custom_id"),
        "ok": ok,
        "status_code": status_code,
        "latency_ms": round(latency_ms, 3),
        "error": error,
        "usage": normalize_usage(response_payload, expect_cache_report),
    }
    if not discard_response:
        result["response"] = response_payload
    return result


def percentile(values: list[float], percent: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(percent / 100 * len(ordered)))
    return round(ordered[rank - 1], 3)


def first_int(mapping: dict, *keys: str) -> int | None:
    for key in keys:
        value = mapping.get(key)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return int(value)
    return None


def cached_tokens_from_usage(usage: dict) -> tuple[int | None, dict | None]:
    """Read cache usage from OpenAI and SGLang response variants.

    Missing cache reporting is represented by None, not zero. This distinction
    matters because SGLang only emits the OpenAI cache detail when the server is
    started with --enable-cache-report.
    """
    for key in (
        "prompt_tokens_details",
        "input_tokens_details",
        "input_token_details",
    ):
        details = usage.get(key)
        if not isinstance(details, dict):
            continue
        cached = first_int(details, "cached_tokens", "cache_read")
        if cached is not None:
            return cached, details
    cached = first_int(usage, "cached_tokens")
    return cached, None


def prompt_token_details(usage: dict) -> dict | None:
    """Return the OpenAI-compatible prompt token detail object, if present."""
    for key in (
        "prompt_tokens_details",
        "input_tokens_details",
        "input_token_details",
    ):
        details = usage.get(key)
        if isinstance(details, dict):
            return details
    return None


def normalize_usage(
    response: object, expect_cache_report: bool = False
) -> dict | None:
    if not isinstance(response, dict):
        return None

    usage = response.get("usage")
    if not isinstance(usage, dict):
        usage = {}

    input_tokens = first_int(usage, "prompt_tokens", "input_tokens")
    output_tokens = first_int(usage, "completion_tokens", "output_tokens")
    total_tokens = first_int(usage, "total_tokens")

    meta_info = response.get("meta_info")
    if not isinstance(meta_info, dict):
        meta_info = {}
    if input_tokens is None:
        input_tokens = first_int(meta_info, "prompt_tokens", "input_tokens")
    if output_tokens is None:
        output_tokens = first_int(
            meta_info, "completion_tokens", "output_tokens"
        )
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    token_details = prompt_token_details(usage)
    image_tokens = None
    audio_tokens = None
    video_tokens = None
    if token_details is not None:
        image_tokens = first_int(token_details, "image_tokens")
        audio_tokens = first_int(token_details, "audio_tokens")
        video_tokens = first_int(token_details, "video_tokens")
    if image_tokens is None:
        image_tokens = first_int(meta_info, "image_tokens")
    if audio_tokens is None:
        audio_tokens = first_int(meta_info, "audio_tokens")
    if video_tokens is None:
        video_tokens = first_int(meta_info, "video_tokens")

    multimodal_breakdown_available = any(
        value is not None for value in (image_tokens, audio_tokens, video_tokens)
    )
    text_and_control_tokens = None
    if input_tokens is not None and multimodal_breakdown_available:
        media_tokens = sum(
            max(0, value or 0)
            for value in (image_tokens, audio_tokens, video_tokens)
        )
        text_and_control_tokens = max(0, input_tokens - media_tokens)

    cached_input_tokens, token_details = cached_tokens_from_usage(usage)
    cached_token_details = None
    if cached_input_tokens is None:
        cached_input_tokens = first_int(meta_info, "cached_tokens")
        native_details = meta_info.get("cached_tokens_details")
        if isinstance(native_details, dict):
            cached_token_details = native_details
    elif token_details is not None:
        native_details = token_details.get("cached_tokens_details")
        if isinstance(native_details, dict):
            cached_token_details = native_details

    # With --enable-cache-report, SGLang emits prompt_tokens_details only when
    # cached_tokens > 0. The caller must opt into that server-side contract so
    # genuinely unavailable reporting is not silently converted to zero.
    if cached_input_tokens is None and expect_cache_report:
        cached_input_tokens = 0

    uncached_input_tokens = None
    cache_hit_rate = None
    if input_tokens is not None and cached_input_tokens is not None:
        cached_input_tokens = max(0, min(cached_input_tokens, input_tokens))
        uncached_input_tokens = input_tokens - cached_input_tokens
        cache_hit_rate = (
            cached_input_tokens / input_tokens if input_tokens else 0.0
        )

    normalized = {
        "input_tokens": input_tokens,
        "text_and_control_tokens": text_and_control_tokens,
        "video_tokens": video_tokens,
        "image_tokens": image_tokens,
        "audio_tokens": audio_tokens,
        "multimodal_breakdown_available": multimodal_breakdown_available,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "cached_input_tokens": cached_input_tokens,
        "uncached_input_tokens": uncached_input_tokens,
        "cache_hit_rate": (
            round(cache_hit_rate, 6) if cache_hit_rate is not None else None
        ),
    }
    if cached_token_details is not None:
        normalized["cached_token_details"] = cached_token_details
    return normalized


def usage_from_result(result: dict) -> dict | None:
    usage = result.get("usage")
    return usage if isinstance(usage, dict) else None # ignore_security_alert


def cache_urls_in_body(obj: object, cache_dir: Path) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(v, str) and (v.startswith("http://") or v.startswith("https://")):
                if k in {"url", "video_url", "image_url", "video", "image"}:
                    parsed = urlsplit(v)
                    filename = os.path.basename(parsed.path)
                    if not filename:
                        filename = "cached_media"
                    local_path = cache_dir / filename
                    if not local_path.exists():
                        print(f"Downloading {v} to {local_path}...", file=sys.stderr)
                        req = urllib.request.Request(v, headers={'User-Agent': 'Mozilla/5.0'})
                        try:
                            with urllib.request.urlopen(req) as response, open(local_path, 'wb') as out_file:
                                shutil.copyfileobj(response, out_file)
                        except urllib.error.URLError as e:
                            print(f"Failed to download {v}: {e}", file=sys.stderr)
                    obj[k] = str(local_path.resolve())
            else:
                cache_urls_in_body(v, cache_dir)
    elif isinstance(obj, list):
        for item in obj:
            cache_urls_in_body(item, cache_dir)


def text_cache_path(
    cache_dir: Path,
    record_index: int,
    prompt_words: int,
    seed: int,
) -> Path:
    cache_name = (
        f"sidp_unique_text_{TEXT_CACHE_VERSION}_"
        f"words{prompt_words}_seed{seed}"
    )
    return cache_dir / cache_name / f"request_{record_index:08d}.txt"


def shared_prefix_cache_path(
    cache_dir: Path,
    prefix_words: int,
    seed: int,
) -> Path:
    cache_name = (
        f"sidp_shared_prefix_{SHARED_PREFIX_CACHE_VERSION}_"
        f"words{prefix_words}_seed{seed}"
    )
    return cache_dir / cache_name / "shared_prefix.txt"


def generate_unique_text(record_index: int, prompt_words: int, seed: int) -> str:
    """Generate stable request-specific text with no long common prefix."""
    identity = f"{TEXT_CACHE_VERSION}:{seed}:{record_index}".encode("utf-8")
    digest = hashlib.sha256(identity).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    words = [rng.choice(TEXT_WORDS) for _ in range(prompt_words)]
    # Put a stable per-request nonce in the first cache block. It intentionally
    # replaces, rather than follows, a common instruction prefix.
    words[0] = f"request-{digest.hex()[:16]}"
    return " ".join(words) + "\n"


def generate_shared_prefix(prefix_words: int, seed: int) -> str:
    """Generate one stable prefix shared verbatim by every request."""
    identity = (
        f"shared:{SHARED_PREFIX_CACHE_VERSION}:{seed}:{prefix_words}"
    ).encode("utf-8")
    digest = hashlib.sha256(identity).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    words = [rng.choice(TEXT_WORDS) for _ in range(prefix_words)]
    words[0] = f"shared-{digest.hex()[:16]}"
    return " ".join(words) + "\n"


def load_or_create_unique_text(
    cache_path: Path,
    record_index: int,
    prompt_words: int,
    seed: int,
) -> tuple[str, bool]:
    """Return cached text and whether this invocation generated the file."""
    try:
        return cache_path.read_text(encoding="utf-8"), False
    except FileNotFoundError:
        pass

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    text = generate_unique_text(record_index, prompt_words, seed)
    temporary_path = cache_path.with_name(
        f".{cache_path.name}.{os.getpid()}.tmp"
    )
    try:
        temporary_path.write_text(text, encoding="utf-8")
        os.replace(temporary_path, cache_path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
    return text, True


def load_or_create_shared_prefix(
    cache_path: Path,
    prefix_words: int,
    seed: int,
) -> tuple[str, bool]:
    try:
        return cache_path.read_text(encoding="utf-8"), False
    except FileNotFoundError:
        pass

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    text = generate_shared_prefix(prefix_words, seed)
    temporary_path = cache_path.with_name(
        f".{cache_path.name}.{os.getpid()}.tmp"
    )
    try:
        temporary_path.write_text(text, encoding="utf-8")
        os.replace(temporary_path, cache_path)
    finally:
        try:
            temporary_path.unlink()
        except FileNotFoundError:
            pass
    return text, True


def prepare_unique_text_records(
    records: list[tuple[int, dict]],
    cache_dir: Path,
    prompt_words: int,
    seed: int,
    shared_prefix_words: int = 0,
) -> dict:
    """Replace messages with one cached prefix plus cached unique suffixes."""
    generated = 0
    cache_hits = 0
    resolved_cache_dir: Path | None = None
    shared_prefix = ""
    prefix_cache_file: Path | None = None
    prefix_was_generated = False

    if shared_prefix_words:
        prefix_cache_file = shared_prefix_cache_path(
            cache_dir, shared_prefix_words, seed
        )
        shared_prefix, prefix_was_generated = load_or_create_shared_prefix(
            prefix_cache_file, shared_prefix_words, seed
        )

    for record_index, record in records:
        cache_path = text_cache_path(
            cache_dir, record_index, prompt_words, seed
        )
        unique_suffix, was_generated = load_or_create_unique_text(
            cache_path, record_index, prompt_words, seed
        )
        text = shared_prefix + unique_suffix
        resolved_cache_dir = cache_path.parent
        generated += int(was_generated)
        cache_hits += int(not was_generated)

        # Preserve model/sampling fields while removing all media-bearing
        # message content from the original multimodal request.
        body = dict(record["body"])
        body["messages"] = [{"role": "user", "content": text}]
        record["body"] = body

    print(
        "unique-text cache: "
        f"prefix_words={shared_prefix_words} "
        f"prefix_hit={int(bool(shared_prefix_words) and not prefix_was_generated)} "
        f"prefix_generated={int(prefix_was_generated)} "
        f"suffix_hit={cache_hits} suffix_generated={generated} "
        f"total={len(records)} suffix_dir={resolved_cache_dir}",
        file=sys.stderr,
        flush=True,
    )
    return {
        "mode": "unique-text",
        "text_cache_version": TEXT_CACHE_VERSION,
        "text_prompt_words": prompt_words,
        "text_suffix_words": prompt_words,
        "text_shared_prefix_words": shared_prefix_words,
        "text_total_words": shared_prefix_words + prompt_words,
        "text_seed": seed,
        "text_cache_dir": str(resolved_cache_dir),
        "text_cache_hits": cache_hits,
        "text_cache_generated": generated,
        "shared_prefix_cache_version": SHARED_PREFIX_CACHE_VERSION,
        "shared_prefix_cache_file": (
            str(prefix_cache_file) if prefix_cache_file is not None else None
        ),
        "shared_prefix_cache_hit": (
            int(not prefix_was_generated) if shared_prefix_words else 0
        ),
        "shared_prefix_cache_generated": int(prefix_was_generated),
    }


def main() -> None:
    args = parse_args()
    records = read_records(args.input, args.offset, args.limit)

    workload = {"mode": "original"}
    if args.workload_mode == "unique-text":
        assert args.cache_dir is not None
        workload = prepare_unique_text_records(
            records,
            args.cache_dir,
            args.text_prompt_words,
            args.text_seed,
            args.text_shared_prefix_words,
        )
    elif args.cache_dir:
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        print(f"Checking and caching media URLs to {args.cache_dir}...", file=sys.stderr)
        for index, record in records:
            cache_urls_in_body(record["body"], args.cache_dir)

    endpoint = Endpoint(args.base_url, args.timeout)
    token = None
    if args.api_key_env:
        token = os.environ.get(args.api_key_env)
        if not token:
            raise SystemExit(
                f"Environment variable {args.api_key_env!r} is empty or missing"
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path = args.summary or args.output.with_suffix(".summary.json")
    failures = 0
    successes = 0
    latencies: list[float] = []
    input_tokens = 0
    output_tokens = 0
    total_tokens = 0
    text_and_control_tokens = 0
    video_tokens = 0
    image_tokens = 0
    audio_tokens = 0
    cached_input_tokens = 0
    uncached_input_tokens = 0
    usage_reported_requests = 0
    multimodal_reported_requests = 0
    cache_reported_requests = 0
    cache_reported_input_tokens = 0
    wall_started = time.perf_counter()

    with args.output.open("w", encoding="utf-8") as output:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.concurrency
        ) as executor:
            futures = [
                executor.submit(
                    request_one,
                    endpoint,
                    index,
                    record,
                    token,
                    args.model,
                    args.max_completion_tokens,
                    args.ignore_eos,
                    args.discard_response,
                    args.expect_cache_report,
                )
                for index, record in records
            ]
            for completed, future in enumerate(
                concurrent.futures.as_completed(futures), start=1
            ):
                result = future.result()
                output.write(
                    json.dumps(result, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
                output.flush()
                latencies.append(result["latency_ms"])
                if result["ok"]:
                    successes += 1
                else:
                    failures += 1
                usage = usage_from_result(result)
                usage_complete_for_request = (
                    result["ok"]
                    and usage is not None
                    and usage.get("input_tokens") is not None
                    and usage.get("output_tokens") is not None
                    and usage.get("total_tokens") is not None
                )
                if usage_complete_for_request:
                    usage_reported_requests += 1
                    request_input_tokens = int(usage["input_tokens"])
                    request_output_tokens = int(usage["output_tokens"])
                    request_total_tokens = int(usage["total_tokens"])
                    input_tokens += request_input_tokens
                    output_tokens += request_output_tokens
                    total_tokens += request_total_tokens
                    if args.workload_mode == "unique-text":
                        # There is deliberately no media in this workload, so
                        # the complete breakdown is text=input and media=0 even
                        # when the API omits multimodal detail fields.
                        multimodal_reported_requests += 1
                        text_and_control_tokens += request_input_tokens
                    elif (
                        usage.get("multimodal_breakdown_available")
                        and usage.get("text_and_control_tokens") is not None
                    ):
                        multimodal_reported_requests += 1
                        text_and_control_tokens += int(
                            usage["text_and_control_tokens"]
                        )
                        video_tokens += int(usage.get("video_tokens") or 0)
                        image_tokens += int(usage.get("image_tokens") or 0)
                        audio_tokens += int(usage.get("audio_tokens") or 0)
                    if usage.get("cached_input_tokens") is not None:
                        cache_reported_requests += 1
                        request_cached_tokens = int(usage["cached_input_tokens"])
                        cached_input_tokens += request_cached_tokens
                        uncached_input_tokens += int(
                            usage.get("uncached_input_tokens")
                            if usage.get("uncached_input_tokens") is not None
                            else request_input_tokens - request_cached_tokens
                        )
                        cache_reported_input_tokens += request_input_tokens
                if args.progress_every and (
                    completed % args.progress_every == 0
                    or completed == len(records)
                ):
                    elapsed = time.perf_counter() - wall_started
                    print(
                        f"completed={completed}/{len(records)} "
                        f"ok={successes} failed={failures} "
                        f"throughput={completed / elapsed:.3f} req/s",
                        file=sys.stderr,
                        flush=True,
                    )

    elapsed = time.perf_counter() - wall_started
    usage_complete = successes > 0 and usage_reported_requests == successes
    multimodal_breakdown_complete = (
        successes > 0 and multimodal_reported_requests == successes
    )
    cache_details_complete = (
        successes > 0 and cache_reported_requests == successes
    )
    warnings: list[str] = []
    if usage_reported_requests < successes:
        warnings.append(
            "Some successful responses did not include complete usage totals; "
            "top-level token totals are unavailable."
        )
    if multimodal_reported_requests < successes:
        warnings.append(
            "Multimodal token details are missing from some successful responses; "
            "video and text/control token totals are unavailable. This SGLang "
            "build may not expose prompt_tokens_details.video_tokens."
        )
    if cache_reported_requests < successes:
        warnings.append(
            "Cached-token details are missing from some successful responses; "
            "cached-input totals are unavailable. Start SGLang with "
            "--enable-cache-report."
        )

    summary = {
        "input": str(args.input),
        "workload": workload,
        "cache_report_expected": args.expect_cache_report,
        "base_url": args.base_url,
        "offset": args.offset,
        "selected_requests": len(records),
        "concurrency": args.concurrency,
        "elapsed_s": round(elapsed, 3),
        "requests_per_second": round(len(records) / elapsed, 6),
        "successful_requests_per_second": round(successes / elapsed, 6),
        "successes": successes,
        "failures": failures,
        "success_rate": round(successes / len(records), 6),
        "latency_ms": {
            "mean": round(sum(latencies) / len(latencies), 3),
            "p50": percentile(latencies, 50),
            "p90": percentile(latencies, 90),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": round(max(latencies), 3),
        },
        "usage": {
            "input_tokens": input_tokens if usage_complete else None,
            "text_and_control_tokens": (
                text_and_control_tokens
                if multimodal_breakdown_complete
                else None
            ),
            "video_tokens": (
                video_tokens if multimodal_breakdown_complete else None
            ),
            "image_tokens": (
                image_tokens if multimodal_breakdown_complete else None
            ),
            "audio_tokens": (
                audio_tokens if multimodal_breakdown_complete else None
            ),
            "output_tokens": output_tokens if usage_complete else None,
            "total_tokens": total_tokens if usage_complete else None,
            "cached_input_tokens": (
                cached_input_tokens if cache_details_complete else None
            ),
            "uncached_input_tokens": (
                uncached_input_tokens if cache_details_complete else None
            ),
            "cache_hit_rate": (
                round(cached_input_tokens / cache_reported_input_tokens, 6)
                if cache_details_complete and cache_reported_input_tokens
                else None
            ),
            "usage_reported_requests": usage_reported_requests,
            "usage_complete": usage_complete,
            "multimodal_reported_requests": multimodal_reported_requests,
            "multimodal_breakdown_complete": multimodal_breakdown_complete,
            "cache_reported_requests": cache_reported_requests,
            "cache_details_complete": cache_details_complete,
            "cache_report_coverage": round(
                cache_reported_requests / successes, 6
            )
            if successes
            else 0.0,
            "multimodal_report_coverage": round(
                multimodal_reported_requests / successes, 6
            )
            if successes
            else 0.0,
            "reported_input_tokens": input_tokens,
            "reported_output_tokens": output_tokens,
            "reported_total_tokens": total_tokens,
            "input_tokens_per_second": (
                round(input_tokens / elapsed, 6) if usage_complete else None
            ),
            "output_tokens_per_second": (
                round(output_tokens / elapsed, 6) if usage_complete else None
            ),
            "total_tokens_per_second": (
                round(total_tokens / elapsed, 6) if usage_complete else None
            ),
            # Backward-compatible aliases used by the previous script version.
            "prompt_tokens": input_tokens if usage_complete else None,
            "completion_tokens": output_tokens if usage_complete else None,
        },
        "warnings": warnings,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    if failures:
        raise SystemExit(2)


if __name__ == "__main__":
    main()