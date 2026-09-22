#!/usr/bin/env python3
"""Run the real multimodal TT workload against the selected model.

The default remains the original multimodal JSONL workload. An explicit
unique-text mode replaces media with deterministic text cached under
/mnt/tt_data so SiDP capacity tests can exclude multimodal preprocessing.
"""

from __future__ import annotations

import argparse
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
RUNNER = SCRIPT_DIR / "run_jsonl_chat_batch.py"
# All run logs are collected here (./check_logs next to this script),
# regardless of where the results file (--output) is written.
LOG_DIR = SCRIPT_DIR / "check_logs"
INPUT_PATH = SCRIPT_DIR / "tt_full_posts_en_40M_non_overlap_sample_10000_l1.cn.jsonl"
BASE_URL = "http://127.0.0.1:8080"
MODEL = "/data00/models/Qwen2.5-VL-32B-Instruct"
LIMIT = 512
CONCURRENCY = 512
TIMEOUT = 900
CACHE_DIR = "/mnt/tt_data"
PROGRESS_EVERY = 10
HEARTBEAT_INTERVAL_S = 15
DEFAULT_OUTPUT = str(LOG_DIR / "qwen2_5_vl_32b.results.jsonl")
DEFAULT_TEXT_PROMPT_WORDS = 2048
DEFAULT_TEXT_SEED = 20260826


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the original multimodal TT workload with controlled overrides."
    )
    parser.add_argument("--model", default=MODEL, help="Server model name")
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--input", type=Path, default=INPUT_PATH)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--limit", type=int, default=LIMIT)
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY)
    parser.add_argument("--timeout", type=float, default=TIMEOUT)
    parser.add_argument("--cache-dir", default=CACHE_DIR)
    parser.add_argument(
        "--workload-mode",
        choices=("original", "unique-text"),
        default="original",
        help="Keep the original JSONL or replace media with cached unique text.",
    )
    parser.add_argument(
        "--text-prompt-words",
        type=int,
        default=DEFAULT_TEXT_PROMPT_WORDS,
    )
    parser.add_argument("--text-shared-prefix-words", type=int, default=0)
    parser.add_argument("--text-seed", type=int, default=DEFAULT_TEXT_SEED)
    parser.add_argument("--max-completion-tokens", type=int)
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="Keep decode batches populated until max_completion_tokens.",
    )
    parser.add_argument(
        "--discard-response",
        action="store_true",
        help="Do not persist response bodies during performance-only runs.",
    )
    parser.add_argument(
        "--expect-cache-report",
        action="store_true",
        help="Server is known to run with --enable-cache-report.",
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--progress-every", type=int, default=PROGRESS_EVERY)
    args = parser.parse_args(argv)
    if args.offset < 0:
        parser.error("--offset cannot be negative")
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    if args.text_prompt_words < 1:
        parser.error("--text-prompt-words must be at least 1")
    if args.text_shared_prefix_words < 0:
        parser.error("--text-shared-prefix-words cannot be negative")
    if args.max_completion_tokens is not None and args.max_completion_tokens < 1:
        parser.error("--max-completion-tokens must be at least 1")
    if args.progress_every < 1:
        parser.error("--progress-every must be at least 1")
    return args


def build_command(args: argparse.Namespace) -> list[str]:
    """Assemble the batch command without relying on shell environment syntax."""
    output_path = Path(args.output).expanduser().resolve()
    summary_path = output_path.with_suffix(".summary.json")
    command = [
        sys.executable,
        str(RUNNER),
        "--input",
        str(Path(args.input).expanduser().resolve()),
        "--base-url",
        args.base_url,
        "--model",
        args.model,
        "--output",
        str(output_path),
        "--summary",
        str(summary_path),
        "--offset",
        str(args.offset),
        "--limit",
        str(args.limit),
        "--concurrency",
        str(args.concurrency),
        "--timeout",
        str(args.timeout),
        "--cache-dir",
        str(args.cache_dir),
        "--progress-every",
        str(args.progress_every),
    ]
    if args.max_completion_tokens is not None:
        command.extend(["--max-completion-tokens", str(args.max_completion_tokens)])
    if args.workload_mode == "unique-text":
        command.extend(
            [
                "--workload-mode",
                "unique-text",
                "--text-prompt-words",
                str(args.text_prompt_words),
                "--text-shared-prefix-words",
                str(args.text_shared_prefix_words),
                "--text-seed",
                str(args.text_seed),
            ]
        )
    if args.ignore_eos:
        command.append("--ignore-eos")
    if args.discard_response:
        command.append("--discard-response")
    if args.expect_cache_report:
        command.append("--expect-cache-report")
    return command


def _read_output(stream: object, output_queue: queue.Queue[str | None]) -> None:
    try:
        for line in stream:  # type: ignore[union-attr]
            output_queue.put(line)
    finally:
        output_queue.put(None)


def run(args: argparse.Namespace) -> int:
    output_path = Path(args.output).expanduser().resolve()
    # benchmark.jsonl -> check_logs/benchmark.log: keep the artifact naming but
    # always collect logs under ./check_logs regardless of the output location.
    log_path = LOG_DIR / output_path.with_suffix(".log").name
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    command = build_command(args)
    print(f"[run_test] 运行命令: {' '.join(command)}", flush=True)
    print(f"[run_test] 结果写入: {output_path}", flush=True)
    print(f"[run_test] 日志写入: {log_path}", flush=True)

    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"[run_test] command: {' '.join(command)}\n")
        log_file.flush()
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        output_queue: queue.Queue[str | None] = queue.Queue()
        reader = threading.Thread(
            target=_read_output,
            args=(process.stdout, output_queue),
            daemon=True,
        )
        reader.start()
        while True:
            try:
                line = output_queue.get(timeout=HEARTBEAT_INTERVAL_S)
            except queue.Empty:
                elapsed = int(time.monotonic() - started)
                heartbeat = (
                    f"[run_test] workload 仍在运行，已用时 {elapsed}s，"
                    f"PID={process.pid}\n"
                )
                sys.stdout.write(heartbeat)
                sys.stdout.flush()
                log_file.write(heartbeat)
                log_file.flush()
                continue
            if line is None:
                break
            sys.stdout.write(line)
            sys.stdout.flush()
            log_file.write(line)
            log_file.flush()
        return_code = process.wait()

    if return_code == 0:
        print(f"[run_test] 测试完成，退出码 0。日志已保存到 {log_path}。")
    else:
        print(
            f"[run_test] 测试结束，退出码 {return_code}（存在失败请求或错误）。"
            f"日志已保存到 {log_path}。",
            file=sys.stderr,
        )
    return return_code


def main(argv: list[str] | None = None) -> int:
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
