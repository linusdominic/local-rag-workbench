"""Start and stop the three llama-server processes (embedding, reranker, answer model).

    python -m ragbench.supervisor up [embed|rerank|chat ...]
    python -m ragbench.supervisor down
    python -m ragbench.supervisor status

The servers are native processes so that llama.cpp can use Metal. Each one binds to
loopback, writes its pid to .run/<name>.pid and its log to .run/<name>.log, and `up`
returns only when GET /health answers 200. The flags below were read from
`llama-server --help` of build 11669 and each endpoint was tried before it was relied on.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import httpx

from ragbench.config import Settings, load_settings

# Chunks are capped at MAX_CHUNK_TOKENS (chunking.py). An encoder has to see a whole input in
# one physical batch, so the batch size is set above that cap with room for a section header.
ENCODER_BATCH = 2048
# The reranker reads the question and one excerpt together.
RERANK_CONTEXT = 4096
# The answer prompt is the instructions, up to FINAL_K excerpts and the question.
CHAT_CONTEXT = 8192


@dataclass(frozen=True)
class Server:
    name: str
    model_file: str
    port: int
    args: tuple[str, ...]


def servers(settings: Settings) -> list[Server]:
    common = ("--host", "127.0.0.1", "--parallel", "1", "-ngl", "all", "--no-webui")
    batch = ("--batch-size", str(ENCODER_BATCH), "--ubatch-size", str(ENCODER_BATCH))
    return [
        Server(
            "embed",
            "bge-m3-Q8_0.gguf",
            settings.embed_port,
            ("--embedding", "--pooling", "cls", "--ctx-size", str(ENCODER_BATCH), *batch, "--alias", "bge-m3", *common),
        ),
        Server(
            "rerank",
            "bge-reranker-v2-m3-Q8_0.gguf",
            settings.rerank_port,
            ("--rerank", "--ctx-size", str(RERANK_CONTEXT), *batch, "--alias", "bge-reranker-v2-m3", *common),
        ),
        Server(
            "chat",
            "qwen2.5-3b-instruct-q4_k_m.gguf",
            settings.chat_port,
            ("--ctx-size", str(CHAT_CONTEXT), "--alias", "qwen2.5-3b-instruct", *common),
        ),
    ]


def _pid_file(settings: Settings, name: str) -> Path:
    return settings.run_dir / f"{name}.pid"


def _read_pid(settings: Settings, name: str) -> int | None:
    path = _pid_file(settings, name)
    if not path.exists():
        return None
    try:
        pid = int(path.read_text().strip())
        os.kill(pid, 0)
    except (ValueError, ProcessLookupError, PermissionError):
        path.unlink(missing_ok=True)
        return None
    return pid


def healthy(port: int) -> bool:
    try:
        return httpx.get(f"http://127.0.0.1:{port}/health", timeout=2.0).status_code == 200
    except httpx.HTTPError:
        return False


def up(settings: Settings, names: list[str], wait_seconds: float = 180.0) -> None:
    binary = shutil.which("llama-server")
    if binary is None:
        raise SystemExit("llama-server is not on PATH. This repository uses an installed llama.cpp; it installs none.")
    settings.run_dir.mkdir(parents=True, exist_ok=True)
    for server in servers(settings):
        if names and server.name not in names:
            continue
        if _read_pid(settings, server.name) is not None and healthy(server.port):
            print(f"{server.name}: already running on 127.0.0.1:{server.port}")
            continue
        model = settings.models_dir / server.model_file
        if not model.exists():
            raise SystemExit(f"{model} is missing. Run `make models` first.")
        if healthy(server.port):
            raise SystemExit(f"port {server.port} is already answering /health and is not ours. Not starting.")
        log = (settings.run_dir / f"{server.name}.log").open("ab")
        command = [binary, "--model", str(model), "--port", str(server.port), *server.args]
        process = subprocess.Popen(  # noqa: S603 - fixed argument list, no shell
            command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True
        )
        _pid_file(settings, server.name).write_text(f"{process.pid}\n")
        deadline = time.monotonic() + wait_seconds
        while not healthy(server.port):
            if process.poll() is not None:
                _pid_file(settings, server.name).unlink(missing_ok=True)
                raise SystemExit(f"{server.name}: llama-server exited with {process.returncode}. See {log.name}.")
            if time.monotonic() > deadline:
                process.terminate()
                _pid_file(settings, server.name).unlink(missing_ok=True)
                raise SystemExit(f"{server.name}: no healthy answer after {wait_seconds:.0f} s. See {log.name}.")
            time.sleep(0.5)
        print(f"{server.name}: healthy on 127.0.0.1:{server.port} (pid {process.pid}, {server.model_file})")


def down(settings: Settings) -> None:
    for server in servers(settings):
        pid = _read_pid(settings, server.name)
        if pid is None:
            print(f"{server.name}: not running")
            continue
        os.kill(pid, signal.SIGTERM)
        deadline = time.monotonic() + 20.0
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
        else:
            os.kill(pid, signal.SIGKILL)
        _pid_file(settings, server.name).unlink(missing_ok=True)
        print(f"{server.name}: stopped (pid {pid})")


def status(settings: Settings) -> None:
    for server in servers(settings):
        pid = _read_pid(settings, server.name)
        state = "healthy" if pid is not None and healthy(server.port) else "stopped" if pid is None else "starting"
        print(f"{server.name}: {state} (127.0.0.1:{server.port}{'' if pid is None else f', pid {pid}'})")


def main() -> None:
    settings = load_settings()
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "up":
        up(settings, sys.argv[2:])
    elif command == "down":
        down(settings)
    elif command == "status":
        status(settings)
    else:
        raise SystemExit("usage: python -m ragbench.supervisor up [embed|rerank|chat ...] | down | status")


if __name__ == "__main__":
    main()
