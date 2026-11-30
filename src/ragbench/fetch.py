"""Download the model weights and the two PDFs named in manifests/, and verify them.

    python -m ragbench.fetch models   # a wrong SHA-256 is an error
    python -m ragbench.fetch corpus   # a different SHA-256 is a warning: AWS rebuilds the PDFs daily

Nothing outside the manifests is ever downloaded.
"""

from __future__ import annotations

import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from ragbench.config import Settings, load_settings


@dataclass(frozen=True)
class ManifestFile:
    name: str
    url: str
    sha256: str
    size: int
    extra: dict[str, Any]


def load_manifest(path: Path) -> list[ManifestFile]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    files = []
    for entry in raw["files"]:
        url = str(entry["url"])
        if not url.startswith("https://"):
            raise ValueError(f"{path.name}: {url} is not an https URL")
        known = {"name", "url", "sha256", "bytes"}
        files.append(
            ManifestFile(
                name=str(entry["name"]),
                url=url,
                sha256=str(entry["sha256"]),
                size=int(entry["bytes"]),
                extra={k: v for k, v in entry.items() if k not in known},
            )
        )
    return files


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(url: str, target: Path) -> None:
    """Stream to `<target>.part`, resuming a partial file, then rename."""
    part = target.with_name(target.name + ".part")
    offset = part.stat().st_size if part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=60.0) as response:
        if response.status_code == 200:
            offset = 0  # the server ignored the range: start again
        elif response.status_code != 206:
            response.raise_for_status()
        mode = "ab" if offset else "wb"
        done = offset
        next_report = done + (256 << 20)
        with part.open(mode) as handle:
            for block in response.iter_bytes(1 << 20):
                handle.write(block)
                done += len(block)
                if done >= next_report:
                    print(f"  {target.name}: {done / 1e9:.2f} GB", flush=True)
                    next_report += 256 << 20
    part.replace(target)


def fetch(kind: str, settings: Settings) -> int:
    """Return a process exit code."""
    strict = kind == "models"
    directory = settings.models_dir if strict else settings.corpus_dir
    directory.mkdir(parents=True, exist_ok=True)
    failures = 0
    for item in load_manifest(settings.manifests_dir / f"{kind}.json"):
        target = directory / item.name
        if not target.exists():
            print(f"{item.name}: downloading {item.url}", flush=True)
            download(item.url, target)
        actual = sha256_of(target)
        if actual == item.sha256:
            print(f"{item.name}: ok, {target.stat().st_size:,} bytes, sha256 {actual[:16]}...")
        elif strict:
            failures += 1
            print(f"{item.name}: SHA-256 MISMATCH, expected {item.sha256}, got {actual}", file=sys.stderr)
        else:
            snapshot = item.extra.get("downloaded", "the recorded date")
            print(
                f"{item.name}: WARNING: this file differs from the measured snapshot of {snapshot} "
                f"(expected sha256 {item.sha256[:16]}..., got {actual[:16]}..., {target.stat().st_size:,} bytes). "
                "AWS rebuilds this PDF daily. Everything still runs; the numbers in results/ and the README "
                "are for the recorded snapshot, and evaluation questions whose evidence quote is no longer "
                "in the text are skipped and counted."
            )
    return 1 if failures else 0


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in {"models", "corpus"}:
        raise SystemExit("usage: python -m ragbench.fetch models|corpus")
    raise SystemExit(fetch(sys.argv[1], load_settings()))


if __name__ == "__main__":
    main()
