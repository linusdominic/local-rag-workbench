"""Save docs/screenshot.png: the web page answering a real question in two configurations.

    make serve                                        # in another terminal, with `make up` done
    uv run --with playwright python scripts/screenshot.py
    uv run --with playwright python scripts/screenshot.py light taught
                                                      # docs/screenshot-taught.png: the base pipeline
                                                      # beside the taught playbook

Drives the Google Chrome that is already installed (Playwright channel "chrome").
No browser is downloaded. Playwright is not a dependency of the project.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from urllib.parse import quote

from playwright.sync_api import sync_playwright

QUESTION = "How long does a short-term Amazon Bedrock API key last, and which request deletes a long-term key?"
# A question in a user's own words, with none of the passage's terms: the kind the search steps are for.
TAUGHT_QUESTION = "After switching on billing labels, how long might I wait before they show up in the spend reports?"
ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    port = os.environ.get("RAG_API_PORT", "45714")
    scheme = sys.argv[1] if len(sys.argv) > 1 else "light"
    taught = len(sys.argv) > 2 and sys.argv[2] == "taught"
    name = "screenshot-taught" if taught else "screenshot"
    target = ROOT / "docs" / (f"{name}.png" if scheme == "light" else f"{name}-{scheme}.png")
    if taught:
        url = f"http://127.0.0.1:{port}/?taught=1&run=1&q={quote(TAUGHT_QUESTION)}"
    else:
        url = f"http://127.0.0.1:{port}/?compare=1&run=1&q={quote(QUESTION)}"
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(viewport={"width": 1440, "height": 1200}, color_scheme=scheme, device_scale_factor=1)
        page.goto(url)
        # Both columns have an answer when neither says "Working..." and each shows a timing bar.
        page.wait_for_function("document.querySelectorAll('.col:not(.hidden) .timing').length === 2", timeout=180_000)
        page.screenshot(path=str(target), full_page=False)
        browser.close()
    print(f"wrote {target.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
