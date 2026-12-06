"""Embed the production single-file Playground build in :mod:`sav.ui`.

Run ``cd web && npm run build`` first, then execute this script from the
repository root. Keeping the generated HTML inside ``sav/ui.py`` makes the
Python package self-contained even though ``web/dist`` is a local build output.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIST_HTML = ROOT / "web" / "dist" / "index.html"
TARGET = ROOT / "sav" / "ui.py"

HEADER = '"""Self-contained Sav System-1 Playground WebUI served at GET /."""\n\nfrom __future__ import annotations\n\n'


def main() -> None:
    html = DIST_HTML.read_text(encoding="utf-8")
    if '"""' in html:
        raise RuntimeError("built HTML contains a Python triple-quote delimiter")
    if html.endswith("\\"):
        raise RuntimeError("built HTML cannot end in a backslash for raw-string embedding")
    TARGET.write_text(f"{HEADER}PLAYGROUND_HTML = r'''\n{html}'''\n", encoding="utf-8")
    print(f"embedded {len(html):,} bytes from {DIST_HTML} into {TARGET}")


if __name__ == "__main__":
    main()
