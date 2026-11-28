"""Download the full Tiny Shakespeare corpus (~1.1 MB, public domain) to data/.

Usage: python scripts/download_data.py [--out data/tinyshakespeare.txt]
"""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="data/tinyshakespeare.txt")
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.url} -> {out}")
    with urllib.request.urlopen(args.url, timeout=60) as resp:
        out.write_bytes(resp.read())
    print(f"Saved {out.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
