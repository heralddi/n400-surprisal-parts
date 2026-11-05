"""Download the pinned source files into data/raw/ and check their SHA-256.

    python scripts/fetch_data.py              # every source in data/sources.toml
    python scripts/fetch_data.py af2019       # one source
    python scripts/fetch_data.py --verify     # only check what is already there
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from n400parts.fetch import FetchError, fetch_all, load_sources, raw_dir, verify


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("keys", nargs="*", help="source keys to fetch (default: all)")
    parser.add_argument("--raw-dir", type=Path, default=None,
                        help="target folder (default: data/raw, or $N400PARTS_RAW_DIR)")
    parser.add_argument("--sources", type=Path, default=None, help="pin file (default: data/sources.toml)")
    parser.add_argument("--verify", action="store_true", help="check hashes only; never download")
    args = parser.parse_args(argv)

    try:
        raw = args.raw_dir or raw_dir()
        if args.verify:
            sources = load_sources(args.sources)
            for key in args.keys or sources:
                if key not in sources:
                    raise FetchError(f"unknown source key {key!r}; known: {sorted(sources)}")
                verify(sources[key], raw / key)
                print(f"[{key}] {len(sources[key].files)} file(s) verified")
        else:
            fetch_all(args.keys or None, raw=raw, sources_toml=args.sources)
    except FetchError as err:
        print(f"error: {err}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
