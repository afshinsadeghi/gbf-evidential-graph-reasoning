#!/usr/bin/env python3
"""
demo/cli.py — command-line front end for the evidential graph reasoner.

Usage:
    # From the repo root:
    python -m demo.cli --claim "Pluto is a planet." \
                       --evidence "Pluto was reclassified as a dwarf planet in 2006."

    # Or read either input from a file:
    python -m demo.cli --claim-file claim.txt --evidence-file evidence.txt

    # JSON output for scripting:
    python -m demo.cli --claim "..." --evidence "..." --json

The CLI is a pure wrapper: all reasoning is done by demo/pipeline.py, which
in turn calls the project's src/pipeline/ modules unmodified.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from demo.pipeline import check_claim, format_result


def _read_text(inline: str | None, file: str | None, label: str) -> str:
    if inline is not None and file is not None:
        raise SystemExit(f"error: pass only one of --{label} or --{label}-file")
    if file is not None:
        return Path(file).read_text(encoding="utf-8")
    if inline is not None:
        return inline
    raise SystemExit(f"error: --{label} or --{label}-file is required")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.strip().split("\n\n")[0])
    p.add_argument("--claim", type=str, default=None, help="Claim text")
    p.add_argument("--claim-file", type=str, default=None, help="Path to claim text file")
    p.add_argument("--evidence", type=str, default=None, help="Evidence text")
    p.add_argument("--evidence-file", type=str, default=None, help="Path to evidence text file")
    p.add_argument("--tau", type=float, default=0.60,
                   help="Qwen cosine-similarity threshold for entity matching "
                        "(default 0.60, matches the deployed setting)")
    p.add_argument("--no-cache", action="store_true", help="Bypass demo/cache/")
    p.add_argument("--verbose", "-v", action="store_true", help="Log pipeline stages")
    p.add_argument("--json", action="store_true", help="Emit JSON on stdout")
    args = p.parse_args()

    claim    = _read_text(args.claim, args.claim_file, "claim").strip()
    evidence = _read_text(args.evidence, args.evidence_file, "evidence").strip()

    result = check_claim(evidence=evidence, claim=claim, tau=args.tau,
                         use_cache=not args.no_cache, verbose=args.verbose)

    if args.json:
        json.dump(result, sys.stdout, indent=2, default=str)
        sys.stdout.write("\n")
    else:
        print(format_result(result))


if __name__ == "__main__":
    main()
