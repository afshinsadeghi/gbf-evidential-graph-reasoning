"""
merge_topic_folders_to_flat.py
================================
Merges per-topic subfolder outputs (produced with --per_topic_folders) into a
single flat directory, renaming files so the topic number is embedded in the
filename (matching the original flat naming convention).

Input structure (--per_topic_folders output):
    kg_extraction_all/
        topic_501/
            claim_prompt_kg_501.nt
            evidence_kg_501.nt
            label_501.txt
            ...
        topic_502/
            claim_prompt_kg_502.nt
            ...

Output structure (flat, same as old single-folder runs):
    merged_kg_extraction/
        claim_prompt_kg_501.nt
        evidence_kg_501.nt
        label_501.txt
        claim_prompt_kg_502.nt
        ...

Usage
-----
    python llm_validator/scripts/merge_topic_folders_to_flat.py \\
        --input_dir  llm_validator/data/kg_extraction_all \\
        --output_dir llm_validator/data/merged_kg_extraction

Optional flags:
    --dry_run       Print what would be copied without actually copying.
    --overwrite     Overwrite files in the output dir if they already exist.
                    Default: skip (do not overwrite).
    --topic_range   Only merge topics in this range, e.g. --topic_range 501 800
"""

import argparse
import os
import shutil
import sys


def discover_topic_folders(input_dir: str) -> list[tuple[int, str]]:
    """Return sorted list of (topic_id, folder_path) for all topic_NNN subfolders."""
    topics = []
    try:
        entries = os.listdir(input_dir)
    except FileNotFoundError:
        print(f"ERROR: input_dir does not exist: {input_dir}", file=sys.stderr)
        sys.exit(1)

    for entry in entries:
        if entry.startswith("topic_"):
            suffix = entry[len("topic_"):]
            if suffix.isdigit():
                topic_id = int(suffix)
                full_path = os.path.join(input_dir, entry)
                if os.path.isdir(full_path):
                    topics.append((topic_id, full_path))

    topics.sort(key=lambda x: x[0])
    return topics


def merge(input_dir: str, output_dir: str, dry_run: bool, overwrite: bool,
          topic_range: tuple[int, int] | None) -> None:

    topics = discover_topic_folders(input_dir)

    if not topics:
        print(f"No topic_NNN subfolders found in: {input_dir}")
        return

    if topic_range is not None:
        lo, hi = topic_range
        topics = [(tid, fp) for tid, fp in topics if lo <= tid <= hi]
        print(f"Filtered to topic range {lo}–{hi}: {len(topics)} topics found.")

    if not dry_run:
        os.makedirs(output_dir, exist_ok=True)

    total_topics = 0
    total_files_copied = 0
    total_files_skipped = 0
    total_files_missing = 0

    for topic_id, topic_folder in topics:
        try:
            files = os.listdir(topic_folder)
        except PermissionError as e:
            print(f"  WARNING: Cannot read {topic_folder}: {e}")
            continue

        if not files:
            print(f"  WARNING: topic_{topic_id} folder is empty, skipping.")
            continue

        total_topics += 1
        topic_copied = 0
        topic_skipped = 0

        for filename in sorted(files):
            src = os.path.join(topic_folder, filename)
            if not os.path.isfile(src):
                continue  # skip subdirectories inside topic folders

            dst = os.path.join(output_dir, filename)

            if os.path.exists(dst) and not overwrite:
                if dry_run:
                    print(f"  [DRY-RUN] SKIP (exists): {filename}")
                topic_skipped += 1
                total_files_skipped += 1
                continue

            if dry_run:
                action = "OVERWRITE" if os.path.exists(dst) else "COPY"
                print(f"  [DRY-RUN] {action}: topic_{topic_id}/{filename}  →  {output_dir}/{filename}")
            else:
                shutil.copy2(src, dst)

            topic_copied += 1
            total_files_copied += 1

        if not dry_run:
            print(f"  topic_{topic_id}: {topic_copied} files copied, {topic_skipped} skipped.")

    print()
    print("=" * 60)
    if dry_run:
        print("  DRY-RUN complete (nothing was actually copied).")
    else:
        print("  MERGE complete.")
    print(f"  Topics processed : {total_topics}")
    print(f"  Files copied     : {total_files_copied}")
    print(f"  Files skipped    : {total_files_skipped}  (already existed, use --overwrite to replace)")
    print(f"  Output directory : {output_dir}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description="Merge per-topic subfolder KG outputs into a single flat directory."
    )
    parser.add_argument(
        "--input_dir",
        required=True,
        help="Directory containing topic_NNN/ subfolders (the --per_topic_folders output).",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Destination flat directory where all files will be copied.",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        default=False,
        help="Print what would be copied without actually copying anything.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        default=False,
        help="Overwrite files in the output directory if they already exist. "
             "Default: skip existing files.",
    )
    parser.add_argument(
        "--topic_range",
        nargs=2,
        type=int,
        metavar=("FROM", "TO"),
        default=None,
        help="Only merge topics in this inclusive range, e.g. --topic_range 501 800.",
    )

    args = parser.parse_args()

    topic_range = tuple(args.topic_range) if args.topic_range else None

    print("=" * 60)
    print("  Merge topic folders → flat directory")
    print(f"  Input  : {args.input_dir}")
    print(f"  Output : {args.output_dir}")
    if topic_range:
        print(f"  Range  : {topic_range[0]} – {topic_range[1]}")
    if args.dry_run:
        print("  Mode   : DRY-RUN (no files will be written)")
    if args.overwrite:
        print("  Mode   : OVERWRITE existing files")
    print("=" * 60)
    print()

    merge(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        dry_run=args.dry_run,
        overwrite=args.overwrite,
        topic_range=topic_range,
    )


if __name__ == "__main__":
    main()
