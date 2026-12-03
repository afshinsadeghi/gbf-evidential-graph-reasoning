#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Batch runner for KG embeddings (llm_validator.gfann.cli_train)

Example:
python train_all_kgs.py \
  --input-dir llm_validator/data/AveriTec_selected12000/1_out_kg \
  --epochs 100 --batch-size 25 --emb-dim 100 --num-neg 1000 \
  --save-every 5 --patience 50 --fast-eval
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

EVIDENCE_RE = re.compile(r"evidence_kg_(\d+)\.nt$")

def build_ckpt_dir(input_dir: Path, idx: str) -> Path:
    """
    from  .../<parent>/<input_dir.name>/evidence_kg_<idx>.nt
    to    .../<parent>/<input_dir.name>_<idx>_emb
    """
    return input_dir.parent / f"{input_dir.name}_{idx}_emb"

def find_evidence_files(input_dir: Path):
    files = sorted(input_dir.glob("evidence_kg_*.nt"))
    # find files in this patter
    pairs = []
    for f in files:
        m = EVIDENCE_RE.search(f.name)
        if m:
            pairs.append((f, m.group(1)))
    return pairs

def run_one(
    file_path: Path,
    idx: str,
    epochs: int,
    batch_size: int,
    emb_dim: int,
    num_neg: int,
    save_every: int,
    patience: int,
    fast_eval: bool,
    python_exec: str = sys.executable,
):
    ckpt_dir = build_ckpt_dir(file_path.parent, idx)
    # if runned before it exists and being skipped
    if ckpt_dir.exists():
        print(f"[skip] checkpoint dir exists: {ckpt_dir}")
        return 0

    cmd = [
        python_exec, "-m", "llm_validator.gfann.cli_train",
        "--train_nt_kg", str(file_path),
        "--epochs", str(epochs),
        "--batch_size", str(batch_size),
        "--emb_dim", str(emb_dim),
        "--num_neg", str(num_neg),
        "--save_every", str(save_every),
        "--patience", str(patience),
        "--test_nt_kg", str(file_path),
        "--checkpoint_dir", str(ckpt_dir),
    ]
    if fast_eval:
        cmd.append("--fast_eval")

    print(f"[run] idx={idx}  file={file_path.name}")
    print("      ->", " ".join(cmd))
    
    # Set environment variable to fix OpenMP error
    import os
    env = os.environ.copy()
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    
    proc = subprocess.run(cmd, env=env)
    return proc.returncode

def main():
    p = argparse.ArgumentParser("Run series of KG trainings and store models per file index")
    p.add_argument("--input-dir", required=True, type=Path,
                   help="Directory that contains evidence_kg_*.nt files (e.g., .../1_out_kg)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=25)
    p.add_argument("--emb-dim", type=int, default=100)
    p.add_argument("--num-neg", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=5)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--fast-eval", action="store_true", default=False)
    p.add_argument("--only-indices", type=str, default="",
                   help="Comma-separated indices to run (e.g., 0,1,5). Empty=all found.")
    args = p.parse_args()

    input_dir: Path = args.input_dir
    if not input_dir.is_dir():
        print(f"ERROR: input-dir not found: {input_dir}", file=sys.stderr)
        sys.exit(2)

    pairs = find_evidence_files(input_dir)
    if not pairs:
        print(f"ERROR: no evidence_kg_*.nt files in {input_dir}", file=sys.stderr)
        sys.exit(3)

    if args.only_indices:
        wanted = set(x.strip() for x in args.only_indices.split(",") if x.strip())
        pairs = [(f, i) for (f, i) in pairs if i in wanted]
        if not pairs:
            print("ERROR: no matching indices after filter.", file=sys.stderr)
            sys.exit(4)

    # running in order
    failures = []
    for f, idx in pairs:
        rc = run_one(
            f, idx,
            epochs=args.epochs,
            batch_size=args.batch_size,
            emb_dim=args.emb_dim,
            num_neg=args.num_neg,
            save_every=args.save_every,
            patience=args.patience,
            fast_eval=args.fast_eval,
            python_exec=sys.executable,
        )
        if rc != 0:
            failures.append((idx, rc))

    if failures:
        print("\nSome runs failed:")
        for idx, rc in failures:
            print(f"  index {idx}: return code {rc}")
        sys.exit(1)
    else:
        print("\nAll runs completed successfully.")

if __name__ == "__main__":
    main()

#sample
# "python -m llm_validator.gfann.cli_train --train_nt_kg llm_validator/data/AveriTec_selected12000/1_out_kg/evidence_kg_0.nt --epochs 100 --batch_size 25 --emb_dim 100  --num_neg 1000 --save_every 5 --patience 50 --test_nt_kg llm_validator/data/AveriTec_selected12000/1_out_kg/evidence_kg_0.nt --fast_eval --checkpoint_dir llm_validator/data/AveriTec_selected12000/1_out_kg_emb"

#all kg version
# python -m llm_validator.src.pipeline.m3_validation_and_explanation.all_KGs_embedding --input-dir llm_validator/data/AveriTec_selected12000/1_out_kg --only-indices 0,1,2 --fast-eval
