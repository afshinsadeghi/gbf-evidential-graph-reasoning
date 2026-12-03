#!/usr/bin/env python3
"""
Download the released knowledge graphs and run outputs from Hugging Face
(https://huggingface.co/datasets/afshinsadeghi/gbf-evidential-graph-reasoning-kgs) and
unpack them into llm_validator/ (data/, results/, evaluation_scripts/kappa_refute_csvs_*/).

    python scripts/download_data.py                     # paper sets: GPT-4.1 graphs + run outputs
    python scripts/download_data.py --sets all          # also the Qwen3.5-397B extraction
    python scripts/download_data.py --sets results      # only the run outputs (enough for all tables)

Sets:
    graphs   averitec_gpt-4.1_{extracted,matched_thr060}, pubhealth_gpt-4.1_{extracted,matched_thr060}
    qwen     averitec_qwen3.5-397b_{extracted,matched_thr060}
    results  paper_results
    paper    graphs + results (default)
    all      everything

Requires: pip install huggingface_hub
"""
import argparse
import hashlib
import os
import tarfile

DATASET_REPO = os.environ.get("EGR_DATASET_REPO", "afshinsadeghi/gbf-evidential-graph-reasoning-kgs")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # llm_validator/

SETS = {
    "graphs": ["averitec_gpt-4.1_extracted", "averitec_gpt-4.1_matched_thr060",
               "pubhealth_gpt-4.1_extracted", "pubhealth_gpt-4.1_matched_thr060"],
    "qwen": ["averitec_qwen3.5-397b_extracted", "averitec_qwen3.5-397b_matched_thr060"],
    "results": ["paper_results"],
}
SETS["paper"] = SETS["graphs"] + SETS["results"]
SETS["all"] = SETS["graphs"] + SETS["qwen"] + SETS["results"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_extract(archive, dest):
    dest = os.path.realpath(dest)
    with tarfile.open(archive) as tar:
        for m in tar.getmembers():
            target = os.path.realpath(os.path.join(dest, m.name))
            if not target.startswith(dest + os.sep) or m.issym() or m.islnk():
                raise ValueError(f"unsafe path in archive: {m.name}")
        tar.extractall(dest)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", default="paper", choices=sorted(SETS))
    ap.add_argument("--repo-id", default=DATASET_REPO)
    ap.add_argument("--dest", default=ROOT, help="where to unpack (default: llm_validator/)")
    ap.add_argument("--keep-archives", action="store_true")
    a = ap.parse_args()
    if a.repo_id.startswith("<"):
        raise SystemExit("Set the dataset id: --repo-id <account>/<name> or EGR_DATASET_REPO")

    from huggingface_hub import hf_hub_download

    sums_path = hf_hub_download(a.repo_id, "SHA256SUMS", repo_type="dataset")
    expected = dict(line.split()[::-1] for line in open(sums_path) if line.strip())
    for name in SETS[a.sets]:
        fname = f"{name}.tar.gz"
        print(f"downloading {fname} ...", flush=True)
        path = hf_hub_download(a.repo_id, f"archives/{fname}", repo_type="dataset")
        if expected.get(fname) and sha256(path) != expected[fname]:
            raise SystemExit(f"checksum mismatch for {fname}")
        safe_extract(path, a.dest)
        print(f"  unpacked into {a.dest}")
    print("done")


if __name__ == "__main__":
    main()
