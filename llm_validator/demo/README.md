# Evidential Graph Reasoning — Demo

A thin wrapper that exposes the paper's H-GBF pipeline as a **Python CLI**
and a **Flask web app**. Everything here is orchestration only; all reasoning
is delegated to the project's `src/pipeline/` modules unchanged.

## Structure

```
demo/
├── __init__.py
├── pipeline.py         orchestration wrapper (imports project modules)
├── cli.py              command-line front end
├── web.py              Flask front end
├── templates/
│   └── index.html      form + result view
├── static/
│   └── style.css       minimal styling
├── cache/              per-query LLM cache (created on first run)
├── requirements.txt
└── README.md
```

`demo/pipeline.py` is the single glue file. It:

1. Puts the repo on `sys.path` so `from llm_validator.src.pipeline...` and
   `from src.pipeline...` both resolve.
2. Calls, in order (same stages as the paper's deployed pipeline):
   - `extract_triple` × 2 — claim → claim-KG, evidence → evidence-KG
   - `retrieve_related_kg_triples.get_related_triples_by_text_embedd_match_entities`
     — semantic entity matching at $\tau=0.60$ (Qwen embeddings)
   - `.extended_by_one_hop` — expand the matched set by one graph hop
   - `.steiner_tree_clustering` — prune to the Steiner tree over matched
     entities as terminals
   - primary polarity/strength scorer — per-triple $(E, W)$ for the L2 BBA
   - `group_identifier_no4axis.identify_groups` — compound patterns
     (conjunction, chain, temporal, aggregation, negation-by-absence)
   - `run_hgbf_dst.build_dag` + `EvidentialDAG.evaluate` — Yager fusion → verdict
3. Caches the full result under `demo/cache/<sha256(evidence||claim||τ)>.json`
   so re-runs skip every LLM call.

No pipeline logic lives in `demo/`. Every mass, every compound decision, every
verdict comes from the project modules. The demo uses the same τ, K, and
compound-discount settings as the deployed configuration ($\tau=0.60$, no
root filter, discount on).

## Setup

From the repo root:

```bash
# 1. Have the project's normal environment activated
#    (whatever venv you use to run the paper's experiments).

# 2. Add Flask for the web UI:
pip install -r demo/requirements.txt

# 3. Configure the LLM back end in llm_validator/.env
#    (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL; see .env.example).
```

## CLI

```bash
# Inline args:
python -m demo.cli \
    --claim "Pluto is a planet." \
    --evidence "Pluto was reclassified as a dwarf planet by the IAU in 2006."

# From files:
python -m demo.cli \
    --claim-file    examples/claim.txt \
    --evidence-file examples/evidence.txt

# JSON output for piping:
python -m demo.cli --claim "..." --evidence "..." --json | jq .

# Force a fresh run:
python -m demo.cli --claim "..." --evidence "..." --no-cache

# Trace the stages:
python -m demo.cli --claim "..." --evidence "..." -v
```

Output includes: verdict (CONFIRMED / REJECTED / INSUFFICIENT-CONFLICTING),
the root masses $(m(C), m(R), m(\Theta))$, every scored triple with its $(E, W)$,
and the compound structure the group identifier produced.

## Web UI

```bash
python -m demo.web
# opens http://127.0.0.1:5050

# Optional environment:
#   DEMO_HOST=0.0.0.0 DEMO_PORT=8080 DEMO_DEBUG=1 python -m demo.web
```

The page has one form with a claim field and an evidence-text field. Submitting
runs the same `check_claim()` the CLI uses and renders:

- verdict pill (green / red / amber)
- root mass table
- triple table with per-row polarity colouring
- compound table with children indices, LLM confidence $\gamma_\varphi$, rationale

## Cache

All results are cached under `demo/cache/<hash>.json`, one file per unique
`(evidence, claim)` pair. Delete the file (or the whole folder) to force a fresh
run. Add `--no-cache` on the CLI or tick the checkbox on the web form.

## Notes

- The Qwen embedding model used for entity matching (`Qwen/Qwen3-Embedding-4B`
  by default in the project) is loaded on the first request and kept resident
  in the Flask process, so subsequent queries only pay the LLM cost.
- The wrapper uses the deployed defaults: `nei_gamma=1.0`, `root_topk=0`
  (no root filter — the demo works on small pasted evidence, so filtering
  is not applicable), compound Shafer discount ON, $\kappa$ computed from
  the retrieved subgraph.
- If the LLMCaller in this repo talks to a Fraunhofer-internal endpoint,
  ensure network access is available. Otherwise switch `LLMCaller` to whichever
  backend you have credentials for; the demo does not alter LLMCaller.
