# Evidential Graph Reasoning (GBF / H-GBF)

Repository: <https://github.com/afshinsadeghi/gbf-evidential-graph-reasoning>

Code for the paper **"Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples"** (EACL 2027).

The method verifies a claim against knowledge-graph triples extracted from evidence documents. Instead of passing the retrieved subgraph to an LLM judge, it fuses the triples explicitly with Dempster–Shafer belief functions:

1. **Graph extraction** (`src/pipeline/m1_kg_extraction/`): claims and evidence documents are turned into `(subject, relation, object)` triples with GPT-4.1 (few-shot prompts).
2. **Matching and pruning** (`src/pipeline/m2_graph_context_reasoning/`): claim entities are matched to evidence entities with Qwen3-Embedding-0.6B at τ = 0.60, and the matched subgraph is pruned with an approximate all-Steiner-trees procedure (`steinernet`).
3. **Triple scoring** (`src/pipeline/m3_fact_check/kg_comparison_verifier.py`): each triple receives a polarity score E ∈ {−2,…,2} and a strength W, turned into an L2 basic belief assignment m(C) = (max(E,0)/2)²·W.
4. **GBF**: flat fusion of all triple BBAs with Yager's rule (`--fusion dst`).
5. **H-GBF** (`src/pipeline/m3_fact_check/graphical_GBF-DST/`): an LLM group identifier forms compounds (conjunction, chain, temporal, aggregation, negation-by-absence); typed operators combine them, each compound is Shafer-discounted, and the root is fused with Yager's rule. The verdict is the argmax over m(C), m(R), m(Θ).
6. **H-GBF (full)**: when the fused evidence is not decisive (m(Θ) wins), the claim is deferred to the no-retrieval LLM (Vanilla-LLM).

## Repository layout

```text
llm_validator/
├── src/pipeline/
│   ├── 0_fever_dataset_selected_data_extraction/   AVeriTeC subset selection
│   ├── m1_kg_extraction/                          graph extraction (claims and documents)
│   ├── m2_graph_context_reasoning/                entity matching + Steiner pruning
│   ├── m3_fact_check/                             triple scoring, GBF, baselines, analyses
│   │   └── graphical_GBF-DST/                     H-GBF (hgbf_dst.py, run_hgbf_dst.py, ...)
│   └── utility/
├── evaluation_scripts/                            κ_refute, CIs, camera-ready ablations, figures
├── scripts/                                       batched graph extraction
├── demo/                                          CLI and web demo (one claim at a time)
└── .env.example                                   environment variables for the LLM back ends
```

## Setup

```bash
cd llm_validator
uv venv --python 3.11 && source .venv/bin/activate
uv pip install -r requirements.txt      # includes Flask for the demo
cp .env.example .env    # then fill in your keys / endpoints
```

All LLM calls go through one client, `src/pipeline/utility/llm_caller.py`, which uses the OpenAI-compatible Chat Completions API. Any provider that offers this API works by setting three variables in `.env`: `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. `.env.example` lists settings for OpenAI, Anthropic Claude, Azure OpenAI and local servers (vLLM, Ollama). The cross-LLM experiments select a back end per model with profiles (`LLM_GEMMA_*`, `LLM_LLAMA_*`). Test the configuration with `python src/pipeline/utility/llm_caller.py "Say hello"`.

| Back end | `LLM_BASE_URL` | Notes |
|---|---|---|
| OpenAI | `https://api.openai.com/v1` | |
| Anthropic Claude | `https://api.anthropic.com/v1/` | OpenAI SDK compatibility endpoint |
| Azure OpenAI | `https://<resource>.openai.azure.com/openai/v1/` | or `LLM_AZURE_API_VERSION` for classic deployments |
| vLLM | `http://localhost:8000/v1` | `vllm serve <model>`; `LLM_MODEL` = the served model name |
| Ollama | `http://localhost:11434/v1` | `ollama pull <model>`; any non-empty `LLM_API_KEY` |
| SGLang, LM Studio, llama.cpp server, OpenRouter, Together, Groq | their `/v1` endpoint | any OpenAI-compatible server |

In the paper, GPT-4.1 ran on Azure OpenAI and the open-weight models on a local server, all at temperature 0.

### Provider examples

Put one of these blocks in `llm_validator/.env`, then check it with `python src/pipeline/utility/llm_caller.py "Say hello"`.

**OpenAI**

```bash
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-...
LLM_MODEL=gpt-4.1
```

**Anthropic Claude** (through Anthropic's OpenAI SDK compatibility endpoint)

```bash
LLM_BASE_URL=https://api.anthropic.com/v1/
LLM_API_KEY=<your Claude API key>
LLM_MODEL=<Claude model name, e.g. claude-sonnet-4-5>
```

**vLLM** (local GPU server)

```bash
# terminal 1
pip install vllm
vllm serve meta-llama/Llama-3.3-70B-Instruct          # serves on http://localhost:8000/v1

# .env
LLM_BASE_URL=http://localhost:8000/v1
LLM_API_KEY=not-needed
LLM_MODEL=meta-llama/Llama-3.3-70B-Instruct            # must match the served model name
```

**Ollama** (local, CPU or GPU)

```bash
# terminal 1
ollama pull llama3.3                                   # the Ollama server listens on http://localhost:11434

# .env
LLM_BASE_URL=http://localhost:11434/v1
LLM_API_KEY=ollama                                     # any non-empty string
LLM_MODEL=llama3.3
```

The same client can also be used from your own code:

```python
import sys; sys.path.insert(0, "src/pipeline/utility")
from llm_caller import LLMCaller

llm = LLMCaller()                       # reads LLM_BASE_URL / LLM_API_KEY / LLM_MODEL from .env
print(llm.call("Is Pluto a planet? Answer in one sentence."))

claude = LLMCaller(model="claude-sonnet-4-5")   # override the model for one caller
gemma = LLMCaller(profile="GEMMA")              # use the LLM_GEMMA_* settings
```

## Data

### Source datasets

- **AVeriTeC**: claims of the training split and the shared-task knowledge store, <https://huggingface.co/chenxwh/AVeriTeC> (`data_store/knowledge_store/train`). Licence: CC BY-NC 4.0.
- **PubHealth**: <https://github.com/neemakot/Health-Fact-Checking>. Licence: MIT.

### Released knowledge graphs and run outputs

Hugging Face dataset: <https://huggingface.co/datasets/afshinsadeghi/gbf-evidential-graph-reasoning-kgs>

| Set | Extractor | Claims | Unpacks to |
|---|---|---|---|
| AVeriTeC graphs | GPT-4.1 | 1,201 | `data/kg_extraction_gpt/` |
| AVeriTeC matched subgraphs (τ = 0.60, Steiner-pruned) | GPT-4.1 | 1,058 | `data/paper_v2_out_kg_emb_thr060/` |
| PubHealth graphs | GPT-4.1 | 1,234 | `data/PUBHEALTH/out_kg/` |
| PubHealth matched subgraphs | GPT-4.1 | 1,212 | `data/paper_v2_out_kg_pubhealth_emb_thr060/` |
| AVeriTeC graphs, subset (extractor comparison in the Appendix) | Qwen3.5-397B | 509 | `data/kg_extraction_qwen/` |
| AVeriTeC matched subgraphs, subset | Qwen3.5-397B | 429 | `data/paper_v2_out_kg_averitec_emb_thr060_qwen/` |
| Run outputs (scores, predictions, baselines, caches) | GPT-4.1, Gemma-4-31B-it, Llama-3.3-70B | – | `results/`, `evaluation_scripts/kappa_refute_csvs_*/` |

There is no Qwen extraction for PubHealth. No raw web documents are redistributed.

**Download** (run inside `llm_validator/`):

```bash
pip install huggingface_hub
python scripts/download_data.py                 # GPT-4.1 graphs + run outputs (what the paper uses)
python scripts/download_data.py --sets all      # also the Qwen3.5-397B extraction
python scripts/download_data.py --sets results  # only the run outputs: enough to recompute every table
```

The script verifies checksums and unpacks everything into the paths above. To do it by hand, download the `.tar.gz` files from the dataset page and run `tar -xzf <file>.tar.gz` inside `llm_validator/`.

After unpacking, the layout is:

```text
llm_validator/
├── data/                         graphs and matched subgraphs (configs point here)
├── results/                      scored triples, H-GBF predictions, baselines
└── evaluation_scripts/
    └── kappa_refute_csvs_*/      final H-GBF (full) predictions (Tables 3 and 5)
```

With these files every table can be recomputed without LLM calls, e.g.:

```bash
python evaluation_scripts/generate_kappa_refute_csvs.py --llm gpt4.1 --modes gold answer docs pubhealth
python evaluation_scripts/noise_level_table2.py
```

## Running the pipeline

```bash
# 1. Graph extraction (AVeriTeC claims and evidence; PubHealth analogous)
python src/pipeline/m1_kg_extraction/s1_extract_kg_using_train_evidence_claim.py \
    --input <averitec_dir> --output_dir <kg_dir> --read_query --read_evidence --n 0-1199
python src/pipeline/m1_kg_extraction/s1_extract_kg_using_pubhealth.py --input <pubhealth.tsv> --output_dir <kg_dir>
#    batched version for large runs: scripts/run_kg_extraction_batched.sh

# 2. Entity matching (τ = 0.60) and Steiner pruning
python src/pipeline/m2_graph_context_reasoning/s2_reason_related_triples_kg_and_claim.py \
    --input_dir <kg_dir> --output_dir <matched_dir> --type text_embedd

# 3. Triple scoring (E, W per triple) and Vanilla-LLM verdicts; also the LLM-as-judge baseline.
#    Configs: kg_comparison_config_{gold,answer,docs,pubhealth}_thr060*.yaml.
#    PubHealth is run with --mode docs and the pubhealth config.
cd src/pipeline
python m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_gold_thr060.yaml --mode gold --fusion dst
python m3_fact_check/kg_comparison_verifier.py --config m3_fact_check/kg_comparison_config_gold_thr060_llm_direct.yaml --mode gold --fusion llm_direct
cd ../..
#    The paper runs read scored_triples_<mode>_4axis.csv, written by
#    src/pipeline/m3_fact_check/four_axis_triple_scorer.py; only E and W are used by GBF / H-GBF.

# 4. H-GBF and H-GBF (full), deployed setting: group identifier without 4-axis features,
#    Shafer discounting on, root top-k per polarity = 1 (Gold), 0 (Answer), 4 (Docs), 0 (PubHealth)
python src/pipeline/m3_fact_check/graphical_GBF-DST/run_hgbf_dst.py --mode gold \
    --scored-triples results/scores_averitec_thr060/gold/scored_triples_gold_4axis.csv \
    --gbf-csv <kg_comparison_result_gold_dst_*.csv from step 3> \
    --claims-dir <kg_dir> --group-identifier no4axis --root-topk 1 \
    --output-dir results/graphical_GBF-DST/deployed_topk_tau060_freshcache/gold/K1_disc_on

# 5. Apply the paper's coverage estimate κ (κ_refute) and write the final prediction CSVs
python evaluation_scripts/generate_kappa_refute_csvs.py --llm gpt4.1 --modes gold answer docs pubhealth
```

Flat GBF in Table 4 uses the L2 construction above and is computed by `src/pipeline/m3_fact_check/tau_sensitivity_pubhealth.py` from the same scored triples.

## Paper results and the scripts that produce them

| Paper element | Script |
|---|---|
| Table 3 (main results, GPT-4.1), Table 5 (Gemma, Llama) | `evaluation_scripts/reeval_kappa_refute_cross_llm.py`, `evaluation_scripts/generate_kappa_refute_csvs.py` (`--llm gpt4.1 / gemma / lamma`) |
| RAG baseline | `src/pipeline/m3_fact_check/faiss_rag_baseline.py`, `run_faiss_rag_baseline.sh` |
| GraphRAG (adapted-summary) baseline | `src/pipeline/m3_fact_check/graphrag_summary_baseline.py`, `run_graphrag_baseline.sh` |
| Vanilla-LLM baseline | `without_kg_verdict` column of the H-GBF CSVs; `src/pipeline/m3_fact_check/make_no_kg_baseline_csv.py` |
| Significance markers, Appendix I (paired bootstrap CIs) | `src/pipeline/m3_fact_check/graphical_GBF-DST/bootstrap_ci_hgbf_v2.py` |
| Table 4 (standalone GBF / H-GBF vs LLM judge) | `run_hgbf_dst.py` (pure-DST CSVs), `src/pipeline/m3_fact_check/tau_sensitivity_pubhealth.py` (committed accuracy / macro-F1) |
| Table 2 (noise level: neutral triples, misleading claims) | `evaluation_scripts/noise_level_table2.py` |
| Figure 2 (noise level) | `evaluation_scripts/plot_evidence_quality_pies.py` |
| κ and γ_φ sensitivity | `evaluation_scripts/kappa_gamma_sensitivity.py` |
| L1 vs L2 BBA ablation | `evaluation_scripts/bba_l1_vs_l2_ablation.py` |
| Summation vs Yager ablation | `evaluation_scripts/summation_vs_yager_ablation.py` |
| Root top-k ablation | `src/pipeline/m3_fact_check/hgbf_topk_retrieval.py` |
| Yager conflict analysis | `src/pipeline/m3_fact_check/compute_yager_conflict_k.py` |
| Cost-sensitive verdict rule | `src/pipeline/m3_fact_check/cost_sensitive_devtest_v2.py` |
| Regression check of all reported cells | `evaluation_scripts/refresh_all_cells_20260802.py` |

The scripts in `evaluation_scripts/` and the ablations run offline on cached scored triples and group-identifier caches; they make no LLM calls.

Other files in `src/pipeline/m3_fact_check/` (e.g. `option_a_*`, `nli_dst_baseline.py`, `claim_decomposition_dst.py`) are exploratory analyses from the development of the method and are kept for completeness; they are not needed to reproduce the paper.

## Demo

`demo/` runs the full per-claim pipeline (extraction, matching, Steiner pruning, scoring, group identification, H-GBF) on a pasted claim and evidence text. See [demo/README.md](demo/README.md).

## Licence

Code: Apache License 2.0 (see [LICENSE](LICENSE)). Data derived from AVeriTeC: CC-BY-NC-4.0.

## Citation

```bibtex
@inproceedings{sadeghi2027evidential,
  title     = {Evidential Graph Reasoning for {LLM} Factuality: A Belief-Function Fusion of Retrieved Triples},
  author    = {Sadeghi, Afshin and Schmidt, Sebastian and Gannamaneni, Sujan Sai and Mock, Michael},
  booktitle = {Proceedings of the 2027 Conference of the European Chapter of the Association for Computational Linguistics (EACL)},
  year      = {2027}
}
```
