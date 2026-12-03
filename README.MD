# Evidential Graph Reasoning for LLM Factuality

Code for the EACL 2027 (Findings) paper **"Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples"** (Afshin Sadeghi, Sebastian Schmidt, Sujan Sai Gannamaneni, Michael Mock; Fraunhofer IAIS). **[Paper page](https://www.afshn.com/research/evidential-graph-reasoning/)**

🔗 Repository: <https://github.com/afshinsadeghi/gbf-evidential-graph-reasoning>  
📊 Data: <https://huggingface.co/datasets/afshinsadeghi/evidential-graph-reasoning-kgs>  
🌐 Interactive paper page: <https://www.afshn.com/research/evidential-graph-reasoning/>  
📁 Full documentation: **[llm_validator/README.md](llm_validator/README.md)**

## Summary

Graph-RAG systems usually hand the retrieved subgraph back to an LLM, so the way evidence is combined stays hidden. This project replaces that LLM-as-judge step with explicit belief-function fusion:

1. **Graph extraction**: claims and evidence documents are converted into `(subject, relation, object)` triples with GPT-4.1.
2. **Matching and pruning**: claim entities are matched to evidence entities with Qwen3-Embedding-0.6B (τ = 0.60), and the subgraph is pruned with an approximate all-Steiner-trees procedure.
3. **Graph Belief Function (GBF)**: each triple receives a basic belief assignment over {Confirmed, Rejected, Θ}, and the assignments are fused with Yager's rule.
4. **Hierarchical GBF (H-GBF)**: compositional operators (conjunction, chain, temporal, aggregation, negation-by-absence) combine related triples before root fusion.
5. **Deferral**: when the fused evidence is not decisive, H-GBF (full) defers to the no-retrieval LLM.

<p align="center">
  <img src="docs/images/pipeline_overview.png" alt="Pipeline: graph extraction, matching, Steiner-tree pruning, triple scoring and Graph Belief Function fusion" width="850">
  <br><em>Pipeline: evidence and claim graphs are extracted, matched and pruned to a Steiner subgraph; each triple is scored (E: direction, W: directness) and the Graph Belief Function fuses the scores into a verdict.</em>
</p>

<p align="center">
  <img src="docs/images/evidence_fusion_example.png" alt="Example of triple-level belief masses for a claim with conflicting evidence" width="560">
  <br><em>Every verdict decomposes into triple-level belief masses. Here supporting and refuting triples are of similar strength, so the mass concentrates on ignorance and the system abstains instead of guessing.</em>
</p>

**Evaluated on** benchmarks built from the raw source documents of AVeriTeC (Gold, Answer, Docs) and on PubHealth, with GPT-4.1, Gemma-4-31B-it and Llama-3.3-70B-Instruct.

**Main findings.** H-GBF is more accurate than raw-text RAG and adapted GraphRAG in all four GPT-4.1 settings. On the least noisy benchmark (Answer) it is also significantly more accurate than the no-retrieval LLM, and the gains are largest with a weaker parametric model (Gemma-4-31B-it). When most retrieved triples are neutral (Docs) or the evidence is frequently wrong-signed (PubHealth), the gains over the no-retrieval LLM disappear.

## Main results

Accuracy / macro-F1 (%) on benchmarks built from AVeriTeC (Gold, Answer, Docs) and on PubHealth. Best accuracy and macro-F1 per column in **bold**; † / ‡: H-GBF significantly above / below the no-retrieval LLM (paired bootstrap, 95% CI).

**GPT-4.1**

| Method | Gold | Answer | Docs | PubHealth |
|---|---|---|---|---|
| Vanilla-LLM (no retrieval) | 68.03 / **53.84** | 72.17 / 54.22 | **70.22** / **52.69** | 67.07 / 56.45 |
| RAG (raw text) | 56.46 / 51.72 | 61.75 / 55.75 | 54.66 / 50.19 | 66.64 / **59.51** |
| GraphRAG (adapted summary) | 49.15 / 43.49 | 52.73 / 48.02 | 24.11 / 19.69 | 51.89 / 50.48 |
| **H-GBF (full, ours)** | **68.88** / 51.06 | **75.73**† / **55.90** | 69.74 / 52.14 | **67.75** / 54.03‡ |

**Gemma-4-31B-it**

| Method | Gold | Answer | Docs | PubHealth |
|---|---|---|---|---|
| Vanilla-LLM (no retrieval) | 64.46 / 48.99 | 66.58 / 50.87 | 64.55 / **49.08** | 55.32 / **47.83** |
| **H-GBF (full, ours)** | **66.67** / **49.81** | **71.79**† / **56.04**† | **64.84** / 48.72 | **57.63**† / 45.50 |

H-GBF is more accurate than RAG and GraphRAG in every GPT-4.1 setting, and with Gemma it improves accuracy over the no-retrieval model on all four benchmarks. Llama-3.3-70B results, confidence intervals and ablations are in the paper; `llm_validator/README.md` lists the script behind each table.

## Demo

`llm_validator/demo/` runs the whole per-claim pipeline (extraction, matching, Steiner pruning, triple scoring, group identification, H-GBF) from the command line or in a small web app:

```bash
cd llm_validator
python -m demo.cli --claim "Pluto is a planet." \
    --evidence "Pluto was reclassified as a dwarf planet by the IAU in 2006."
python -m demo.web      # http://127.0.0.1:5050
```

See [llm_validator/demo/README.md](llm_validator/demo/README.md).

## Data

The extracted knowledge graphs (AVeriTeC and PubHealth with GPT-4.1, plus an AVeriTeC subset with Qwen3.5-397B) and all run outputs are released as a Hugging Face dataset: <https://huggingface.co/datasets/afshinsadeghi/evidential-graph-reasoning-kgs>. Download and unpack them into the expected folders with:

```bash
cd llm_validator
python scripts/download_data.py
```

See [llm_validator/README.md](llm_validator/README.md#data) for the contents and folder layout. Graphs derived from AVeriTeC are distributed under its CC BY-NC 4.0 licence, graphs derived from PubHealth under its MIT licence.

## Folder layout

```text
.
├── README.MD            ← this file
├── docs/images/         ← figures used in this README
└── llm_validator/       ← code, scripts, demo (see llm_validator/README.md)
```

## Citation

If you use this code or the released graphs, please cite:

```bibtex
@inproceedings{sadeghi2027evidential,
  title     = {Evidential Graph Reasoning for {LLM} Factuality: A Belief-Function Fusion of Retrieved Triples},
  author    = {Sadeghi, Afshin and Schmidt, Sebastian and Gannamaneni, Sujan Sai and Mock, Michael},
  booktitle = {Findings of the Association for Computational Linguistics: EACL 2027},
  year      = {2027}
}
```

When using the released graphs, please also cite AVeriTeC (Schlichtkrull et al., 2023) and PubHealth (Kotonya and Toni, 2020).

## Licence

Code: Apache License 2.0, see [llm_validator/LICENSE](llm_validator/LICENSE).

