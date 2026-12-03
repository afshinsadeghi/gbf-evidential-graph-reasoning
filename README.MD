# Evidential Graph Reasoning for LLM Factuality

Code for the EACL 2027 paper **"Evidential Graph Reasoning for LLM Factuality: A Belief-Function Fusion of Retrieved Triples"** (Afshin Sadeghi, Sebastian Schmidt, Sujan Sai Gannamaneni, Michael Mock; Fraunhofer IAIS).

🔗 Repository: <https://github.com/afshinsadeghi/gbf-evidential-graph-reasoning>  
📊 Data: <https://huggingface.co/datasets/afshinsadeghi/gbf-evidential-graph-reasoning-kgs>  
📁 Full documentation: **[llm_validator/README.md](llm_validator/README.md)**

## Summary

Graph-RAG systems usually hand the retrieved subgraph back to an LLM, so the way evidence is combined stays hidden. This project replaces that LLM-as-judge step with explicit belief-function fusion:

1. **Graph extraction**: claims and evidence documents are converted into `(subject, relation, object)` triples with GPT-4.1.
2. **Matching and pruning**: claim entities are matched to evidence entities with Qwen3-Embedding-0.6B (τ = 0.60), and the subgraph is pruned with an approximate all-Steiner-trees procedure.
3. **Graph Belief Function (GBF)**: each triple receives a basic belief assignment over {Confirmed, Rejected, Θ}, and the assignments are fused with Yager's rule.
4. **Hierarchical GBF (H-GBF)**: compositional operators (conjunction, chain, temporal, aggregation, negation-by-absence) combine related triples before root fusion.
5. **Deferral**: when the fused evidence is not decisive, H-GBF (full) defers to the no-retrieval LLM.

**Evaluated on** benchmarks built from the raw source documents of AVeriTeC (Gold, Answer, Docs) and on PubHealth, with GPT-4.1, Gemma-4-31B-it and Llama-3.3-70B-Instruct.

**Main findings.** H-GBF is more accurate than raw-text RAG and adapted GraphRAG in all four GPT-4.1 settings. On the least noisy benchmark (Answer) it is also significantly more accurate than the no-retrieval LLM, and the gains are largest with a weaker parametric model (Gemma-4-31B-it). When most retrieved triples are neutral (Docs) or the evidence is frequently wrong-signed (PubHealth), the gains over the no-retrieval LLM disappear.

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

The extracted knowledge graphs (AVeriTeC and PubHealth with GPT-4.1, plus an AVeriTeC subset with Qwen3.5-397B) and all run outputs are released as a Hugging Face dataset: <https://huggingface.co/datasets/afshinsadeghi/gbf-evidential-graph-reasoning-kgs>. Download and unpack them into the expected folders with:

```bash
cd llm_validator
python scripts/download_data.py
```

See [llm_validator/README.md](llm_validator/README.md#data) for the contents and folder layout. Graphs derived from AVeriTeC are distributed under its CC BY-NC 4.0 licence, graphs derived from PubHealth under its MIT licence.

## Folder layout

```text
.
├── README.MD            ← this file
└── llm_validator/       ← code, scripts, demo (see llm_validator/README.md)
```

## Licence

Code: Apache License 2.0, see [llm_validator/LICENSE](llm_validator/LICENSE).

