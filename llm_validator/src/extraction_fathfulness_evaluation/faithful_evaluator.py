import os
import json
from collections import Counter
from typing import List, Dict, Tuple

###############################################################################
# EXPECTED USER-IMPLEMENTED FUNCTIONS
###############################################################################

def call_llm(prompt: str) -> str:
    """
    User should implement this.

    Expected behavior:
        Input: prompt string
        Output: raw LLM response string
    """
    raise NotImplementedError


def load_text_and_triples(
    txt_file_path: str,
    nt_file_path: str
) -> Tuple[str, List[Tuple[str, str, str]]]:
    """
    User should implement this.

    Expected output:
        text: full source text
        triples: list of triples

    Example:
        [
            ("Tesla", "founded_by", "Elon Musk"),
            ("GPT-4", "released_by", "OpenAI")
        ]
    """
    raise NotImplementedError


###############################################################################
# EVALUATION PROMPT
###############################################################################

EVALUATION_PROMPT_TEMPLATE = """
You are an expert evaluator for knowledge graph extraction faithfulness.

Your task is to determine whether a knowledge graph triple is supported
by the provided source text.

IMPORTANT RULES:
- ONLY use information explicitly or implicitly contained in the source text.
- DO NOT use external world knowledge.
- Semantic paraphrases ARE allowed.
- If information is missing, label it Unsupported.
- If the triple conflicts with the source, label it Contradicted.

Possible labels:
1. Supported
2. Partially Supported
3. Unsupported
4. Contradicted

Return your answer STRICTLY as valid JSON in this format:

{{
    "label": "Supported",
    "reason": "Short explanation"
}}

SOURCE TEXT:
--------------------
{text}
--------------------

TRIPLE:
({head}, {relation}, {tail})
"""


###############################################################################
# SINGLE TRIPLE EVALUATION
###############################################################################

VALID_LABELS = {
    "Supported",
    "Partially Supported",
    "Unsupported",
    "Contradicted"
}


def evaluate_triple(
    text: str,
    triple: Tuple[str, str, str]
) -> Dict:
    """
    Evaluates one triple against source text using the LLM judge.
    """

    head, relation, tail = triple

    prompt = EVALUATION_PROMPT_TEMPLATE.format(
        text=text,
        head=head,
        relation=relation,
        tail=tail
    )

    raw_response = call_llm(prompt)

    try:
        parsed = json.loads(raw_response)

        label = parsed.get("label", "").strip()

        if label not in VALID_LABELS:
            raise ValueError(f"Invalid label: {label}")

        return {
            "triple": triple,
            "label": label,
            "reason": parsed.get("reason", "")
        }

    except Exception as e:
        return {
            "triple": triple,
            "label": "PARSE_ERROR",
            "reason": str(e),
            "raw_response": raw_response
        }


###############################################################################
# FILE-LEVEL EVALUATION
###############################################################################

def evaluate_graph_extraction(
    text: str,
    triples: List[Tuple[str, str, str]]
) -> Dict:
    """
    Evaluates all triples for one document.
    """

    results = []

    for triple in triples:
        result = evaluate_triple(text, triple)
        results.append(result)

    label_counts = Counter(r["label"] for r in results)

    total_valid = sum(
        label_counts[label]
        for label in VALID_LABELS
    )

    if total_valid == 0:
        faithfulness = 0.0
        relaxed_faithfulness = 0.0
    else:
        supported = label_counts["Supported"]
        partial = label_counts["Partially Supported"]

        faithfulness = supported / total_valid

        relaxed_faithfulness = (
            supported + 0.5 * partial
        ) / total_valid

    return {
        "results": results,
        "summary": {
            "total_triples": len(triples),
            "label_counts": dict(label_counts),
            "strict_faithfulness": faithfulness,
            "relaxed_faithfulness": relaxed_faithfulness
        }
    }


###############################################################################
# DATASET-LEVEL EVALUATION
###############################################################################

def evaluate_dataset(
    txt_folder: str,
    nt_folder: str,
    output_path: str = "faithfulness_results.json"
):
    """
    Evaluates all matching txt/nt files.
    """

    dataset_results = []

    aggregate_counts = Counter()

    txt_files = [
        f for f in os.listdir(txt_folder)
        if f.endswith(".txt")
    ]

    for txt_file in txt_files:

        base_name = os.path.splitext(txt_file)[0]

        nt_file = base_name + ".nt"

        txt_path = os.path.join(txt_folder, txt_file)
        nt_path = os.path.join(nt_folder, nt_file)

        if not os.path.exists(nt_path):
            print(f"[WARNING] Missing NT file for {txt_file}")
            continue

        print(f"Evaluating: {base_name}")

        text, triples = load_text_and_triples(
            txt_path,
            nt_path
        )

        doc_result = evaluate_graph_extraction(
            text=text,
            triples=triples
        )

        dataset_results.append({
            "document": base_name,
            "evaluation": doc_result
        })

        aggregate_counts.update(
            doc_result["summary"]["label_counts"]
        )

    ###########################################################################
    # OVERALL METRICS
    ###########################################################################

    total_valid = sum(
        aggregate_counts[label]
        for label in VALID_LABELS
    )

    if total_valid == 0:
        overall_faithfulness = 0.0
        overall_relaxed_faithfulness = 0.0
    else:
        supported = aggregate_counts["Supported"]
        partial = aggregate_counts["Partially Supported"]

        overall_faithfulness = supported / total_valid

        overall_relaxed_faithfulness = (
            supported + 0.5 * partial
        ) / total_valid

    final_output = {
        "dataset_summary": {
            "label_counts": dict(aggregate_counts),
            "strict_faithfulness": overall_faithfulness,
            "relaxed_faithfulness": overall_relaxed_faithfulness
        },
        "documents": dataset_results
    }

    ###########################################################################
    # SAVE RESULTS
    ###########################################################################

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(final_output, f, indent=2, ensure_ascii=False)

    print("\n==============================")
    print("DATASET EVALUATION COMPLETE")
    print("==============================")
    print(json.dumps(final_output["dataset_summary"], indent=2))


###############################################################################
# EXAMPLE USAGE
###############################################################################

if __name__ == "__main__":

    evaluate_dataset(
        txt_folder="source_texts",
        nt_folder="graphs",
        output_path="faithfulness_results.json"
    )