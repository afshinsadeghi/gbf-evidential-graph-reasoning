import os

env = dict(os.environ)
# safer caps (do these even if you avoid KMP_DUPLICATE_LIB_OK)
env.setdefault("OMP_NUM_THREADS", "1")
env.setdefault("MKL_NUM_THREADS", "1")
#calls LLM and answers the claim question using provided data 

from llm_validator.src.pipeline.m3_validation_and_explanation.LLM_as_judge_validation import LLMasJudgeValidation
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

class LLMJudgeRunner:
    """
    Minimal runner that expects you to implement:
      - self.vanilla_llm(query: str) -> str
      - self.call_llm(prompt: str) -> str

    If you already have a class with those methods, you can copy only
    llm_as_judge(...) and run_experiment_llm_as_judge(...) into your class.
    """
    def __init__(self):
        # Load environment variables
        self.llm_validator = LLMasJudgeValidation()

    # ------------------------ File loaders --------------------------
    @staticmethod
    def _json_load_lenient(path: Path) -> Any:
        """
        Load JSON from a file, but tolerate some common format variants:
          - Standard JSON (object or list).
          - JSON Lines (one JSON object per line).
          - A sequence of JSON objects separated by commas but not wrapped in [].
        """
        text = path.read_text(encoding="utf-8").strip()

        # Try standard JSON first
        try:
            return json.loads(text)
        except Exception:
            pass

        # Try JSON Lines (each non-empty line is a JSON object)
        try:
            lines = [ln for ln in text.splitlines() if ln.strip()]
            objs = [json.loads(ln) for ln in lines]
            # If it parses, return the list
            if objs:
                return objs
        except Exception:
            pass

        # Try to wrap multiple objects in a list by adding surrounding brackets
        try:
            candidate = text
            # Ensure it does not end with a dangling comma
            candidate = candidate.rstrip(", \n\t")
            candidate = f"[{candidate}]"
            return json.loads(candidate)
        except Exception as e:
            raise ValueError(
                f"Failed to parse JSON from {path}. "
                f"Ensure it's valid JSON, JSONL, or objects separated by commas."
            ) from e

    @staticmethod
    def _load_claims(path: Path) -> Dict[str, str]:
        data = LLMJudgeRunner._json_load_lenient(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path} should be a JSON object mapping claim_id -> claim")
        # Normalize keys to strings
        return {str(k): str(v) for k, v in data.items()}

    @staticmethod
    def _load_questions(path: Path) -> Dict[str, List[str]]:
        data = LLMJudgeRunner._json_load_lenient(path)
        if not isinstance(data, dict):
            raise ValueError(f"{path} should be a JSON object mapping claim_id -> [questions]")
        norm: Dict[str, List[str]] = {}
        for k, v in data.items():
            if isinstance(v, list):
                norm[str(k)] = [str(q) for q in v]
            elif v is None:
                norm[str(k)] = []
            else:
                # Single string case; coerce to list
                norm[str(k)] = [str(v)]
        return norm

    @staticmethod
    def _load_answer_list(path: Path) -> List[Dict[str, Any]]:
        data = LLMJudgeRunner._json_load_lenient(path)
        if isinstance(data, list):
            return data
        # Some dumps could be an object containing a list; try to extract
        if isinstance(data, dict):
            # If it's a dict, see if it has an obvious list field
            for val in data.values():
                if isinstance(val, list):
                    return val
        raise ValueError(f"{path} should be a JSON list of answer records")

    @staticmethod
    def _load_evidence_any(path: Path) -> Optional[Any]:
        if not path.exists():
            return None
        try:
            return LLMJudgeRunner._json_load_lenient(path)
        except Exception:
            return None
    # ----------------------------------------------------------------

    # --------------------- Small helper utilities -------------------
    @staticmethod
    def _pick_query_for_claim(questions: Dict[str, List[str]], claim_id: str, fallback: str) -> str:
        """
        Prefer the first question for a claim; if missing, fall back to the claim text.
        """
        qlist = questions.get(claim_id) or []
        return (qlist[0].strip() if qlist else fallback.strip())

    @staticmethod
    def _group_answers_by_claim(answer_list: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for rec in answer_list:
            cid = str(rec.get("claim_id"))
            grouped.setdefault(cid, []).append(rec)
        return grouped

    @staticmethod
    def _select_candidate_answer(grouped: Dict[str, List[Dict[str, Any]]], claim_id: str) -> Optional[str]:
        """
        Choose an 'answer' type if available; otherwise any 'result' found.
        """
        for rec in grouped.get(claim_id, []):
            if str(rec.get("type")).lower() == "answer":
                return str(rec.get("result", "")).strip()
        for rec in grouped.get(claim_id, []):
            if "result" in rec and rec["result"] not in (None, ""):
                return str(rec["result"]).strip()
        return None

    @staticmethod
    def _stringify_context(obj: Any, limit_chars: int = 6000, limit_lines: int = 150) -> str:
        """
        Turn a nested JSON evidence object into a compact textual snippet.
        This helps keep the LLM prompt under reasonable token limits.
        """
        def to_lines(x: Any) -> List[str]:
            if isinstance(x, dict):
                lines: List[str] = []
                for k, v in x.items():
                    if isinstance(v, list):
                        for vv in v:
                            lines.append(f"{k}: {vv}")
                    else:
                        lines.append(f"{k}: {v}")
                return lines
            if isinstance(x, list):
                return [str(i) for i in x]
            return [str(x)]

        lines = to_lines(obj)[:limit_lines]
        txt = "\n".join(lines)
        return txt[:limit_chars]

    @staticmethod
    def _read_nt_snippet(path: Path, limit_chars: int = 6000, limit_lines: int = 150) -> Optional[str]:
        """
        Read the first N lines from an .nt KG file to avoid overly long prompts.
        """
        if not path.exists():
            return None
        lines: List[str] = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for i, ln in enumerate(f):
                if i >= limit_lines:
                    break
                lines.append(ln.strip())
        snippet = "\n".join(lines)
        return snippet[:limit_chars] if snippet else None

    @staticmethod
    def _parse_true_false(raw_text: Optional[str]) -> Optional[bool]:
        """
        Parse the LLM's response to a boolean:
        - If both 'true' and 'false' appear, whichever appears first wins.
        - If only one appears, return that.
        - Otherwise, return None.
        """
        if raw_text is None:
            return None
        s = str(raw_text).strip().lower()
        if "true" in s and "false" in s:
            return s.index("true") < s.index("false")
        if "true" in s:
            return True
        if "false" in s:
            return False
        return None
    # ----------------------------------------------------------------

    # ------------------- Main experiment runner ---------------------
    def run_experiment_llm_as_judge(self, index: Optional[int], path_to_read: Union[str, Path]) -> Path:
        """
        Run the 'LLM as judge' experiment over all claims that have answers.

        Parameters
        ----------
        index : Optional[int]
            If provided, we also look for 'evidence_kg_<index>.nt' in the same folder
            and append a short snippet from it to the KG context.
            If None, we skip the .nt file and use only evidence_list.txt if present.
        path_to_read : str | Path
            Folder containing:
              - claim_dic.txt (JSON object: claim_id -> claim string)
              - question_set.txt (JSON object: claim_id -> [questions...])
              - answer_list.txt (JSON list of {claim_id, type, result})
              - evidence_list.txt (optional JSON evidence)

        Returns
        -------
        Path
            The path to a JSONL file with one record per judged claim:
              {
                "claim_id": ...,
                "claim": ...,
                "query": ...,
                "candidate_answer": ...,
                "kg_context_used": "...",
                "raw_judge_response": "...",
                "judge_verdict": true/false/null
              }
        """
        base = Path(path_to_read)
        claims_p = base / "claim_dic.txt"
        questions_p = base / "question_set.txt"
        answers_p = base / "answer_list.txt"
        evidence_json_p = base / "evidence_list.txt"

        # Ensure the required files exist
        missing = [p.name for p in (claims_p, questions_p, answers_p) if not p.exists()]
        if missing:
            raise FileNotFoundError(f"Missing files in {base}: {', '.join(missing)}")

        # Load the inputs
        claim_dic = self._load_claims(claims_p)
        question_dic = self._load_questions(questions_p)
        answer_list = self._load_answer_list(answers_p)
        answers_by_claim = self._group_answers_by_claim(answer_list)

        # Build KG context (from evidence_list.txt if available)
        kg_context = ""
        ev_any = self._load_evidence_any(evidence_json_p)
        if ev_any is not None:
            kg_context = self._stringify_context(ev_any)

        # If index is provided, also include a short snippet from evidence_kg_<index>.nt
        used_sources = []
        if ev_any is not None:
            used_sources.append("evidence_list.txt")

        if index is not None:
            nt_path = base / f"evidence_kg_{index}.nt"
            nt_snippet = self._read_nt_snippet(nt_path)
            if nt_snippet:
                kg_context = (kg_context + "\n" + nt_snippet) if kg_context else nt_snippet
                used_sources.append(nt_path.name)

        if not kg_context:
            kg_context = "No KG context available."
            used_sources.append("none")

        # Choose all claim_ids that appear in both claim_dic and answers
        claim_ids = sorted(set(claim_dic.keys()) & set(answers_by_claim.keys()))

        # Decide output file name
        out_path = base / f"judge_results_{index if index is not None else 'all'}.jsonl"

        # Iterate claims, build query + candidate answer, call judge LLM, and write results
        written = 0
        with out_path.open("w", encoding="utf-8") as fout:
            for cid in claim_ids:
                claim_text = (claim_dic.get(cid) or "").strip()
                query = self._pick_query_for_claim(question_dic, cid, fallback=claim_text)

                candidate_answer = self._select_candidate_answer(answers_by_claim, cid)
                if not candidate_answer:
                    # Nothing to judge for this claim
                    continue

                raw_resp = self.llm_validator.llm_as_judge(
                    query=query,
                    kg_context=kg_context
                )
                verdict = self._parse_true_false(raw_resp)

                rec = {
                    "claim_id": cid,
                    "claim": claim_text,
                    "query": query,
                    "candidate_answer": candidate_answer,
                    "kg_context_used": " + ".join(used_sources),
                    "raw_judge_response": raw_resp,
                    "judge_verdict": verdict,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1

        print(f"[judge] wrote {written} record(s) -> {out_path}")
        return out_path
    # ----------------------------------------------------------------


# ---------- Example usage (delete if you integrate into your own class) ----------
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser("input file name and output file name ")
    parser.add_argument("--input", default="", help="path to the input file", type=str)
    parser.add_argument("--index", default= 0, help="the test claim index", type=str)

    args = parser.parse_args()

    experiment_runner = LLMJudgeRunner()
    # sample dir: "llm_validator/data/AveriTec_selected12000"
    experiment_runner.run_experiment_llm_as_judge(index=args.index, path_to_read=args.input)
