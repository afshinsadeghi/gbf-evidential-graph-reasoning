#!/usr/bin/env python3
import os
import sys
import argparse

# Add the parent directory to the path so we can import the modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from m3_fact_check.kg_comparison_verifier import KGComparisonVerifier
#from m3_fact_check.simple_llm_caller import SimpleLLMCaller as LLMCaller

def main():
    """
    Run the knowledge graph comparison experiment using gold triples.
    """
    parser = argparse.ArgumentParser(description="Run the knowledge graph comparison experiment with gold triples")
    parser.add_argument("--config", type=str, default="kg_comparison_config_gold.yaml",
                        help="Path to the YAML config file")
    parser.add_argument("--model", type=str, default="gpt-4.1",
                        help="LLM model to use for verification")
    parser.add_argument("--use-stored-scores", action="store_true",
                        help="Skip LLM triple scoring; fuse scores previously saved to --scores-file / scores_file")
    parser.add_argument("--scores-file", type=str, default=None,
                        help="Scored-triples CSV to read (with --use-stored-scores) or write to; "
                             "defaults to <output_dir>/scored_triples_gold.csv. A sibling "
                             "<same-name>.json cache with just the (E_i, W_i) scores is always "
                             "written alongside it too")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Where to write results/report/stats; overrides the config's output_dir")

    args = parser.parse_args()
    
    # Initialize the LLM caller with the specified model
    try:
        if args.model == "gpt-4.1":
            from m3_fact_check.simple_llm_caller_gpt import SimpleLLMCaller as LLMCaller
        elif args.model == "Gemma-4-26B-A4B-IT" or args.model == "gemma":
            from m3_fact_check.simple_llm_caller_gemma import SimpleLLMCaller as LLMCaller
        elif args.model == "Qwen3.5-35B-A3B-fp8" or args.model == "qwen":
            from m3_fact_check.simple_llm_caller_qwen import SimpleLLMCaller as LLMCaller
        elif args.model == "llama-3.3-70b-instruct-awq" or args.model == "lamma":
            from m3_fact_check.simple_llm_caller_lamma import SimpleLLMCaller as LLMCaller
        else:
            raise ValueError(f"Unsupported model: {args.model}")   
        llm_caller = LLMCaller()
        #if args.model:
        #    # Use the model name if specified
        #    print(f"Using model: {args.model}")
        #    # Set the model name using the appropriate method
        #    if hasattr(llm_caller, "_set_llm_name"):
        #        llm_caller._set_llm_name(args.model)
        #    elif hasattr(llm_caller, "_llm_name"):
        #        llm_caller._llm_name = args.model
    except Exception as e:
        print(f"Warning: Error initializing LLM caller: {e}")
        print("Proceeding without LLM caller (some functionality may be limited)")
        llm_caller = None
    
    # Initialize the verifier with the LLM caller
    verifier = KGComparisonVerifier(llm_caller_=llm_caller, config_path=args.config, mode="gold")
    
    # Run the experiment
    verifier.run_experiment(
        args.config,
        use_stored_scores=args.use_stored_scores or None,
        scores_file=args.scores_file,
        output_dir=args.output_dir,
    )

if __name__ == "__main__":
    main()
