"""Compatibility wrapper. All LLM calls go through src/pipeline/utility/llm_caller.py,
configured in .env (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL, or the LLM_LLAMA_* overrides). See .env.example.
Used for: Llama-3.3-70B-Instruct in the paper."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../utility"))
from llm_caller import LLMCaller as _LLMCaller  # noqa: E402


class SimpleLLMCaller(_LLMCaller):
    def __init__(self, *args, **kwargs):  # positional args of the old callers are ignored
        kwargs.setdefault('profile', "LLAMA")
        super().__init__(**kwargs)
