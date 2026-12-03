"""
llm_caller.py: one provider-agnostic LLM client for the whole project.

All LLM calls in this repository go through :class:`LLMCaller`. It speaks the
OpenAI Chat Completions API, which most providers and local servers accept:

    provider                     LLM_BASE_URL
    ---------------------------  -------------------------------------------------
    OpenAI                       https://api.openai.com/v1
    Anthropic (Claude)           https://api.anthropic.com/v1/
    Azure OpenAI (v1 API)        https://<resource>.openai.azure.com/openai/v1/
    vLLM / SGLang / LM Studio    http://localhost:8000/v1
    Ollama                       http://localhost:11434/v1

Configuration is read from environment variables (a ``.env`` file is loaded
automatically, see ``.env.example``):

    LLM_BASE_URL      endpoint of the OpenAI-compatible API (empty = OpenAI)
    LLM_API_KEY       API key for that endpoint
    LLM_MODEL         model name, e.g. gpt-4.1, claude-sonnet-4-5, google/gemma-3-27b-it
    LLM_TEMPERATURE   default 0.0 (all experiments in the paper use 0)
    LLM_MAX_TOKENS    optional cap on the response length
    LLM_TOKEN_LOG     optional CSV file for token-usage logging
    LLM_AZURE_API_VERSION  only for classic Azure deployments (uses AzureOpenAI)

Several back ends can be configured side by side with a *profile*: for profile
``GEMMA`` the variables ``LLM_GEMMA_BASE_URL``, ``LLM_GEMMA_API_KEY`` and
``LLM_GEMMA_MODEL`` override the plain ``LLM_*`` ones. The model-specific
modules (``simple_llm_caller_gemma.py`` etc.) are thin wrappers that select a
profile.

Model precedence: ``model=`` argument > ``LLM_<PROFILE>_MODEL`` > ``LLM_MODEL``
> a name set with :meth:`_set_llm_name` (legacy scripts pass e.g. "gpt-4.1").
"""
from __future__ import annotations

import csv
import logging
import os
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _load_env() -> None:
    """Load a .env file once: $LLM_ENV_FILE, else the nearest .env above the
    working directory, else llm_validator/.env next to this package."""
    try:
        from dotenv import find_dotenv, load_dotenv
    except ImportError:  # python-dotenv not installed: rely on the real environment
        return
    explicit = os.environ.get("LLM_ENV_FILE")
    if explicit:
        load_dotenv(explicit, override=False)
        return
    found = find_dotenv(usecwd=True)
    if found:
        load_dotenv(found, override=False)
        return
    repo_env = Path(__file__).resolve().parents[3] / ".env"   # llm_validator/.env
    if repo_env.exists():
        load_dotenv(repo_env, override=False)


_load_env()


def _env(name: str, profile: Optional[str], default: Optional[str] = None) -> Optional[str]:
    if profile:
        value = os.environ.get(f"LLM_{profile.upper()}_{name}")
        if value:
            return value
    value = os.environ.get(f"LLM_{name}")
    return value if value else default


class LLMCaller:
    """OpenAI-compatible chat client with the method names used across the project."""

    def __init__(
        self,
        profile: Optional[str] = None,
        model: Optional[str] = None,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        token_log_file: Optional[str] = None,
        max_retries: int = 5,
        strip_thinking: bool = True,
        **_legacy_kwargs,
    ) -> None:
        self.profile = profile
        self._model_arg = model
        self.system_prompt = system_prompt
        self.temperature = float(temperature if temperature is not None
                                 else _env("TEMPERATURE", profile, "0.0"))
        mt = max_tokens if max_tokens is not None else _env("MAX_TOKENS", profile)
        self.max_tokens = int(mt) if mt else None
        self.token_log_file = token_log_file or _env("TOKEN_LOG", profile)
        self.max_retries = max_retries
        self.strip_thinking = strip_thinking
        self._llm_name: Optional[str] = None      # legacy fallback name
        self._version = "openai_compatible"
        self._client = None

    # ------------------------------------------------------------------ setup
    @property
    def model(self) -> str:
        name = self._model_arg or _env("MODEL", self.profile) or self._llm_name
        if not name:
            raise ValueError("No model configured: set LLM_MODEL (or LLM_<PROFILE>_MODEL) in .env")
        return name

    # names read by older scripts
    llm_name = llm_model = llm_deployment = property(lambda self: self.model)

    def _set_llm_name(self, llm_name: str) -> None:
        """Legacy hook: only used when no model is configured in the environment."""
        self._llm_name = llm_name

    set_llm_name = _set_llm_name

    def _get_client(self):
        if self._client is None:
            api_key = _env("API_KEY", self.profile) or "not-needed"   # local servers ignore it
            base_url = _env("BASE_URL", self.profile)
            azure_version = _env("AZURE_API_VERSION", self.profile)
            if azure_version:
                from openai import AzureOpenAI
                self._client = AzureOpenAI(api_key=api_key, azure_endpoint=base_url,
                                           api_version=azure_version)
            else:
                from openai import OpenAI
                self._client = OpenAI(api_key=api_key, base_url=base_url or None)
        return self._client

    # ------------------------------------------------------------------- calls
    def call(self, prompt: str) -> str:
        """Send one user prompt and return the response text."""
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": prompt})
        kwargs = dict(model=self.model, messages=messages, temperature=self.temperature)
        if self.max_tokens:
            kwargs["max_tokens"] = self.max_tokens

        last_error: Optional[Exception] = None
        for attempt in range(1, self.max_retries + 1):
            try:
                completion = self._get_client().chat.completions.create(**kwargs)
                text = completion.choices[0].message.content or ""
                if self.strip_thinking:
                    text = _THINK_BLOCK.sub("", text).strip()
                self._log_usage(getattr(completion, "usage", None))
                return text
            except Exception as exc:  # network errors, rate limits, 5xx
                last_error = exc
                wait = min(2 ** attempt, 30)
                logger.warning("LLM call failed (attempt %d/%d): %s; retrying in %ds",
                               attempt, self.max_retries, exc, wait)
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts") from last_error

    # aliases kept so existing scripts work unchanged
    _call = call
    call_llm = call
    invoke = call

    def __call__(self, prompt: str) -> str:
        return self.call(prompt)

    # ---------------------------------------------------------------- logging
    def _log_usage(self, usage) -> None:
        if not (self.token_log_file and usage):
            return
        new = not os.path.exists(self.token_log_file)
        with open(self.token_log_file, "a", newline="") as f:
            writer = csv.writer(f)
            if new:
                writer.writerow(["timestamp", "model", "input_tokens", "output_tokens", "total_tokens"])
            writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), self.model,
                             getattr(usage, "prompt_tokens", ""), getattr(usage, "completion_tokens", ""),
                             getattr(usage, "total_tokens", "")])


# Older modules import the class under this name.
SimpleLLMCaller = LLMCaller


if __name__ == "__main__":
    # Smoke test: python src/pipeline/utility/llm_caller.py "Say hello"
    import sys
    print(LLMCaller().call(sys.argv[1] if len(sys.argv) > 1 else "Reply with the single word: ok"))
