from __future__ import annotations
from typing import Optional, Dict, Any
import contextlib
import math

try:
    from vllm import LLM, SamplingParams
except Exception:  # pragma: no cover
    LLM = None  # type: ignore
    SamplingParams = None  # type: ignore

from ...core.policy import make_policy


class ElasticKVAdapter:
    """
    v0.1: wraps vLLM and exposes a switch for no op policy.
    Future: intercept KV page maps and apply compaction.
    """

    def __init__(
        self,
        model: str,
        tokenizer: Optional[str] = None,
        tensor_parallel_size: int = 1,
        dtype: Optional[str] = None,
        kv_config: Optional[Dict[str, Any]] = None,
        **llm_kwargs: Any,
    ) -> None:
        if LLM is None:
            raise RuntimeError("vLLM is not installed. Please install vLLM to use ElasticKV.")

        self.kv_cfg = kv_config or {}
        self.enabled: bool = bool(self.kv_cfg.get("enabled", False))
        policy_name: str = self.kv_cfg.get("policy", "noop")
        self.policy = make_policy(policy_name)

        self.llm = LLM(
            model=model,
            tokenizer=tokenizer,
            tensor_parallel_size=tensor_parallel_size,
            dtype=dtype,
            **llm_kwargs,
        )

    def generate(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        if SamplingParams is None:
            raise RuntimeError("vLLM SamplingParams not available.")
        params = SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
        )

        # v0.1 no interception. Return baseline vLLM output.
        # Future: call into page manager before decode steps.
        outputs = self.llm.generate([prompt], params)

        return outputs

    def logits_for_prompt(
        self,
        prompt: str,
        max_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
    ):
        """
        Convenience: return tokens and per step logits for parity tests.
        """
        # vLLM returns per token logprobs in the outputs. Use those to form a comparable vector.
        outs = self.generate(prompt, max_tokens=max_tokens, temperature=temperature, top_p=top_p)
        seq = outs[0]
        # logits are not always directly exposed. We compare normalized logprobs instead.
        # Build a deterministic vector by summing top logprob values per step.
        step_scores = []
        for t in seq.outputs[0].logprobs:
            # t is dict token -> logprob
            if not t:
                step_scores.append(0.0)
            else:
                # stable checksum like value: sum of top K logprobs
                vals = sorted(t.values(), reverse=True)[:5]
                step_scores.append(sum(vals))
        return step_scores, seq.outputs[0].text
