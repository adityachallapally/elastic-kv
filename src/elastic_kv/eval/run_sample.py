from __future__ import annotations
import argparse
import yaml
import math
from typing import List

from elastic_kv.integrations.vllm.adapter import ElasticKVAdapter
try:
    from vllm import LLM, SamplingParams
except Exception:
    LLM = None
    SamplingParams = None


PROMPT = "You are a precise assistant. Answer briefly: What is the capital of France?"


def l2(a: List[float], b: List[float]) -> float:
    s = 0.0
    for x, y in zip(a, b):
        d = x - y
        s += d * d
    return math.sqrt(s)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--cfg", type=str, default="configs/default.yaml")
    args = parser.parse_args()

    with open(args.cfg, "r") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg.get("model", args.model)
    max_tokens = int(cfg.get("max_tokens", args.max_tokens))
    temperature = float(cfg.get("temperature", 0.0))
    top_p = float(cfg.get("top_p", 1.0))
    kv_cfg = cfg.get("elastic_kv", {"enabled": False, "policy": "noop", "log_tolerance": 1e-5})
    tol = float(kv_cfg.get("log_tolerance", 1e-5))

    # Baseline vLLM
    from vllm import LLM, SamplingParams  # type: ignore
    base_llm = LLM(model=model_name)
    base_params = SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=top_p)
    base_out = base_llm.generate([PROMPT], base_params)
    base_lp_vector = []
    for step in base_out[0].outputs[0].logprobs:
        vals = sorted(step.values(), reverse=True)[:5]
        base_lp_vector.append(sum(vals))

    # ElasticKV in no op mode
    ekv = ElasticKVAdapter(model=model_name, kv_config=kv_cfg)
    ekv_vec, ekv_text = ekv.logits_for_prompt(
        PROMPT, max_tokens=max_tokens, temperature=temperature, top_p=top_p
    )

    dist = l2(base_lp_vector, ekv_vec)
    print("Baseline answer:", base_out[0].outputs[0].text.strip())
    print("ElasticKV answer:", ekv_text.strip())
    print("Logprob checksum L2 distance:", dist)

    assert dist <= tol, f"Parity check failed, distance {dist} > tolerance {tol}"
    print("Parity check passed.")


if __name__ == "__main__":
    main()
