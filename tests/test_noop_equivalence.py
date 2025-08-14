import os
import math
import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get("ELASTICKV_RUN_VLLM_TESTS", "0") != "1",
    reason="set ELASTICKV_RUN_VLLM_TESTS=1 to run parity test",
)

from elastic_kv.integrations.vllm.adapter import ElasticKVAdapter  # noqa: E402


def test_noop_parity():
    prompt = "State the capital of Canada in one word."
    model = os.environ.get("ELASTICKV_TEST_MODEL", "meta-llama/Llama-3.1-8B-Instruct")

    # Baseline
    from vllm import LLM, SamplingParams
    bl = LLM(model=model)
    sp = SamplingParams(max_tokens=32, temperature=0.0)
    out = bl.generate([prompt], sp)
    base_vec = []
    for step in out[0].outputs[0].logprobs:
        vals = sorted(step.values(), reverse=True)[:5]
        base_vec.append(sum(vals))

    # ElasticKV
    ekv = ElasticKVAdapter(model=model, kv_config={"enabled": False, "policy": "noop", "log_tolerance": 1e-5})
    ekv_vec, _ = ekv.logits_for_prompt(prompt, max_tokens=32, temperature=0.0)

    dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(base_vec, ekv_vec)))
    assert dist <= 1e-5
