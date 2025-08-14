# ElasticKV v0.1

Goal: prove parity with baseline when eviction is disabled, through a clean vLLM adapter and a no op policy. This is the golden check. Next release adds page level eviction.

## Quick start

```bash
make setup
# if you want to pin CUDA wheels, install vllm separately as needed
# pip install "vllm>=0.5.0" --extra-index-url https://download.pytorch.org/whl/cu121
make run-sample
