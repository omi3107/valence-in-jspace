"""T11 test 1 (Colab GPU only): the dev model loads in fp16, thinking stays off.

Run on the runtime:  python -m pytest -q -m devgpu tests/test_devgpu.py
"""

import pytest

pytestmark = pytest.mark.devgpu

PROMPTS = ["What is 2 + 2?", "Name a colour.", "Say hello in French.", "Is water wet? One word.",
           "Give me one fruit."]


def test_dev_model_loads_in_fp16_and_five_generations_have_no_think():
    import torch

    from vibecheck.backend import Backend

    assert torch.cuda.is_available(), "needs the Colab GPU"
    backend = Backend.from_pretrained("Qwen/Qwen3-1.7B", "float16", device_map="cuda")
    assert next(backend.model.parameters()).dtype == torch.float16

    prompts = [backend.build_prompt([{"role": "user", "content": p}]) for p in PROMPTS]
    outs = backend.generate(prompts, max_new_tokens=24)  # raises ThinkingLeak on any think tag

    assert len(outs) == 5 and all("<think>" not in o for o in outs)
