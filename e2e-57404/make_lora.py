#!/usr/bin/env python3
"""Write a random PEFT LoRA adapter on q_proj, v_proj and lm_head.

The weights are random on purpose: the check only needs an adapter whose
lm_head LoRA changes the logits, so chunked lm_head passes are exercised.

    python make_lora.py Qwen/Qwen2.5-0.5B-Instruct /root/e2e57404/lora-synth
"""

import sys

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM


def main():
    base, out = sys.argv[1], sys.argv[2]
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16)
    config = LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=["q_proj", "v_proj", "lm_head"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
        init_lora_weights=False,
    )
    peft_model = get_peft_model(model, config)
    with torch.no_grad():
        for name, param in peft_model.named_parameters():
            if "lora_B" in name:
                # Small enough to keep the logits finite and ordered sensibly.
                param.mul_(0.05)
    # Only the LoRA matrices: no copy of the base embedding or lm_head.
    peft_model.save_pretrained(out, save_embedding_layers=False)
    keys = sorted(k for k in peft_model.state_dict() if "lora_" in k and "lm_head" in k)
    print("saved", out, "lm_head keys:", keys)


if __name__ == "__main__":
    main()
