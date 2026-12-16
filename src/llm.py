"""Load an open instruction-tuned LLM and generate text in batches.

Runs free on a Colab T4 GPU. No API key needed.
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


class LocalLLM:
    def __init__(self, model_name: str = DEFAULT_MODEL, max_new_tokens: int = 320):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.tokenizer.padding_side = "left"  # required for batched generation
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            device_map="auto" if self.device == "cuda" else None,
        )
        self.model.eval()

    def _to_chat(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": "You are a careful clinical documentation assistant."},
            {"role": "user", "content": prompt},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

    @torch.no_grad()
    def generate(self, prompts, batch_size: int = 4):
        """Greedy (deterministic) generation for a list of prompts."""
        outputs = []
        for i in range(0, len(prompts), batch_size):
            batch = [self._to_chat(p) for p in prompts[i : i + batch_size]]
            enc = self.tokenizer(
                batch, return_tensors="pt", padding=True, truncation=True, max_length=6000
            ).to(self.model.device)
            out = self.model.generate(
                **enc,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
                pad_token_id=self.tokenizer.pad_token_id,
            )
            new_tokens = out[:, enc["input_ids"].shape[1] :]
            outputs.extend(self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
        return [o.strip() for o in outputs]
