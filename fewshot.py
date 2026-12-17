"""Few-shot baseline: the SAME base model and SAME instruction as the LoRA run,
but no training. Instead, the prompt shows 2 example notes with their
reference summaries (taken from the training pool, never from the 40 eval notes).

This answers: "How much of the fine-tuning gain is just learning the output
format?" If few-shot already matches LoRA, the gain was mostly format. If LoRA
is still clearly better, fine-tuning learned more than the format.

Usage (GPU needed, e.g. Kaggle T4):
    python fewshot.py

Writes results/fewshot_metrics.json, results/fewshot_predictions.csv and
updates results/results_table.md.
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import DATASET, load_eval_set
from src.evaluation import evaluate_summaries, flatten, load_reference
from src.finetune import (FT_PROMPT, SYSTEM, age_sex_native, generate_summaries,
                          parse_native, target_text)
from src.llm import DEFAULT_MODEL
from src.report import write_table
from src.summarizer import is_valid_json


def pick_examples(tokenizer, exclude_idx, k=2, min_chars=1500, max_chars=2500,
                  max_target_tokens=600, seed=0, dataset=None):
    """k short notes (with full reference summaries) that are NOT eval notes,
    so the prompt stays short enough for a T4."""
    ds = dataset if dataset is not None else load_dataset(DATASET, split="train")
    exclude = set(int(i) for i in exclude_idx)
    ds = ds.filter(lambda r: r["full_note"] is not None
                   and min_chars <= len(r["full_note"]) <= max_chars
                   and int(r["idx"]) not in exclude
                   and len(flatten(load_reference(r["summary"]))) > 50)
    ds = ds.shuffle(seed=seed)
    examples = []
    for row in ds:
        tgt = target_text(row["summary"])
        if len(tokenizer(tgt, add_special_tokens=False)["input_ids"]) > max_target_tokens:
            continue
        examples.append({"idx": int(row["idx"]), "note": row["full_note"], "summary": tgt})
        if len(examples) == k:
            break
    return examples


def make_fewshot_prompt_fn(examples):
    """Multi-turn chat: each example is a (user note -> assistant summary) turn,
    then the real note. Same system message and instruction as fine-tuning."""
    def prompt_fn(tokenizer, note):
        messages = [{"role": "system", "content": SYSTEM}]
        for ex in examples:
            messages.append({"role": "user", "content": FT_PROMPT.format(note=ex["note"])})
            messages.append({"role": "assistant", "content": ex["summary"]})
        messages.append({"role": "user", "content": FT_PROMPT.format(note=note)})
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt_fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--max_new_tokens", type=int, default=1024)  # same limit as the LoRA run
    ap.add_argument("--batch_size", type=int, default=2)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    assert torch.cuda.is_available(), "Turn on a GPU (Kaggle: Settings > Accelerator > GPU T4)."

    notes, ref_strings, eval_ids = load_eval_set(n=args.n_eval)
    ref_dicts = [load_reference(s) for s in ref_strings]
    ref_texts = [flatten(r) for r in ref_dicts]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    examples = pick_examples(tok, exclude_idx=eval_ids, k=args.k)
    assert not set(e["idx"] for e in examples) & set(int(i) for i in eval_ids)
    prompt_fn = make_fewshot_prompt_fn(examples)
    sample_len = len(tok(prompt_fn(tok, notes[0][:6000]), add_special_tokens=False)["input_ids"])
    print(f"{len(examples)} examples (ids {[e['idx'] for e in examples]}); "
          f"prompt for the first eval note = {sample_len} tokens")

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16, device_map={"": 0})
    model.eval()

    t0 = time.time()
    raw, truncated = generate_summaries(model, tok, notes, max_new_tokens=args.max_new_tokens,
                                        batch_size=args.batch_size, prompt_fn=prompt_fn)
    sec_per_note = (time.time() - t0) / len(notes)

    preds = [parse_native(r) for r in raw]
    pred_texts = [flatten(p) for p in preds]
    m = evaluate_summaries(pred_texts, ref_texts, [age_sex_native(p) for p in preds], ref_dicts)
    m["valid_json_rate"] = sum(is_valid_json(r) for r in raw) / len(raw)
    m["truncated_outputs"] = truncated
    m["avg_input_chars"] = sum(len(n[:6000]) for n in notes) / len(notes)
    m["sec_per_note"] = sec_per_note

    with open("results/fewshot_metrics.json", "w") as f:
        json.dump({"model": args.model, "method": f"{args.k}-shot prompting (no training)",
                   "example_ids": [e["idx"] for e in examples], "metrics": m}, f, indent=2)
    pd.DataFrame({"idx": eval_ids, "reference": ref_texts, "fewshot_summary": pred_texts,
                  "raw_output": raw}).to_csv("results/fewshot_predictions.csv", index=False)
    write_table(args.model)
    print(open("results/results_table.md").read())


if __name__ == "__main__":
    main()
