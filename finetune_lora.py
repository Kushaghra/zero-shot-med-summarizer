"""Fine-tune Qwen2.5-3B-Instruct with LoRA and compare it with the zero-shot
and RAG results on the SAME 40 held-out notes.

Usage (GPU needed, e.g. Kaggle T4):
    python finetune_lora.py                 # 1,000 training notes, 1 epoch (~1-1.5 h on a T4)
    python finetune_lora.py --n_train 200   # faster test run

Writes:
    models/lora-qwen2.5-3b/              trained LoRA adapter (small, not committed)
    results/finetune_metrics.json        metrics + training loss curve
    results/finetune_predictions.csv     fine-tuned summaries for the 40 notes
    results/results_table.md             updated table (all methods)
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_eval_set
from src.evaluation import evaluate_summaries, flatten, load_reference
from src.finetune import (add_lora, count_params, generate_summaries, load_train_set,
                          parse_native, train_lora)
from src.llm import DEFAULT_MODEL
from src.summarizer import is_valid_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--out_dir", default="models/lora-qwen2.5-3b")
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)
    assert torch.cuda.is_available(), "Turn on a GPU (Kaggle: Settings > Accelerator > GPU T4)."

    # 1) the exact same evaluation notes as run_experiment.py
    notes, ref_strings, eval_ids = load_eval_set(n=args.n_eval)
    ref_dicts = [load_reference(s) for s in ref_strings]
    ref_texts = [flatten(r) for r in ref_dicts]

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    # 2) training set: other notes from the same dataset, never the eval notes
    t0 = time.time()
    train = load_train_set(tok, exclude_idx=eval_ids, n_train=args.n_train, max_len=args.max_len)
    print(f"{len(train)} training notes (eval notes excluded), "
          f"avg {sum(len(e['input_ids']) for e in train) / len(train):.0f} tokens")

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16,
                                                 device_map={"": 0})
    model = add_lora(model, r=args.lora_r, alpha=2 * args.lora_r)
    trainable, total = count_params(model)
    print(f"Trainable LoRA params: {trainable / 1e6:.1f}M of {total / 1e9:.2f}B "
          f"({100 * trainable / total:.2f}%)")

    # 3) train
    t_train = time.time()
    loss_log = train_lora(model, train, epochs=args.epochs, lr=args.lr)
    train_min = (time.time() - t_train) / 60
    model.save_pretrained(args.out_dir)
    tok.save_pretrained(args.out_dir)

    # 4) evaluate on the 40 held-out notes
    t_gen = time.time()
    raw, truncated = generate_summaries(model, tok, notes)
    sec_per_note = (time.time() - t_gen) / len(notes)
    preds = [parse_native(r) for r in raw]
    pred_texts = [flatten(p) for p in preds]
    # age/sex: read from the same "patient information" field the reference uses
    age_sex_view = [{"age": (p.get("patient information") or {}).get("age") if isinstance(p.get("patient information"), dict) else None,
                     "sex": (p.get("patient information") or {}).get("sex") if isinstance(p.get("patient information"), dict) else None}
                    for p in preds]
    m = evaluate_summaries(pred_texts, ref_texts, age_sex_view, ref_dicts)
    m["valid_json_rate"] = sum(is_valid_json(r) for r in raw) / len(raw)
    m["truncated_outputs"] = truncated
    m["avg_input_chars"] = sum(len(n[:6000]) for n in notes) / len(notes)
    m["sec_per_note"] = sec_per_note

    info = {"model": args.model, "method": "LoRA fine-tuning", "n_train": len(train),
            "epochs": args.epochs, "lr": args.lr, "lora_r": args.lora_r,
            "trainable_params": trainable, "total_params": total,
            "train_minutes": round(train_min, 1), "metrics": m, "loss_curve": loss_log,
            "total_minutes": round((time.time() - t0) / 60, 1)}
    with open("results/finetune_metrics.json", "w") as f:
        json.dump(info, f, indent=2)
    pd.DataFrame({"idx": eval_ids, "reference": ref_texts, "finetuned_summary": pred_texts,
                  "raw_output": raw}).to_csv("results/finetune_predictions.csv", index=False)

    write_table(m, args.model)
    print(open("results/results_table.md").read())


def write_table(ft, model_name):
    rows = {}
    if os.path.exists("results/metrics.json"):
        rows.update(json.load(open("results/metrics.json"))["metrics"])
    rows["LLM LoRA fine-tuned"] = ft
    lines = ["| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Age acc. | Sex acc. | Valid JSON | Avg input chars | Sec/note |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, m in rows.items():
        f = lambda k: f"{m[k]:.3f}" if m.get(k) is not None else "-"
        chars = f"{m['avg_input_chars']:.0f}" if "avg_input_chars" in m else "-"
        sec = f"{m['sec_per_note']:.1f}" if "sec_per_note" in m else "-"
        lines.append(f"| {name} | {f('rouge1')} | {f('rouge2')} | {f('rougeL')} | {f('age_accuracy')} | "
                     f"{f('sex_accuracy')} | {f('valid_json_rate')} | {chars} | {sec} |")
    with open("results/results_table.md", "w") as fh:
        fh.write(f"Model: `{model_name}`, 40 held-out notes\n\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
