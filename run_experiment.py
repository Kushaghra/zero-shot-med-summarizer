"""Compare Lead-3, zero-shot LLM and RAG LLM summaries on real clinical notes.

Usage (Colab, GPU runtime):
    python run_experiment.py --n 40
Writes results/metrics.json, results/results_table.md and results/predictions.csv.
"""
import argparse
import json
import os
import time

import pandas as pd

from src.data import load_eval_set
from src.evaluation import evaluate_summaries, flatten, load_reference
from src.llm import DEFAULT_MODEL, LocalLLM
from src.preprocessing import lead_sentences
from src.summarizer import is_valid_json, summarize_batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40, help="number of notes to evaluate")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--batch_size", type=int, default=4)
    args = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    print(f"Loading {args.n} clinical notes...")
    notes, ref_strings, ids = load_eval_set(n=args.n)
    ref_dicts = [load_reference(s) for s in ref_strings]
    ref_texts = [flatten(r) for r in ref_dicts]

    metrics = {}
    rows = {"idx": ids, "reference": ref_texts}

    # Baseline: first 3 sentences of the note (no model).
    lead = [lead_sentences(n, 3) for n in notes]
    metrics["Lead-3 baseline"] = evaluate_summaries(lead, ref_texts)
    rows["lead3"] = lead

    print(f"Loading LLM {args.model}...")
    llm = LocalLLM(args.model)

    for method in ["zero_shot", "rag"]:
        print(f"Running {method}...")
        t0 = time.time()
        preds, raw, contexts = summarize_batch(llm, notes, method=method,
                                               batch_size=args.batch_size)
        secs = time.time() - t0
        pred_texts = [flatten(p) for p in preds]
        m = evaluate_summaries(pred_texts, ref_texts, preds, ref_dicts)
        m["avg_input_chars"] = sum(len(c) for c in contexts) / len(contexts)
        m["sec_per_note"] = secs / len(notes)
        m["valid_json_rate"] = sum(is_valid_json(r) for r in raw) / len(raw)
        metrics[f"LLM {method}"] = m
        rows[f"{method}_summary"] = pred_texts

    with open("results/metrics.json", "w") as f:
        json.dump({"model": args.model, "n_notes": len(notes), "metrics": metrics}, f, indent=2)
    pd.DataFrame(rows).to_csv("results/predictions.csv", index=False)

    lines = ["| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Age acc. | Sex acc. | Valid JSON | Avg input chars |",
             "|---|---|---|---|---|---|---|---|"]
    for name, m in metrics.items():
        fmt = lambda k: f"{m[k]:.3f}" if m.get(k) is not None else "-"
        chars = f"{m['avg_input_chars']:.0f}" if "avg_input_chars" in m else "-"
        lines.append(f"| {name} | {fmt('rouge1')} | {fmt('rouge2')} | {fmt('rougeL')} | "
                     f"{fmt('age_accuracy')} | {fmt('sex_accuracy')} | {fmt('valid_json_rate')} | {chars} |")
    table = "\n".join(lines)
    with open("results/results_table.md", "w") as f:
        f.write(f"Model: `{args.model}`, {len(notes)} notes\n\n{table}\n")
    print("\n" + table)


if __name__ == "__main__":
    main()
