"""Builds results/results_table.md from every metrics file that exists, so
the table always shows all methods run so far, in a fixed order."""
import json
import os

FILES = [("results/metrics.json", None),                # Lead-3, zero-shot, RAG
         ("results/fewshot_metrics.json", "LLM few-shot (2 examples)"),
         ("results/finetune_metrics.json", "LLM LoRA fine-tuned (1 GPU)"),
         ("results/finetune_ddp_metrics.json", "LLM LoRA fine-tuned (2-GPU DDP)")]


def write_table(model_name="Qwen/Qwen2.5-3B-Instruct", path="results/results_table.md"):
    rows = {}
    for f, name in FILES:
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        if name is None:
            rows.update(d["metrics"])
        else:
            rows[name] = d["metrics"]
    lines = ["| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Age acc. | Sex acc. | Valid JSON | Avg input chars | Sec/note |",
             "|---|---|---|---|---|---|---|---|---|"]
    for name, m in rows.items():
        f = lambda k: f"{m[k]:.3f}" if m.get(k) is not None else "-"
        chars = f"{m['avg_input_chars']:.0f}" if "avg_input_chars" in m else "-"
        sec = f"{m['sec_per_note']:.1f}" if "sec_per_note" in m else "-"
        lines.append(f"| {name} | {f('rouge1')} | {f('rouge2')} | {f('rougeL')} | {f('age_accuracy')} | "
                     f"{f('sex_accuracy')} | {f('valid_json_rate')} | {chars} | {sec} |")
    with open(path, "w") as fh:
        fh.write(f"Model: `{model_name}`, 40 held-out notes\n\n" + "\n".join(lines) + "\n")
