"""LoRA fine-tuning on 2 GPUs with PyTorch DDP (data parallel).

Same model, data, hyper-parameters and global batch (8) as finetune_lora.py,
so the only change is how the work is spread over the hardware. Evaluation on
the same 40 held-out notes is also split across the GPUs.

Usage (Kaggle, GPU T4 x2):
    torchrun --nproc_per_node=2 finetune_lora_ddp.py

Writes results/finetune_ddp_metrics.json, results/finetune_ddp_predictions.csv
and updates results/results_table.md. The adapter is saved to models/lora-ddp.
"""
import argparse
import json
import os
import time

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.data import load_eval_set
from src.ddp import (barrier, cleanup, gather_list, is_main, main_first, setup, shard,
                     train_lora_ddp)
from src.evaluation import evaluate_summaries, flatten, load_reference
from src.finetune import (add_lora, age_sex_native, count_params, generate_summaries,
                          load_train_set, parse_native)
from src.llm import DEFAULT_MODEL
from src.report import write_table
from src.summarizer import is_valid_json

SINGLE_GPU_TRAIN_MINUTES = 57.8   # finetune_lora.py on one T4 (results/finetune_metrics.json)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--n_train", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora_r", type=int, default=16)
    ap.add_argument("--global_batch", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=2048)
    ap.add_argument("--n_eval", type=int, default=40)
    ap.add_argument("--out_dir", default="models/lora-ddp")
    args = ap.parse_args()

    rank, world, local_rank, device = setup()
    assert device.type == "cuda", "Needs GPUs: Kaggle Settings > Accelerator > GPU T4 x2"
    if is_main(rank):
        os.makedirs("results", exist_ok=True)
        print(f"DDP: {world} processes, backend nccl, GPUs: "
              f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")

    # data + tokenizer: rank 0 downloads first, the other rank reuses the cache
    with main_first(rank, world):
        notes, ref_strings, eval_ids = load_eval_set(n=args.n_eval)
        tok = AutoTokenizer.from_pretrained(args.model)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        train = load_train_set(tok, exclude_idx=eval_ids, n_train=args.n_train, max_len=args.max_len)
    local_train = shard(train, rank, world)
    if is_main(rank):
        print(f"{len(train)} training notes -> {len(local_train)} per GPU; "
              f"global batch {args.global_batch} = {args.global_batch // world} per GPU x {world} GPUs")

    with main_first(rank, world):
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float16,
                                                     device_map={"": local_rank})
    model = add_lora(model, r=args.lora_r, alpha=2 * args.lora_r)
    trainable, total = count_params(model)

    stats = train_lora_ddp(model, local_train, rank, world, device, epochs=args.epochs,
                           lr=args.lr, global_batch=args.global_batch)
    if is_main(rank):
        model.save_pretrained(args.out_dir)
        print(f"Training: {stats['train_seconds'] / 60:.1f} min, "
              f"{stats['tokens_per_sec']:.0f} tokens/s across {world} GPUs")

    # evaluation: each GPU summarizes its own slice of the 40 notes
    t_gen = time.time()
    my_idx = list(range(rank, len(notes), world))
    raw_local, trunc_local = generate_summaries(model, tok, [notes[i] for i in my_idx])
    gathered = gather_list({"idx": my_idx, "raw": raw_local, "trunc": trunc_local}, world)
    gen_seconds = time.time() - t_gen

    if is_main(rank):
        raw = [None] * len(notes)
        for g in gathered:
            for i, r in zip(g["idx"], g["raw"]):
                raw[i] = r
        truncated = sum(g["trunc"] for g in gathered)
        ref_dicts = [load_reference(s) for s in ref_strings]
        ref_texts = [flatten(r) for r in ref_dicts]
        preds = [parse_native(r) for r in raw]
        pred_texts = [flatten(p) for p in preds]
        m = evaluate_summaries(pred_texts, ref_texts, [age_sex_native(p) for p in preds], ref_dicts)
        m["valid_json_rate"] = sum(is_valid_json(r) for r in raw) / len(raw)
        m["truncated_outputs"] = truncated
        m["avg_input_chars"] = sum(len(n[:6000]) for n in notes) / len(notes)
        m["sec_per_note"] = gen_seconds / len(notes)   # wall-clock, 2 GPUs in parallel

        train_min = stats["train_seconds"] / 60
        info = {"model": args.model, "method": f"LoRA fine-tuning, PyTorch DDP on {world} GPUs",
                "gpus": [torch.cuda.get_device_name(i) for i in range(world)],
                "n_train": len(train), "epochs": args.epochs, "lr": args.lr, "lora_r": args.lora_r,
                "global_batch": args.global_batch, "optimizer_steps": stats["optimizer_steps"],
                "trainable_params": trainable, "total_params": total,
                "train_minutes": round(train_min, 1), "tokens_trained": stats["tokens"],
                "tokens_per_sec": round(stats["tokens_per_sec"], 1),
                "single_gpu_train_minutes": SINGLE_GPU_TRAIN_MINUTES,
                "speedup_vs_single_gpu": round(SINGLE_GPU_TRAIN_MINUTES / train_min, 2),
                "scaling_efficiency": round(SINGLE_GPU_TRAIN_MINUTES / train_min / world, 2),
                "metrics": m, "loss_curve": stats["loss_curve"]}
        with open("results/finetune_ddp_metrics.json", "w") as f:
            json.dump(info, f, indent=2)
        pd.DataFrame({"idx": eval_ids, "reference": ref_texts, "ddp_summary": pred_texts,
                      "raw_output": raw}).to_csv("results/finetune_ddp_predictions.csv", index=False)
        write_table(args.model)
        print(f"\nSpeed-up vs 1 GPU: {info['speedup_vs_single_gpu']}x "
              f"(scaling efficiency {info['scaling_efficiency']:.0%})\n")
        print(open("results/results_table.md").read())
    barrier(world)
    cleanup(world)


if __name__ == "__main__":
    main()
