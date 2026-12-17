"""Multi-GPU LoRA training with PyTorch DistributedDataParallel (DDP).

Launched with torchrun, one process per GPU. Every process holds a full copy of
the frozen fp16 base model plus the LoRA adapter, trains on its own half of the
data, and DDP averages the LoRA gradients across GPUs (all-reduce over NCCL)
before each optimizer step. The GLOBAL batch is kept the same as the
single-GPU run (8 examples per step), so the two runs are directly comparable.
"""
import math
import os
import random
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP


def setup():
    """Initialise the process group from torchrun's environment variables."""
    rank = int(os.environ.get("RANK", 0))
    world = int(os.environ.get("WORLD_SIZE", 1))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        backend = "nccl"
    else:                                   # CPU fallback, used for testing
        device = torch.device("cpu")
        backend = "gloo"
    if world > 1 and not dist.is_initialized():
        dist.init_process_group(backend=backend)
    return rank, world, local_rank, device


def is_main(rank):
    return rank == 0


def barrier(world):
    if world > 1:
        dist.barrier()


def cleanup(world):
    if world > 1 and dist.is_initialized():
        dist.destroy_process_group()


def main_first(rank, world):
    """Context manager: rank 0 runs the block first (e.g. downloads into the
    shared cache), the other ranks wait and then reuse the cached files."""
    class _Ctx:
        def __enter__(self):
            if not is_main(rank):
                barrier(world)

        def __exit__(self, *exc):
            if is_main(rank):
                barrier(world)
    return _Ctx()


def shard(items, rank, world, seed=0):
    """Same shuffled order on every rank; rank r takes every world-th item.
    Trimmed so every rank gets exactly the same number of examples."""
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    order = order[: len(order) - len(order) % world]
    return [items[i] for i in order[rank::world]]


def all_mean(value, world, device):
    if world == 1:
        return value
    t = torch.tensor([value], dtype=torch.float64, device=device)
    dist.all_reduce(t)
    return (t / world).item()


def train_lora_ddp(model, local_examples, rank, world, device, epochs=1, lr=2e-4,
                   global_batch=8, warmup_frac=0.05, log_every=25, seed=0):
    """Same recipe as src.finetune.train_lora (batch 1 + gradient accumulation,
    cosine LR, fp16 autocast + GradScaler, gradient checkpointing), but data-parallel.
    Gradients are only all-reduced on the last micro-step of each accumulation
    window (DDP.no_sync on the others), so communication happens once per step."""
    assert global_batch % world == 0, "global_batch must be divisible by the number of GPUs"
    accum = global_batch // world
    use_amp = device.type == "cuda"

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()
    ddp = DDP(model, device_ids=[device.index] if device.type == "cuda" else None,
              find_unused_parameters=False) if world > 1 else model

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = math.ceil(len(local_examples) * epochs / accum)
    warmup = max(1, int(steps * warmup_frac))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(seed + 1)
    log, running, n_local, tokens_local = [], 0.0, 0, 0
    if use_amp:
        torch.cuda.synchronize(device)
    t0 = time.time()
    for ep in range(epochs):
        order = list(range(len(local_examples)))
        rng.shuffle(order)                       # same permutation length on every rank
        for k, i in enumerate(order):
            ex = local_examples[i]
            ids = torch.tensor([ex["input_ids"]], device=device)
            labels = torch.tensor([ex["labels"]], device=device)
            boundary = (k + 1) % accum == 0 or k + 1 == len(order)
            sync_ctx = nullcontext() if (boundary or world == 1) else ddp.no_sync()
            with sync_ctx:
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    loss = ddp(input_ids=ids, labels=labels).loss / accum
                scaler.scale(loss).backward()
            running += loss.item() * accum
            n_local += 1
            tokens_local += len(ex["input_ids"])
            if boundary:
                # gradients are identical on all ranks here, so every rank takes the same step
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if n_local % log_every == 0:
                avg = all_mean(running / log_every, world, device)
                log.append({"examples": n_local * world, "loss": avg})
                if is_main(rank):
                    print(f"  epoch {ep + 1}  {n_local * world}/{len(local_examples) * world * epochs}  "
                          f"loss {avg:.3f}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
                running = 0.0
    if use_amp:
        torch.cuda.synchronize(device)
    barrier(world)
    seconds = time.time() - t0
    tokens = all_mean(tokens_local, world, device) * world
    model.eval()
    model.config.use_cache = True
    return {"loss_curve": log, "train_seconds": seconds, "optimizer_steps": steps,
            "tokens": int(tokens), "tokens_per_sec": tokens / seconds}


def gather_list(local, world):
    """Collect a python list from every rank (rank-ordered)."""
    if world == 1:
        return [local]
    out = [None] * world
    dist.all_gather_object(out, local)
    return out
