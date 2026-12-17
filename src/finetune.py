"""LoRA fine-tuning of an open-weight LLM for structured clinical summarization.

The model learns to write the dataset's own structured JSON summary
(visit motivation, patient information, history, symptoms, examinations,
diagnosis tests, treatments, discharge) directly from a clinical note.

Only the LoRA adapter weights are trained (about 1% of the parameters), and the
base model stays frozen in fp16, so a 3B model fits on one free 16 GB T4 GPU.
"""
import json
import math
import random
import time

import torch
from datasets import load_dataset
from peft import LoraConfig, get_peft_model

from src.data import DATASET
from src.evaluation import flatten, load_reference

SYSTEM = "You are a careful clinical documentation assistant."
FT_PROMPT = ("Summarize the clinical note below as a JSON object. Use only facts stated "
             "in the note.\n\nNOTE:\n{note}")


def chat_prompt(tokenizer, note: str) -> str:
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": FT_PROMPT.format(note=note)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def target_text(summary) -> str:
    """Compact JSON string of the reference summary (the training target)."""
    return json.dumps(load_reference(summary), ensure_ascii=False, separators=(", ", ": "))


def load_train_set(tokenizer, exclude_idx, n_train=1000, max_len=2048, max_target=900,
                   min_chars=1500, max_chars=6000, seed=0, dataset=None):
    """Pick training notes that are NOT in the evaluation set and fit in max_len tokens."""
    ds = dataset if dataset is not None else load_dataset(DATASET, split="train")
    exclude = set(int(i) for i in exclude_idx)
    ds = ds.filter(lambda r: r["full_note"] is not None
                   and min_chars <= len(r["full_note"]) <= max_chars
                   and int(r["idx"]) not in exclude
                   and len(flatten(load_reference(r["summary"]))) > 50)
    ds = ds.shuffle(seed=seed)

    examples = []
    for row in ds:
        prompt_ids = tokenizer(chat_prompt(tokenizer, row["full_note"]), add_special_tokens=False)["input_ids"]
        tgt_ids = tokenizer(target_text(row["summary"]) + tokenizer.eos_token,
                            add_special_tokens=False)["input_ids"]
        if len(tgt_ids) > max_target or len(prompt_ids) + len(tgt_ids) > max_len:
            continue
        examples.append({"input_ids": prompt_ids + tgt_ids,
                         # loss only on the summary tokens, not on the prompt
                         "labels": [-100] * len(prompt_ids) + tgt_ids})
        if len(examples) >= n_train:
            break
    return examples


def add_lora(model, r=16, alpha=32, dropout=0.05):
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=dropout, task_type="CAUSAL_LM",
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                                     "gate_proj", "up_proj", "down_proj"])
    model = get_peft_model(model, cfg)
    # LoRA weights in fp32 for stable fp16 mixed-precision training
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    return model


def count_params(model):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def train_lora(model, examples, epochs=1, lr=2e-4, grad_accum=8, warmup_frac=0.05,
               log_every=25, seed=0):
    """Plain PyTorch loop: batch size 1, gradient accumulation, cosine LR,
    fp16 autocast with gradient scaling. Returns a list of logged losses."""
    device = next(model.parameters()).device
    use_amp = device.type == "cuda"
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.config.use_cache = False
    model.train()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    steps = math.ceil(len(examples) * epochs / grad_accum)
    warmup = max(1, int(steps * warmup_frac))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / steps))))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    rng = random.Random(seed)
    log, running, n_seen, t0 = [], 0.0, 0, time.time()
    for ep in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for k, i in enumerate(order):
            ex = examples[i]
            ids = torch.tensor([ex["input_ids"]], device=device)
            labels = torch.tensor([ex["labels"]], device=device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                loss = model(input_ids=ids, labels=labels).loss / grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * grad_accum
            n_seen += 1
            if (k + 1) % grad_accum == 0 or k + 1 == len(order):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                sched.step()
            if n_seen % log_every == 0:
                avg = running / log_every
                log.append({"examples": n_seen, "loss": avg})
                print(f"  epoch {ep + 1}  {n_seen}/{len(examples) * epochs}  loss {avg:.3f}  "
                      f"({(time.time() - t0) / 60:.1f} min)", flush=True)
                running = 0.0
    model.eval()
    model.config.use_cache = True
    return log


@torch.no_grad()
def generate_summaries(model, tokenizer, notes, max_new_tokens=1024, batch_size=4, max_chars=6000,
                       prompt_fn=None):
    """prompt_fn(tokenizer, note) -> prompt string. Defaults to the plain
    instruction used for fine-tuning (chat_prompt)."""
    prompt_fn = prompt_fn or chat_prompt
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    device = next(model.parameters()).device
    outs, truncated = [], 0
    for i in range(0, len(notes), batch_size):
        batch = [prompt_fn(tokenizer, n[:max_chars]) for n in notes[i:i + batch_size]]
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            gen = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 pad_token_id=tokenizer.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1]:]
        for row in new:
            if tokenizer.eos_token_id not in row.tolist() and tokenizer.pad_token_id not in row.tolist():
                truncated += 1
        outs.extend(t.strip() for t in tokenizer.batch_decode(new, skip_special_tokens=True))
    return outs, truncated


def parse_native(text: str) -> dict:
    """Parse the fine-tuned model's JSON (dataset schema). Never crashes."""
    data = load_reference(text)
    return data if data else {"diagnosis": text.strip()[:500]}


def _norm_key(k) -> str:
    return str(k).lower().replace("_", " ").replace("-", " ").strip()


def _find_key(obj, name):
    """First value whose key normalizes to `name`, searching nested dicts/lists."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if _norm_key(k) == name and not isinstance(v, (dict, list)):
                return v
        for v in obj.values():
            found = _find_key(v, name)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for v in obj:
            found = _find_key(v, name)
            if found is not None:
                return found
    return None


def age_sex_native(pred: dict) -> dict:
    """Age/sex from a model's JSON. Prefers the "patient information" section,
    tolerating key spellings like "patient_information" / "Patient Information",
    and falls back to the first "age"/"sex" (or "gender") key anywhere in the output."""
    info = None
    if isinstance(pred, dict):
        for k, v in pred.items():
            if _norm_key(k) == "patient information" and isinstance(v, dict):
                info = v
                break
    src = info if info is not None else pred
    sex = _find_key(src, "sex")
    if sex is None:
        sex = _find_key(src, "gender")      # same fact, different key name
    return {"age": _find_key(src, "age"), "sex": sex}
