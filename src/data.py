"""Load evaluation data: real clinical case notes with reference summaries.

Dataset: AGBonnet/augmented-clinical-notes on Hugging Face (MIT license).
Each row has a clinical note ('full_note') and a structured JSON reference
summary ('summary'). Notes come from published case reports (PMC-Patients),
so there is no private patient data.
"""
from datasets import load_dataset

from src.evaluation import flatten, load_reference

DATASET = "AGBonnet/augmented-clinical-notes"


def load_eval_set(n: int = 40, seed: int = 42, min_chars: int = 1500):
    """Return n notes long enough that summarizing them is meaningful."""
    ds = load_dataset(DATASET, split="train")
    # Keep only notes that are long enough AND whose reference summary parses
    # into a non-empty summary, so every note can actually be scored.
    ds = ds.filter(lambda r: r["full_note"] is not None and len(r["full_note"]) >= min_chars
                   and len(flatten(load_reference(r["summary"]))) > 50)
    ds = ds.shuffle(seed=seed).select(range(min(n, len(ds))))
    return ds["full_note"], ds["summary"], ds["idx"]
