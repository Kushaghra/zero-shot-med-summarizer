"""Evaluation: ROUGE against reference summaries plus field-level accuracy."""
import ast
import json
import re

from rouge_score import rouge_scorer


def flatten(value, skip_none: bool = True) -> str:
    """Turn a (possibly nested) JSON summary into plain text for ROUGE."""
    parts = []

    def walk(v, key=""):
        if isinstance(v, dict):
            for k, x in v.items():
                walk(x, k)
        elif isinstance(v, list):
            for x in v:
                walk(x, key)
        else:
            s = str(v).strip()
            if skip_none and s.lower() in {"none", "", "null", "n/a"}:
                return
            parts.append(f"{key.replace('_', ' ')}: {s}" if key else s)

    walk(value)
    return ". ".join(parts)


def load_reference(summary_str) -> dict:
    """Parse a reference summary. Handles strict JSON and Python-style dicts."""
    if isinstance(summary_str, dict):
        return summary_str
    if not isinstance(summary_str, str) or not summary_str.strip():
        return {}
    text = summary_str.strip()
    try:
        data = json.loads(text)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        pass
    try:
        data = ast.literal_eval(text)
        return data if isinstance(data, dict) else {}
    except (ValueError, SyntaxError):
        pass
    # Last resort: cut to the outermost braces and retry.
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            data = json.loads(m.group(0))
            return data if isinstance(data, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def norm_age(x):
    m = re.search(r"\d+(\.\d+)?", str(x))
    return float(m.group(0)) if m else None


def norm_sex(x):
    s = str(x).strip().lower()
    if s.startswith(("f", "w")):
        return "female"
    if s.startswith("m"):
        return "male"
    return None


def reference_age_sex(ref: dict):
    info = ref.get("patient information", {}) if isinstance(ref, dict) else {}
    if not isinstance(info, dict):
        info = {}
    return norm_age(info.get("age")), norm_sex(info.get("sex"))


def field_accuracy(preds, refs):
    """Exact-match accuracy for age and sex (only where the reference has a value)."""
    age_hits = age_n = sex_hits = sex_n = 0
    for p, r in zip(preds, refs):
        ref_age, ref_sex = reference_age_sex(r)
        if ref_age is not None:
            age_n += 1
            age_hits += int(norm_age(p.get("age")) == ref_age)
        if ref_sex is not None:
            sex_n += 1
            sex_hits += int(norm_sex(p.get("sex")) == ref_sex)
    return {
        "age_accuracy": age_hits / age_n if age_n else None,
        "sex_accuracy": sex_hits / sex_n if sex_n else None,
    }


def rouge_scores(predictions, references):
    """Mean ROUGE F1 (with stemming) over all prediction/reference pairs."""
    keys = ["rouge1", "rouge2", "rougeL"]
    scorer = rouge_scorer.RougeScorer(keys, use_stemmer=True)
    totals = {k: 0.0 for k in keys}
    for pred, ref in zip(predictions, references):
        s = scorer.score(ref, pred)
        for k in keys:
            totals[k] += s[k].fmeasure
    n = max(len(predictions), 1)
    return {k: totals[k] / n for k in keys}


def evaluate_summaries(pred_texts, ref_texts, pred_dicts=None, ref_dicts=None):
    results = rouge_scores(pred_texts, ref_texts)
    if pred_dicts is not None and ref_dicts is not None:
        results.update(field_accuracy(pred_dicts, ref_dicts))
    return results
