# Clinical Report Summarizer: Zero-Shot, RAG and LoRA Fine-Tuning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kushaghra/zero-shot-med-summarizer/blob/main/notebooks/colab_run.ipynb)

Turns long, unstructured clinical notes and PDF medical reports into a structured summary
(age, sex, reason for visit, history, symptoms, diagnosis, treatments) **with no task-specific
training** (zero-shot), using an open instruction-tuned LLM. It runs free on a Colab T4 GPU, with no API key.

## Methods compared

| Method | What it does |
|---|---|
| **Lead-3 baseline** | First three sentences of the note (no model) |
| **LLM zero-shot** | The whole note goes into one JSON-output prompt |
| **LLM + RAG** | Note is chunked, embedded (`all-MiniLM-L6-v2`) into a **LangChain FAISS** index; only the chunks most relevant to each summary field are retrieved and given to the LLM |

LLM: `Qwen/Qwen2.5-3B-Instruct` (greedy decoding). Change it with `--model`.

## Evaluation

* **Data:** [AGBonnet/augmented-clinical-notes](https://huggingface.co/datasets/AGBonnet/augmented-clinical-notes)
  (MIT): clinical notes from published case reports, each with a structured JSON reference summary.
  40 notes (≥1,500 characters) sampled with a fixed seed.
* **Metrics:** ROUGE-1/2/L F1 against the reference summary, exact-match accuracy for
  age and sex, valid-JSON rate, and average prompt length.

## Results

`Qwen/Qwen2.5-3B-Instruct` on 40 clinical notes, Colab T4 GPU:

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Age acc. | Sex acc. | Valid JSON | Avg prompt chars | Sec / note |
|---|---|---|---|---|---|---|---|---|
| Lead-3 baseline | 0.275 | 0.159 | 0.178 | - | - | - | - | - |
| LLM zero-shot | **0.370** | **0.215** | **0.241** | **95.0%** | 97.4% | 97.5% | 3,262 | 3.7 |
| LLM + RAG | 0.319 | 0.178 | 0.210 | 92.5% | **100%** | **100%** | **1,417** | **3.3** |

**Takeaways**

* Zero-shot prompting beats the Lead-3 baseline by **+35% ROUGE-1** with no training data, and extracts
  age and sex correctly for 95% and 97% of patients.
* RAG cuts prompt length by **57%** and per-note latency by 12%, and always returns valid JSON,
  at a cost of about 5 ROUGE-1 points. On these notes, which fit in the context window, using the full
  note is more accurate. RAG becomes useful when reports are longer than the model's context.

## LoRA fine-tuning

`finetune_lora.py` fine-tunes the same `Qwen2.5-3B-Instruct` with **LoRA** (rank 16 on every attention
and MLP projection: 29.9M trainable parameters, 0.96% of the model). The base model stays frozen in fp16,
so it trains on one free 16 GB T4 GPU in 58 minutes.

* **Training data:** 1,000 other notes from the same dataset (about 1,500 tokens each), with each note's
  reference JSON summary as the target. The 40 evaluation notes are excluded by ID.
* **Training:** a plain PyTorch loop with loss only on the summary tokens (the prompt is masked), fp16
  autocast with gradient scaling, gradient checkpointing, cosine learning rate, and 1 epoch. Training
  loss fell from 0.96 to about 0.17.

**Results on the same 40 held-out notes:**

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Age acc. | Sex acc. | Valid JSON | Exact schema | Sec / note |
|---|---|---|---|---|---|---|---|---|
| LLM zero-shot | 0.370 | 0.215 | 0.241 | 95.0% | 97.4% | 97.5% | - | 3.7 |
| LLM + RAG | 0.319 | 0.178 | 0.210 | 92.5% | 100% | 100% | - | 3.3 |
| LLM 2-shot prompting (no training) | 0.472 | 0.273 | 0.302 | 85.0% | 87.2% | 87.5% | 0 / 36 | 25.3 |
| **LLM LoRA fine-tuned** | **0.663** | **0.495** | **0.525** | 87.5% | 92.3% | 92.5% | **37 / 37** | 24.8 |

**Is the gain just the output format?** To test this, `fewshot.py` gives the same base model the same
instruction plus 2 example notes with their reference summaries, with no training.

* Showing the format gets ROUGE-1 from 0.37 to 0.47, which is about a third of the gap.
  LoRA reaches 0.66, so about **two-thirds of the gain needs training**. (ROUGE treats `patient_information`
  and `patient information` the same, so key spelling does not decide this.)
* Even with two examples, prompting never reproduced the exact schema (0 of 36 parseable outputs).
  It renamed sections (`patient_information`, `treatment`, `imaging`) and often wrote `gender` for `sex`.
  The fine-tuned model followed the schema every time (37 of 37).
* Valid-JSON failures in both methods come from outputs that hit the 1,024-token generation limit
  (3 for LoRA, 4 for few-shot). On the complete LoRA outputs, sex is 100% correct and age is 35/37.
* Fine-tuned and few-shot outputs are much longer than zero-shot outputs, so both are about 7 times slower per note.

*Note:* age and sex for few-shot were recomputed from the saved predictions after the extractor was made
to accept key spellings like `patient_information` and `gender`. The first version only matched the exact key and reported 0%.

Full outputs: [`results/predictions.csv`](results/predictions.csv), [`results/fewshot_predictions.csv`](results/fewshot_predictions.csv),
[`results/finetune_predictions.csv`](results/finetune_predictions.csv), with all metrics in `results/*.json`.

## Run it

**Colab (easiest):** click the badge above, set Runtime → T4 GPU, and run the cells in order.

**Locally with a GPU:**
```bash
pip install -r requirements.txt
python run_experiment.py --n 40
```

**LoRA fine-tuning (Kaggle, GPU T4, Internet on):** open `notebooks/kaggle_finetune.ipynb` and choose
Run All, or run `python finetune_lora.py` (about 1–2 h on a T4; use `--n_train 300` for a quicker run).

**Few-shot baseline (Kaggle, GPU T4, Internet on):** open `notebooks/kaggle_fewshot.ipynb` and choose Run All,
or run `python fewshot.py` (about 30 min). It uses the same base model and instruction as the LoRA run, with no
training: the prompt shows 2 example notes and their reference summaries. This tests how much of the
fine-tuning gain is just learning the output format.

**LoRA on 2 GPUs with PyTorch DDP (Kaggle, GPU T4 x2):** open `notebooks/kaggle_ddp.ipynb` and choose Run All,
or run `torchrun --nproc_per_node=2 finetune_lora_ddp.py`. It uses the same data, hyper-parameters and global batch
of 8 as the 1-GPU run. Each GPU trains on half the notes, and DDP averages the LoRA gradients over NCCL once per
optimizer step (`no_sync` during gradient accumulation). A CPU test with 2 processes checks that one DDP step gives
the same weights as one single-process step on the same 8 examples (max difference 7e-9).

## Project structure

```
src/preprocessing.py   PDF text extraction (pypdf), cleaning, Lead-N baseline
src/llm.py             Loads the open LLM, batched generation
src/summarizer.py      Prompt, zero-shot and RAG (LangChain + FAISS) summarization
src/evaluation.py      ROUGE, age/sex accuracy, JSON flattening
src/data.py            Loads the evaluation dataset
src/finetune.py        LoRA setup, training loop, generation for the fine-tuned model
run_experiment.py      Runs all methods and writes results/
finetune_lora.py       LoRA fine-tuning + evaluation on the same 40 notes
fewshot.py             2-shot prompting baseline (same model, no training)
finetune_lora_ddp.py   LoRA fine-tuning on 2 GPUs with PyTorch DDP (torchrun)
src/ddp.py             DDP setup, data sharding, distributed training loop
src/report.py          Builds results_table.md from all metrics files
notebooks/colab_run.ipynb  Step-by-step Colab notebook
data/sample_reports/   Fictitious sample PDF report for the demo
```

*Research demo only. Not for clinical use.*
