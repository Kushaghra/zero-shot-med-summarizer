# Zero-Shot Medical Report Summarizer (LLM + RAG)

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

Full outputs: [`results/predictions.csv`](results/predictions.csv), [`results/metrics.json`](results/metrics.json).

## Run it

**Colab (easiest):** click the badge above, set Runtime → T4 GPU, and run the cells in order.

**Locally with a GPU:**
```bash
pip install -r requirements.txt
python run_experiment.py --n 40
```

## Project structure

```
src/preprocessing.py   PDF text extraction (pypdf), cleaning, Lead-N baseline
src/llm.py             Loads the open LLM, batched generation
src/summarizer.py      Prompt, zero-shot and RAG (LangChain + FAISS) summarization
src/evaluation.py      ROUGE, age/sex accuracy, JSON flattening
src/data.py            Loads the evaluation dataset
run_experiment.py      Runs all methods and writes results/
notebooks/colab_run.ipynb  Step-by-step Colab notebook
data/sample_reports/   Fictitious sample PDF report for the demo
```

*Research demo only. Not for clinical use.*
