Model: `Qwen/Qwen2.5-3B-Instruct`, 40 held-out notes

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Age acc. | Sex acc. | Valid JSON | Avg input chars | Sec/note |
|---|---|---|---|---|---|---|---|---|
| Lead-3 baseline | 0.275 | 0.159 | 0.178 | - | - | - | - | - |
| LLM zero_shot | 0.370 | 0.215 | 0.241 | 0.950 | 0.974 | 0.975 | 3262 | 3.7 |
| LLM rag | 0.319 | 0.178 | 0.210 | 0.925 | 1.000 | 1.000 | 1417 | 3.3 |
| LLM few-shot (2 examples) | 0.472 | 0.273 | 0.302 | 0.850 | 0.872 | 0.875 | 3262 | 25.3 |
| LLM LoRA fine-tuned | 0.663 | 0.495 | 0.525 | 0.875 | 0.923 | 0.925 | 3262 | 24.8 |
