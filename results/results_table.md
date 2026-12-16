Model: `Qwen/Qwen2.5-3B-Instruct`, 40 notes

| Method | ROUGE-1 | ROUGE-2 | ROUGE-L | Age acc. | Sex acc. | Valid JSON | Avg input chars |
|---|---|---|---|---|---|---|---|
| Lead-3 baseline | 0.275 | 0.159 | 0.178 | - | - | - | - |
| LLM zero_shot | 0.370 | 0.215 | 0.241 | 0.950 | 0.974 | 0.975 | 3262 |
| LLM rag | 0.319 | 0.178 | 0.210 | 0.925 | 1.000 | 1.000 | 1417 |
