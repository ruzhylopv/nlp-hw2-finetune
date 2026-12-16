# Ukrainian grammatical error correction

Assignment 2, Natural Language Processing course, Ukrainian Catholic University. Author: Pavlo Ruzhylo.

**The report is in [report/README.md](report/README.md).**

To run the final model (Qwen3-8B with a LoRA adapter, downloaded from the Hugging Face Hub) on a CSV with `id` and `source` columns:

```bash
uv run inference.py --input path/to/test.csv
```
