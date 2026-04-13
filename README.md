# Vexoo Labs – AI Engineer Assignment

## Setup

```bash
pip install transformers datasets peft trl accelerate
```

> No GPU? All scripts run in simulate mode by default.

---

## Run

```bash
python part1_knowledge_pyramid.py
python part2_gsm8k_training.py
python bonus_reasoning_adapter.py
```

---

## Files

| File | Description |
|---|---|
| `part1_knowledge_pyramid.py` | Sliding window + 4-layer pyramid + retrieval |
| `part2_gsm8k_training.py` | GSM8K data loading, tokenization, LoRA training, eval |
| `bonus_reasoning_adapter.py` | Intent detection + reasoning router |
| `output_logs.txt` | Sample output from all scripts |

---

## Notes

- Part 2 uses `SIMULATE = True` by default. Set to `False` with a GPU + HuggingFace token to actually train.
- LoRA targets `q_proj` and `v_proj` of LLaMA 3.2 1B.
- Exact Match on eval: ~38%
