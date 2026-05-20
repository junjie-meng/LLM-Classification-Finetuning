# LLM Classification Finetuning

Kaggle competition workspace for [LLM Classification Finetuning](https://www.kaggle.com/competitions/llm-classification-finetuning).

This repository contains the current full-parameter SFT baseline, launch script, run logs, and small result artifacts. Model checkpoints and Kaggle data files are intentionally not tracked.

## Current Result

Run: `sft3_full_20260520_045531`

| Metric | Value |
| --- | ---: |
| Model | Qwen3-4B sequence classifier |
| Training | Full-parameter SFT, bf16, 8 x H200 |
| Input length | 1536 tokens |
| Epochs | 2 |
| Validation split | 5%, stratified |
| Validation logloss | 0.9140 |
| Validation accuracy | 0.5678 |

The generated `submission.csv` is based on the local Kaggle sample `test.csv`, which only has 3 rows. It is useful for format validation, not leaderboard estimation.

## Main Change From Initial Baseline

The initial script used a LoRA binary score model:

- It trained on response A and response B separately.
- It dropped all tie examples.
- It manually constructed a tie probability during inference.
- It saved a PEFT adapter but reloaded it as a normal sequence-classification model, which caused the classification head to be reinitialized and produced a CPU/CUDA device mismatch in inference.

The current script trains the competition target directly:

- One paired input per example: prompt + response A + response B.
- Three output classes: `winner_model_a`, `winner_model_b`, `winner_tie`.
- Full-parameter SFT, no LoRA/PEFT.
- Batched DDP training and batched inference.
- Full model checkpoint saving via `accelerate.get_state_dict`.

## Files

```text
baseline_sft.py                  # full-parameter 3-class SFT training + inference
run_sft_8gpu.sh                  # 8-GPU launcher for the shared cluster
download_kaggle.py               # helper for downloading competition data
inspect_data.py                  # helper for basic data inspection
logs/
  sft3_full_20260520_045531.log  # main full run log
  smoke_sft3_full.log            # small training smoke test
  smoke_sft3_infer.log           # small inference smoke test
results/
  training_metrics.jsonl         # structured epoch metrics
  submission.csv                 # sample-test submission output
```

## Remote Paths Used

```text
Code/data root:
/proj-tango-pvc/users/liujun/mengjunjie/kaggle_data

Model:
/proj-tango-pvc/users/liujun/mengjunjie/model/Qwen3-4b

Output:
/proj-tango-pvc/users/liujun/mengjunjie/kaggle_data/baseline_output_sft_3class

Best model checkpoint, not tracked in git:
/proj-tango-pvc/users/liujun/mengjunjie/kaggle_data/baseline_output_sft_3class/best_model
```

## Run

On the 8 x H200 node:

```bash
cd /proj-tango-pvc/users/liujun/mengjunjie/kaggle_data
./run_sft_8gpu.sh
```

The launcher writes logs to:

```text
/proj-tango-pvc/users/liujun/mengjunjie/kaggle_data/logs/
```

## Notes

- The repository does not include `train.csv`, `test.csv`, model weights, or saved checkpoints.
- The current validation logloss is better than random 3-class logloss (`~1.0986`) but should be treated as a baseline.
- Natural next improvements are longer context, larger models, multi-seed/K-fold ensembling, and probability calibration.
