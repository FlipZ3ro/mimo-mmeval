# MiMo-MMEval: Open Multimodal Evaluation Harness

> Reproducible evaluation of **Xiaomi MiMo** multimodal models across **DocVQA**, **ChartQA**, **MMMU**, and **MathVista** — with a single CLI, public leaderboards, and full result provenance.

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Open-source vision-language evaluation tooling is a mess: forks of forks, different scoring conventions, no central leaderboard. MiMo-MMEval is a single uniform harness that takes any OpenAI-compatible vision endpoint, runs the canonical eval splits, applies the canonical scoring (exact match / ANLS / GPT-judge), and produces a JSON result you can paste into a paper or a public leaderboard.

## Why MiMo

- **`mimo-v2-omni`** is a true multimodal model: it handles image + text in a single API call.
- Reasoning + multimodal in one call → no fragile RAG-of-OCR stack required.

## Supported benchmarks

| Benchmark   | Modality       | Samples (test) | Scoring                |
|-------------|----------------|----------------|------------------------|
| DocVQA      | doc image + Q  | 5,349          | ANLS                   |
| ChartQA     | chart image + Q| 2,500          | relaxed accuracy       |
| MMMU        | mixed + MCQ    | 11,550         | exact match (MCQ)      |
| MathVista   | math + figure  | 1,000 (testmini)| answer extraction + EM |

## Quick start

```bash
git clone https://github.com/FlipZ3ro/mimo-mmeval
cd mimo-mmeval
pip install -e .
cp .env.example .env  # add MIMO_API_KEY

# 50-sample pilot run
python -m mmeval.cli run --task chartqa --limit 50 --model mimo-v2-omni
```

Output → `results/chartqa-2026-05-23.json`:

```json
{
  "task": "chartqa",
  "model": "mimo-v2-omni",
  "n": 50,
  "score": 0.62,
  "metric": "relaxed_accuracy",
  "avg_tokens": 4720,
  "wall_seconds": 432.1
}
```

## Architecture

```
   HF dataset (DocVQA/ChartQA/MMMU/MathVista)
                 ▼
        ┌──────────────────┐
        │  Runner          │  loads task, batches w/ workers
        └────────┬─────────┘
                 │  {image_b64, question}
                 ▼
        ┌──────────────────┐
        │  mimo-v2-omni    │
        └────────┬─────────┘
                 │  text answer
                 ▼
        ┌──────────────────┐
        │  Scorer          │  ANLS / relaxed acc / EM
        └────────┬─────────┘
                 ▼
         results/<task>-<date>.json
```

## Roadmap

- [x] DocVQA / ChartQA / MMMU / MathVista runners
- [x] ANLS, relaxed-accuracy, EM scorers
- [ ] Chinese eval: MMBench-CN, CMMMU
- [ ] LLM-as-judge for free-form questions
- [ ] Public leaderboard site

## Token economics

| Task        | Avg tokens / sample | Full run     |
|-------------|---------------------|--------------|
| DocVQA      | ~4.5K               | ~24M         |
| ChartQA     | ~4.7K               | ~12M         |
| MMMU        | ~5.2K               | ~60M         |
| MathVista   | ~5.0K               | ~5M          |

A single full-suite pass = ~100M tokens.

## License

MIT — see [LICENSE](LICENSE).
