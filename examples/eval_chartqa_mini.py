"""End-to-end smoke test: evaluate mimo-v2-omni on 25 ChartQA samples."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

from mmeval.runner import run_task
from mmeval.tasks import TASKS


def main() -> None:
    load_dotenv()
    result = run_task(TASKS["chartqa"], limit=25, workers=4)
    print(f"score={result.score} avg_tokens={result.avg_tokens} wall={result.wall_seconds}s")
    out = Path(__file__).resolve().parent.parent / "results" / "chartqa-25.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result.__dict__, indent=2, default=str), encoding="utf-8")
    print(f"saved -> {out}")


if __name__ == "__main__":
    main()
