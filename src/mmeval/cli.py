"""mmeval CLI: `mmeval run --task chartqa --limit 50`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dotenv import load_dotenv

from mmeval.client import MMClient
from mmeval.runner import run_task
from mmeval.tasks import TASKS


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    p = argparse.ArgumentParser(prog="mmeval")
    sub = p.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run", help="run one task")
    run.add_argument("--task", required=True, choices=list(TASKS))
    run.add_argument("--limit", type=int, default=50)
    run.add_argument("--workers", type=int, default=4)
    run.add_argument("--model", default=None)
    run.add_argument("--out", default=None, help="output JSON path")

    sub.add_parser("list", help="list available tasks")

    args = p.parse_args(argv)
    if args.cmd == "list":
        for name, t in TASKS.items():
            print(f"{name:<12} dataset={t.dataset} metric={t.metric_name}")
        return 0

    task = TASKS[args.task]
    client = MMClient(model=args.model) if args.model else MMClient()
    result = run_task(task, client=client, limit=args.limit, workers=args.workers)

    out_path = Path(args.out) if args.out else Path(f"results/{task.name}-{int(time.time())}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "task": result.task,
        "model": result.model,
        "n": result.n,
        "score": result.score,
        "metric": result.metric,
        "avg_tokens": result.avg_tokens,
        "wall_seconds": result.wall_seconds,
        "per_sample": result.per_sample,
    }, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"{result.task:<10} score={result.score} ({result.metric})  n={result.n}  "
          f"avg_tokens={result.avg_tokens}  wall={result.wall_seconds}s  -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
