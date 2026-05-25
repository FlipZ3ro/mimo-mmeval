"""Generic task runner: loads HF dataset, runs MMClient, scores."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from datasets import load_dataset
from PIL import Image

from mmeval.client import MMClient
from mmeval.tasks import Task


@dataclass
class RunResult:
    task: str
    model: str
    n: int
    score: float
    metric: str
    avg_tokens: float
    wall_seconds: float
    per_sample: list[dict] = field(default_factory=list)


def _to_pil(obj) -> Image.Image:
    if isinstance(obj, Image.Image):
        return obj
    if isinstance(obj, dict) and "bytes" in obj:
        import io
        return Image.open(io.BytesIO(obj["bytes"]))
    raise TypeError(f"cannot interpret as PIL image: {type(obj)}")


def run_task(task: Task, *, client: MMClient | None = None,
             limit: int | None = None, workers: int = 4) -> RunResult:
    client = client or MMClient()
    ds = load_dataset(task.dataset, split=task.split)
    if limit:
        ds = ds.select(range(min(limit, len(ds))))

    def _one(i: int, ex: dict) -> dict:
        img = _to_pil(ex[task.image_field])
        q = ex[task.question_field]
        gold = ex[task.answer_field]
        prompt = q if not task.prompt_suffix else f"{q}\n\n{task.prompt_suffix}"
        try:
            r = client.ask(img, prompt)
            pred = r.content
            score = task.scorer(pred, gold)
            return {"i": i, "pred": pred, "gold": gold, "score": score, "tokens": r.usage["total_tokens"]}
        except Exception as e:
            return {"i": i, "pred": "", "gold": gold, "score": 0.0, "tokens": 0, "error": str(e)}

    t0 = time.perf_counter()
    per_sample: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i, dict(row)) for i, row in enumerate(ds)]
        for fut in as_completed(futs):
            per_sample.append(fut.result())
    per_sample.sort(key=lambda x: x["i"])

    n = len(per_sample)
    score = sum(s["score"] for s in per_sample) / max(n, 1)
    avg_tokens = sum(s["tokens"] for s in per_sample) / max(n, 1)
    return RunResult(
        task=task.name, model=client.model, n=n,
        score=round(score, 4), metric=task.metric_name,
        avg_tokens=round(avg_tokens, 1),
        wall_seconds=round(time.perf_counter() - t0, 1),
        per_sample=per_sample,
    )
