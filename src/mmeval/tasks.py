"""Task definitions: dataset id, split, question/answer field names, scorer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from mmeval.scorers import anls, exact_match, relaxed_accuracy


@dataclass(frozen=True)
class Task:
    name: str
    dataset: str
    split: str
    image_field: str
    question_field: str
    answer_field: str
    scorer: Callable[[str, str | list[str]], float]
    metric_name: str
    prompt_suffix: str = ""


TASKS: dict[str, Task] = {
    "docvqa": Task(
        name="docvqa",
        dataset="lmms-lab/DocVQA",
        split="validation",
        image_field="image",
        question_field="question",
        answer_field="answers",
        scorer=anls,
        metric_name="ANLS",
        prompt_suffix="Answer with a short string only.",
    ),
    "chartqa": Task(
        name="chartqa",
        dataset="lmms-lab/ChartQA",
        split="test",
        image_field="image",
        question_field="question",
        answer_field="answer",
        scorer=relaxed_accuracy,
        metric_name="relaxed_accuracy",
        prompt_suffix="Answer with a single short string or number.",
    ),
    "mmmu": Task(
        name="mmmu",
        dataset="MMMU/MMMU",
        split="validation",
        image_field="image_1",
        question_field="question",
        answer_field="answer",
        scorer=exact_match,
        metric_name="exact_match",
        prompt_suffix="Choose the best option. Output only the letter (A, B, C, or D).",
    ),
    "mathvista": Task(
        name="mathvista",
        dataset="AI4Math/MathVista",
        split="testmini",
        image_field="decoded_image",
        question_field="question",
        answer_field="answer",
        scorer=exact_match,
        metric_name="exact_match",
        prompt_suffix="Reason step by step, then end with 'Final answer: <answer>'.",
    ),
}
