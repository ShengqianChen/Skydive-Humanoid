"""Registry of available Unitree H2 + dual Sharpa Wave manipulation tasks."""
from __future__ import annotations

from typing import Type

from .base import BaseDexterousTask
from .pick_place import PickPlaceTask
from .stand_pin import StandPinTask

TASKS: dict[str, Type[BaseDexterousTask]] = {
    StandPinTask.task_id: StandPinTask,
    PickPlaceTask.task_id: PickPlaceTask,
}

DEFAULT_TASK_ID = StandPinTask.task_id


def list_tasks() -> list[dict[str, str]]:
    return [
        {
            "task_id": cls.task_id,
            "task_title": cls.task_title,
            "goal": cls.goal,
        }
        for cls in TASKS.values()
    ]


def create_task(
    task_id: str = DEFAULT_TASK_ID,
    seed: int = 0,
    render_width: int = 480,
    render_height: int = 360,
) -> BaseDexterousTask:
    if task_id not in TASKS:
        raise ValueError(f"Unknown task '{task_id}'. Available: {list(TASKS)}")
    return TASKS[task_id](seed=seed, render_width=render_width, render_height=render_height)
