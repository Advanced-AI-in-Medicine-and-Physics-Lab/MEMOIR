from __future__ import annotations

from collections.abc import Iterable
from typing import Any, TypeVar

from tqdm.auto import tqdm


T = TypeVar("T")


def progress_bar(
    iterable: Iterable[T],
    *,
    accelerator: Any,
    description: str,
) -> Iterable[T]:
    return tqdm(
        iterable,
        desc=description,
        unit="batch",
        disable=not accelerator.is_main_process,
        dynamic_ncols=True,
        mininterval=5.0,
    )
