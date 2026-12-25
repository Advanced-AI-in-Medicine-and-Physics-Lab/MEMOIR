from __future__ import annotations

from types import SimpleNamespace

import pytest

from memoir.training import progress as progress_module


@pytest.mark.parametrize(
    ("is_main_process", "expected_disable"),
    ((True, False), (False, True)),
)
def test_progress_bar_is_visible_only_on_main_process(
    monkeypatch,
    is_main_process,
    expected_disable,
) -> None:
    calls = {}
    values = [1, 2]

    def fake_tqdm(iterable, **kwargs):
        calls.update(kwargs)
        return iterable

    monkeypatch.setattr(progress_module, "tqdm", fake_tqdm)
    accelerator = SimpleNamespace(is_main_process=is_main_process)

    wrapped = progress_module.progress_bar(
        values,
        accelerator=accelerator,
        description="baseline validation",
    )

    assert list(wrapped) == values
    assert calls == {
        "desc": "baseline validation",
        "unit": "batch",
        "disable": expected_disable,
        "dynamic_ncols": True,
        "mininterval": 5.0,
    }
