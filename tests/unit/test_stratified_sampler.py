"""StratifiedSampler keeps every row of the category that sets the output size."""

from __future__ import annotations

import pytest

from curatorkit.normalizers.sample import StratifiedSampler
from curatorkit.schema import DataSample


def _rows(label: str, n: int) -> list[DataSample]:
    return [
        DataSample(source_uri="x", instruction=f"{label} {i}", metadata={"source_dataset": label})
        for i in range(n)
    ]


@pytest.mark.parametrize("n_small", [21, 29, 42])
def test_binding_category_loses_no_row_to_float_rounding(n_small):
    # n / 0.07 * 0.07 is just below n in floating point for these n.
    sampler = StratifiedSampler(target_distribution={"a": 0.07, "b": 0.93})
    out = sampler.run(_rows("a", n_small) + _rows("b", 1000))
    kept_a = sum(1 for s in out if s.metadata["source_dataset"] == "a")
    assert kept_a == n_small
