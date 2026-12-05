"""With MinHash deduplication, dedup_stats also reports the exact duplicates removed before it."""

from types import SimpleNamespace

from curatorkit.manifest import _extract_dedup_stats


def _sample(*records):
    return SimpleNamespace(
        provenance_chain=[SimpleNamespace(step_name=name, notes=notes) for name, notes in records]
    )


def test_exact_and_minhash_counts_are_both_reported():
    sample = _sample(
        ("ExactDeduplicator", {"exact_duplicates_removed": 2, "surviving_count": 3}),
        (
            "MinHashDeduplicator",
            {"near_duplicates_removed": 1, "surviving_count": 2, "minhash_threshold": 0.85},
        ),
    )

    stats, threshold = _extract_dedup_stats([sample, sample])

    assert stats == {"exact_duplicates_removed": 2, "near_duplicates_removed": 1, "surviving_count": 2}
    assert threshold == 0.85


def test_exact_only_and_no_dedup():
    assert _extract_dedup_stats([_sample(("ExactDeduplicator", {"exact_duplicates_removed": 4}))]) == (
        {"exact_duplicates_removed": 4},
        None,
    )
    assert _extract_dedup_stats([_sample(("TextCleaner", {}))]) == ({}, None)
