"""Curator._config_hash decides whether a checkpoint is reused, so it must change with
every setting that changes a run's output and stay put for settings that do not."""

from __future__ import annotations

import asyncio
import json

import pytest

from curatorkit.checkpoint import CheckpointManager
from curatorkit.curator import Curator, CuratorConfig, LLMOverride
from curatorkit.llm.base import BaseLLM, LLMResponse


def _hash(**kw) -> str:
    return Curator(CuratorConfig(dataset="data.jsonl", **kw))._config_hash()


# Settings the old hash ignored; each one changes what a stage produces.
@pytest.mark.parametrize(
    "change",
    [
        {"pii_pseudonymize": True},
        {"pii_score_threshold": 0.9},
        {"pii_entity_types": ["EMAIL_ADDRESS"]},
        {"toxicity_gate": True},
        {"toxicity_classifier_reject_threshold": 0.9},
        {"guard_gate": True},
        {"dedup_ignore_patterns": [r"\d+"]},
        {"clean_transforms": {"strip_html": False}},
        {"schema_required_fields": ["output"]},
        {"max_samples": 5},
        {"llm_temperature": 0.1},
        {"num_questions": 1},
        {"qa_prompt_template": "Ask about {context}"},
        {"hallucination_threshold": 0.5},
        {"generator_llm": LLMOverride(model="other/model")},
        {"generator_llm": {"temperature": 0.2}},
    ],
    ids=lambda c: next(iter(c)),
)
def test_hash_changes_with_output_affecting_setting(change):
    assert _hash(**change) != _hash()


# Settings that only say where files go, how often progress is saved, what the run is
# called, how the export is laid out, how to sign in, or how fast it runs (workers,
# devices, batch sizes, timeouts, retries).
@pytest.mark.parametrize(
    "change",
    [
        {"output_dir": "elsewhere"},
        {"name": "another_run"},
        {"checkpoint_dir": "elsewhere/.ck"},
        {"checkpoint_batch_size": 7},
        {"enable_checkpoint": True},
        {"write_hf_readme": False},
        {"export_formats": ["dpo"]},
        {"output_split": {"train": 0.8, "test": 0.2}},
        {"llm_api_key": "a-credential"},
        {"llm_concurrency": 2},
        {"generation_concurrency": 2},
        {"judge_concurrency": 2},
        {"llm_timeout": 30.0},
        {"llm_max_retries": 7},
        {"embedding_device": "cpu"},
        {"embedding_batch_size": 8},
        {"guard_batch_size": 2},
        {"generator_llm": LLMOverride(api_key="a-credential")},
        {"generator_llm": LLMOverride(concurrency=2, timeout=30.0, max_retries=7)},
    ],
    ids=lambda c: next(iter(c)),
)
def test_hash_ignores_setting_that_does_not_change_output(change):
    assert _hash(**change) == _hash()


def test_hash_is_stable_for_a_preprocessing_function():
    def build():
        def clean(row):
            return row

        return clean

    # Two function objects, so two memory addresses, one name: the hash must not see the address.
    assert _hash(preprocessing_fn=build()) == _hash(preprocessing_fn=build())
    assert _hash(preprocessing_fn=build()) != _hash()


# ── Resuming through Curator ────────────────────────────────────────────────


def _write_rows(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")


def test_resume_after_changing_a_gate_setting_redoes_the_stages(tmp_path):
    # "item 1" and "item 2" are the same row once digits are ignored for dedup.
    _write_rows(
        tmp_path / "in.jsonl",
        [{"instruction": f"describe item {i} in some detail", "output": f"answer {i} " + "word " * 12} for i in range(4)],
    )

    def run(*, checkpoint: bool, **kw):
        cfg = CuratorConfig(
            dataset=str(tmp_path / "in.jsonl"),
            output_dir=str(tmp_path / "out"),
            checkpoint_dir=str(tmp_path / "ckpt"),
            enable_checkpoint=checkpoint,
            min_tokens=1,
            **kw,
        )
        return asyncio.run(Curator(cfg).run_async())

    assert len(run(checkpoint=True).passed) == 4
    resumed = run(checkpoint=True, dedup_ignore_patterns=[r"\d+"])
    fresh = run(checkpoint=False, dedup_ignore_patterns=[r"\d+"])
    assert len(fresh.passed) < 4  # the setting really changes the output
    assert len(resumed.passed) == len(fresh.passed)
    assert not any("restored_from_checkpoint" in v for v in resumed.stage_counts.values())


class _StubLLM(BaseLLM):
    run = "?"

    def _call(self, messages, **kw):
        answer = f"answer from run {_StubLLM.run}"
        return LLMResponse(text=json.dumps([{"question": "a question?", "answer": answer}]), model="stub")

    async def _acall(self, messages, **kw):
        return self._call(messages)


@pytest.mark.parametrize(
    "changed",
    [{"num_questions": 1}, {"max_tokens": 4096}],
    ids=["setting_the_old_hash_ignored", "setting_the_old_hash_covered"],
)
def test_resumed_generation_never_mixes_rows_from_an_older_config(tmp_path, monkeypatch, changed):
    monkeypatch.setattr(
        Curator,
        "_make_backend",
        lambda self, resolved, temperature, max_tokens, *a, **k: _StubLLM(
            model="stub", temperature=temperature, max_tokens=max_tokens
        ),
    )
    _write_rows(
        tmp_path / "in.jsonl",
        [{"instruction": f"document {i} " + "lorem ipsum " * 10, "output": "context " + "lorem " * 20} for i in range(6)],
    )

    def curator(**kw):
        return Curator(
            CuratorConfig(
                dataset=str(tmp_path / "in.jsonl"),
                output_dir=str(tmp_path / "out"),
                checkpoint_dir=str(tmp_path / "ckpt"),
                enable_checkpoint=True,
                checkpoint_batch_size=2,
                min_tokens=1,
                generation_task="qa",
                llm_model="stub/model",
                **kw,
            )
        )

    # Run A stops on its third batch: four stage saves and two batch commits went through.
    save, saves = CheckpointManager._save_manifest, []

    def die_on_seventh_save(self):
        saves.append(1)
        if len(saves) == 7:
            raise RuntimeError("process died")
        save(self)

    _StubLLM.run = "A"
    monkeypatch.setattr(CheckpointManager, "_save_manifest", die_on_seventh_save)
    with pytest.raises(RuntimeError):
        asyncio.run(curator().run_async())
    monkeypatch.setattr(CheckpointManager, "_save_manifest", save)
    assert json.loads((tmp_path / "ckpt" / "manifest.json").read_text())["batch_progress"]

    _StubLLM.run = "B"
    result = asyncio.run(curator(**changed).run_async())
    assert len(result.passed) == 6
    assert {s.output for s in result.passed} == {"answer from run B"}
