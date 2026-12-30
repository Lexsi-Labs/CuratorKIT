"""Resume behaviour of CheckpointManager."""

from __future__ import annotations

import asyncio
import json

import pytest

from curatorkit.checkpoint import CheckpointManager
from curatorkit.generators.base import BaseGenerationTask
from curatorkit.llm.base import LLMResponse
from curatorkit.schema import DataSample, RejectedSample

STAGE = "QAGenerationTask"


def _sample(sample_id: str, **kwargs) -> DataSample:
    return DataSample(id=sample_id, source_uri="test://x", **kwargs)


def _restored_ids(mgr: CheckpointManager) -> list[str]:
    return [s.id for s in mgr.load_batch_results(STAGE)[0]]


def test_batches_resume_in_order(tmp_path):
    mgr = CheckpointManager(tmp_path, "cfg")
    mgr.append_batch(STAGE, [_sample("a")], [], next_start=1)
    mgr.append_batch(STAGE, [_sample("b")], [], next_start=2)

    resumed = CheckpointManager(tmp_path, "cfg")
    assert resumed.get_batch_resume_idx(STAGE) == 2
    assert _restored_ids(resumed) == ["a", "b"]


def test_crash_before_manifest_commit_does_not_duplicate(tmp_path, monkeypatch):
    mgr = CheckpointManager(tmp_path, "cfg")
    mgr.append_batch(STAGE, [_sample("a")], [], next_start=1)

    def crash() -> None:
        raise RuntimeError("process died")

    monkeypatch.setattr(mgr, "_save_manifest", crash)
    with pytest.raises(RuntimeError):
        mgr.append_batch(STAGE, [_sample("b")], [], next_start=2)

    resumed = CheckpointManager(tmp_path, "cfg")
    assert resumed.get_batch_resume_idx(STAGE) == 1
    assert _restored_ids(resumed) == ["a"]

    resumed.append_batch(STAGE, [_sample("b")], [], next_start=2)
    assert _restored_ids(CheckpointManager(tmp_path, "cfg")) == ["a", "b"]


def test_half_written_batch_is_ignored(tmp_path):
    mgr = CheckpointManager(tmp_path, "cfg")
    mgr.append_batch(STAGE, [_sample("a")], [], next_start=1)
    with open(tmp_path / f"{STAGE}_batches.jsonl", "a") as fh:
        fh.write('{"passed": [{"id"')

    resumed = CheckpointManager(tmp_path, "cfg")
    assert _restored_ids(resumed) == ["a"]
    resumed.append_batch(STAGE, [_sample("b")], [], next_start=2)
    assert _restored_ids(CheckpointManager(tmp_path, "cfg")) == ["a", "b"]


def test_config_change_drops_old_batches(tmp_path):
    old = CheckpointManager(tmp_path, "cfg-old")
    old.append_batch(STAGE, [_sample("old")], [], next_start=1)

    new = CheckpointManager(tmp_path, "cfg-new")
    assert new.get_batch_resume_idx(STAGE) == 0
    new.append_batch(STAGE, [_sample("new")], [], next_start=1)

    assert _restored_ids(CheckpointManager(tmp_path, "cfg-new")) == ["new"]


def test_manifest_without_recorded_size_still_resumes(tmp_path):
    mgr = CheckpointManager(tmp_path, "cfg")
    mgr.append_batch(STAGE, [_sample("a")], [], next_start=1)
    manifest_path = tmp_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["batch_progress"][STAGE].pop("bytes", None)
    manifest_path.write_text(json.dumps(manifest))

    resumed = CheckpointManager(tmp_path, "cfg")
    assert _restored_ids(resumed) == ["a"]
    resumed.append_batch(STAGE, [_sample("b")], [], next_start=2)
    assert _restored_ids(CheckpointManager(tmp_path, "cfg")) == ["a", "b"]


def test_stage_can_be_saved_twice_and_keeps_non_ascii(tmp_path):
    mgr = CheckpointManager(tmp_path, "cfg")
    mgr.save_stage("Gate", [_sample("a")])
    mgr.save_stage("Gate", [_sample("b", instruction="\u0928\u092e\u0938\u094d\u0924\u0947")])

    loaded = CheckpointManager(tmp_path, "cfg").load_stage("Gate")
    assert [(s.id, s.instruction) for s in loaded] == [("b", "\u0928\u092e\u0938\u094d\u0924\u0947")]


def _fail_save() -> None:
    raise RuntimeError("process died")


def test_first_batch_interrupted_restores_nothing(tmp_path, monkeypatch):
    mgr = CheckpointManager(tmp_path, "cfg")
    monkeypatch.setattr(mgr, "_save_manifest", _fail_save)
    with pytest.raises(RuntimeError):
        mgr.append_batch(STAGE, [_sample("a")], [], next_start=1)

    resumed = CheckpointManager(tmp_path, "cfg")
    assert resumed.get_batch_resume_idx(STAGE) == 0
    assert _restored_ids(resumed) == []
    resumed.append_batch(STAGE, [_sample("a")], [], next_start=1)
    assert _restored_ids(CheckpointManager(tmp_path, "cfg")) == ["a"]


@pytest.mark.parametrize("committed_before", [0, 1])
def test_retry_on_same_manager_after_failed_save(tmp_path, monkeypatch, committed_before):
    mgr = CheckpointManager(tmp_path, "cfg")
    if committed_before:
        mgr.append_batch(STAGE, [_sample("a")], [], next_start=1)
    with monkeypatch.context() as patch:
        patch.setattr(mgr, "_save_manifest", _fail_save)
        with pytest.raises(RuntimeError):
            mgr.append_batch(STAGE, [_sample("b")], [], next_start=2)

    assert mgr.get_batch_resume_idx(STAGE) == committed_before
    mgr.append_batch(STAGE, [_sample("b")], [], next_start=2)
    assert _restored_ids(mgr) == ["a", "b"][1 - committed_before :]


@pytest.mark.parametrize("damage", ["shortened", "deleted"])
def test_missing_committed_data_raises(tmp_path, damage):
    mgr = CheckpointManager(tmp_path, "cfg")
    mgr.append_batch(STAGE, [_sample("a")], [], next_start=1)
    mgr.append_batch(STAGE, [_sample("b")], [], next_start=2)
    batch_file = tmp_path / f"{STAGE}_batches.jsonl"
    if damage == "shortened":
        batch_file.write_bytes(batch_file.read_bytes().splitlines(keepends=True)[0])
    else:
        batch_file.unlink()

    with pytest.raises(ValueError, match="incomplete"):
        CheckpointManager(tmp_path, "cfg").load_batch_results(STAGE)


def test_rejected_samples_and_finalized_stage(tmp_path):
    mgr = CheckpointManager(tmp_path, "cfg")
    rejected = RejectedSample(
        id="r", source_uri="test://x", rejection_reason="bad", rejecting_step="gate"
    )
    mgr.append_batch(STAGE, [_sample("a")], [rejected], next_start=2)
    passed, restored_rejected = CheckpointManager(tmp_path, "cfg").load_batch_results(STAGE)
    assert [s.id for s in passed] == ["a"]
    assert [s.id for s in restored_rejected] == ["r"]

    mgr.finalize_batch_stage(STAGE, passed)
    done = CheckpointManager(tmp_path, "cfg")
    assert done.is_stage_complete(STAGE)
    assert done.get_batch_resume_idx(STAGE) == 0
    assert done.load_batch_results(STAGE) == ([], [])
    assert [s.id for s in done.load_stage(STAGE)] == ["a"]


class _EchoLLM:
    def config_hash(self) -> str:
        return "echo"

    async def agenerate(self, messages) -> LLMResponse:
        return LLMResponse(text=messages[0]["content"])


class _EchoTask(BaseGenerationTask):
    def _build_messages(self, sample):
        return [{"role": "user", "content": sample.id}]

    def _parse_response(self, sample, response):
        return [_sample(f"gen-{sample.id}")]


def test_generation_task_resumes_without_duplicates(tmp_path, monkeypatch):
    inputs = [_sample(str(i)) for i in range(6)]

    def task(mgr: CheckpointManager) -> _EchoTask:
        gen = _EchoTask(_EchoLLM())
        gen._checkpoint_mgr = mgr
        gen._checkpoint_batch_size = 2
        return gen

    stopped = CheckpointManager(tmp_path, "cfg")
    save, calls = stopped._save_manifest, []

    def die_on_second_save() -> None:
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("process died")
        save()

    monkeypatch.setattr(stopped, "_save_manifest", die_on_second_save)
    with pytest.raises(RuntimeError):
        asyncio.run(task(stopped).run_async(inputs))

    out = asyncio.run(task(CheckpointManager(tmp_path, "cfg")).run_async(inputs))
    assert [s.id for s in out] == [f"gen-{i}" for i in range(6)]
