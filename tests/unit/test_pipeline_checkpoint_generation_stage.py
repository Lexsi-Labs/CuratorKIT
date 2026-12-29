"""A generator with its own run_async (here GRPORolloutTask) is saved as a finished stage.

Only the base generation loop called finalize_batch_stage, so a resumed run called the
LLM again for every sample of GRPO, evol, multiturn, preference and adversarial tasks.
"""

from __future__ import annotations

import asyncio

from curatorkit.checkpoint import CheckpointManager
from curatorkit.generators.grpo_rollout import GRPORolloutTask
from curatorkit.interfaces import BaseReader
from curatorkit.llm.base import BaseLLM, LLMResponse
from curatorkit.pipeline import Pipeline
from curatorkit.schema import DataSample


class _Reader(BaseReader):
    def read(self):
        rows = [
            DataSample(source_uri="t://", instruction=f"q{i}", task_type="instruction_following")
            for i in range(3)
        ]
        return rows, []


class _CountingLLM(BaseLLM):
    calls = 0

    def _call(self, messages, **kw):
        type(self).calls += 1
        return LLMResponse(text="an answer", model="fake")

    async def _acall(self, messages, **kw):
        return self._call(messages, **kw)


def _run(tmp_path):
    ckpt = CheckpointManager(tmp_path, "cfg")
    llm = _CountingLLM(model="fake", temperature=0.7, max_tokens=50)
    task = GRPORolloutTask(llm=llm, num_responses=2, score_responses=False)
    return asyncio.run(Pipeline([_Reader(), task], checkpoint_mgr=ckpt).run_async()), ckpt


def test_resume_does_not_call_the_llm_again(tmp_path):
    _CountingLLM.calls = 0
    first, ckpt = _run(tmp_path)
    assert len(first.passed) == 3
    assert ckpt.is_stage_complete("GRPORolloutTask")
    calls_after_first = _CountingLLM.calls
    assert calls_after_first > 0

    second, _ = _run(tmp_path)
    assert len(second.passed) == 3
    assert _CountingLLM.calls == calls_after_first
