"""Unit and end-to-end CPU tests for FidelityGate and chrf_score (#58)."""

from __future__ import annotations

import asyncio
import json
import unicodedata
from pathlib import Path

import pytest

from curatorkit.cli import _build_steps as cli_build_steps
from curatorkit.cli import _print_dry_run_plan
from curatorkit.config import PipelineConfig
from curatorkit.curator import Curator, CuratorConfig
from curatorkit.gates.fidelity import FidelityGate, chrf_score
from curatorkit.llm.base import BaseLLM, LLMResponse
from curatorkit.schema import DataSample


class _FakeLLM(BaseLLM):
    """Deterministic fake LLM for judge and back-translation tests."""

    def __init__(self, fn, model: str = "fake/judge") -> None:
        super().__init__(model=model, temperature=0.0, max_tokens=128, max_retries=0)
        self._fn = fn
        self.calls: list[str] = []

    def _call(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
        prompt = messages[-1]["content"]
        self.calls.append(prompt)
        return LLMResponse(text=self._fn(prompt), model=self.model)

    async def _acall(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
        await asyncio.sleep(0.001)
        return self._call(messages, **kwargs)


def _sample(
    instruction: str,
    *,
    output: str = "",
    task_type: str = "prompt_only",
    **metadata,
) -> DataSample:
    return DataSample(
        source_uri="test://probes",
        instruction=instruction,
        output=output,
        task_type=task_type,
        metadata=metadata,
    )


# ── chrF score ────────────────────────────────────────────────────────────────


def test_chrf_score_properties():
    assert chrf_score("a", "a") == pytest.approx(1.0)
    assert chrf_score("abc", "abc") == pytest.approx(1.0)
    assert chrf_score("Hello,   world!", "Hello, world!") == pytest.approx(1.0)
    assert chrf_score("completely", "zzzzzzzzzz") == 0.0
    assert chrf_score("", "nonempty") == 0.0
    assert chrf_score("nonempty", "   ") == 0.0

    close = chrf_score(
        "Which enzyme synthesizes RNA from a DNA template?",
        "Which enzyme makes RNA from a DNA template?",
    )
    far = chrf_score(
        "Which enzyme synthesizes RNA from a DNA template?",
        "What is the capital of France?",
    )
    assert 0.35 < close < 1.0
    assert close > far

    with pytest.raises(ValueError):
        chrf_score("a", "a", n_order=0)
    with pytest.raises(ValueError):
        chrf_score("a", "a", n_order=True)
    with pytest.raises(ValueError):
        chrf_score("a", "a", beta=0.0)
    with pytest.raises(ValueError):
        chrf_score("a", "a", beta=float("nan"))
    with pytest.raises(ValueError):
        chrf_score("a", "a", beta=float("inf"))


def test_chrf_score_multilingual_and_nfc_nfd():
    hi = "डीएनए टेम्पलेट से आरएनए कौन सा एंजाइम संश्लेषित करता है?"
    ar = "أي إنزيم يصنع الحمض النووي الريبي من قالب الحمض النووي؟"
    es_nfc = "¿Cuál es la temperatura óptima de crecimiento?"
    es_nfd = unicodedata.normalize("NFD", es_nfc)

    assert chrf_score(hi, hi) == pytest.approx(1.0)
    assert chrf_score(ar, ar) == pytest.approx(1.0)
    assert chrf_score(es_nfc, es_nfd) == pytest.approx(1.0)
    assert chrf_score(hi, "एक अलग प्रश्न जो असंबंधित है।") < 0.35


# ── Construction & validation ─────────────────────────────────────────────────


def test_fidelity_gate_validation_errors_and_warnings():
    with pytest.raises(ValueError, match="threshold"):
        FidelityGate(threshold=1.5)
    with pytest.raises(ValueError, match="mode"):
        FidelityGate(mode="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="requires an llm"):
        FidelityGate(mode="judge")
    with pytest.raises(ValueError, match="requires an llm or back_translator"):
        FidelityGate(mode="back_translate")
    with pytest.raises(ValueError, match="on_judge_error"):
        FidelityGate(on_judge_error="ignore")
    with pytest.raises(ValueError, match="fidelity_prompt_template"):
        FidelityGate(
            llm=_FakeLLM(lambda _: "{}"),
            prompt_template='{{"fidelity_score": 1.0}}',
        )
    with pytest.raises(ValueError, match="Invalid fidelity_prompt_template"):
        FidelityGate(
            llm=_FakeLLM(lambda _: "{}"),
            prompt_template='Compare {source_text} and {target_text}. Return {"fidelity_score": 0.9}',
        )
    with pytest.raises(ValueError, match="Invalid fidelity_prompt_template"):
        FidelityGate(
            llm=_FakeLLM(lambda _: "{}"),
            prompt_template='{source_text} {target_text} {unknown_var} "fidelity_score"',
        )
    with pytest.raises(ValueError, match="fidelity_back_translate_prompt_template"):
        FidelityGate(
            llm=_FakeLLM(lambda _: "ok"),
            mode="back_translate",
            back_translate_prompt_template="Translate: {target_text}",
        )
    with pytest.raises(ValueError, match="Invalid fidelity_back_translate_prompt_template"):
        FidelityGate(
            llm=_FakeLLM(lambda _: "ok"),
            mode="back_translate",
            back_translate_prompt_template="Translate {target_text} to {source_language} {extra}",
        )
    with pytest.warns(UserWarning, match="fidelity_score"):
        FidelityGate(
            llm=_FakeLLM(lambda _: "{}"),
            prompt_template="Compare {source_text} and {target_text}",
        )


def test_lazy_top_level_import():
    from curatorkit import FidelityGate as TopLevelGate

    assert TopLevelGate is FidelityGate


# ── Zero-LLM chrF & back_translation_field ────────────────────────────────────


def test_back_translation_field_chrf_filters_and_records_provenance():
    good = _sample(
        "¿Cuál es la temperatura óptima de crecimiento de E. coli?",
        source_question="What is the optimal growth temperature of E. coli?",
        back_translation="What is the optimal growth temperature for E. coli?",
    )
    garbled = _sample(
        "texto sin sentido xyz",
        source_question="What is the optimal growth temperature of E. coli?",
        back_translation="Buy fresh apples at the market today",
    )
    gate = FidelityGate(
        threshold=0.35,
        source_field="source_question",
        back_translation_field="back_translation",
        store_score_in_label=True,
    )
    passed, rejected = gate.run([good, garbled])

    assert [s.id for s in passed] == [good.id]
    assert [r.id for r in rejected] == [garbled.id]
    assert passed[0].label is not None and passed[0].label >= 0.35
    assert rejected[0].rejecting_step == "FidelityGate"
    assert rejected[0].rejection_reason.startswith("fidelity_gate_failed:")
    rec = passed[0].provenance_chain[-1]
    assert rec.step_name == "FidelityGate"
    assert rec.notes["mode"] == "chrf"
    assert rec.notes["back_translation_field"] == "back_translation"
    assert rec.notes["passed"] is True


def test_missing_source_and_missing_back_translation_handling():
    no_src = _sample("Hola mundo")
    no_bt = _sample("नमस्ते दुनिया", source_text="Hello world")

    gate_skip = FidelityGate(
        source_field="source_text",
        back_translation_field="back_translation",
        skip_if_no_source=True,
    )
    with pytest.warns(UserWarning, match="skipped all 2 samples"):
        passed, rejected = gate_skip.run([no_src, no_bt])
    assert len(passed) == 2 and not rejected
    assert passed[0].provenance_chain[-1].notes["reason"] == "no_source_text"
    assert passed[1].provenance_chain[-1].notes["reason"] == "no_back_translation"

    gate_strict = FidelityGate(
        source_field="source_text",
        back_translation_field="back_translation",
        skip_if_no_source=False,
    )
    passed, rejected = gate_strict.run([no_src, no_bt])
    assert not passed
    assert [r.rejection_reason for r in rejected] == [
        "fidelity_gate:no_source_text",
        "fidelity_gate:no_back_translation",
    ]
    assert all(
        r.provenance_chain and r.provenance_chain[-1].step_name == "FidelityGate"
        for r in rejected
    )


def test_direct_chrf_and_reject_identical_for_rewordings():
    copied = _sample(
        "Which enzyme synthesizes RNA from DNA?",
        source_text="Which enzyme synthesizes RNA from DNA?",
    )
    reworded = _sample(
        "Which enzyme creates RNA using a DNA template?",
        source_text="Which enzyme synthesizes RNA from DNA?",
    )
    drifted = _sample(
        "How many planets orbit the sun?",
        source_text="Which enzyme synthesizes RNA from DNA?",
    )
    gate = FidelityGate(
        threshold=0.35,
        source_field="source_text",
        mode="chrf",
        reject_identical=True,
    )
    passed, rejected = gate.run([copied, reworded, drifted])
    assert [s.id for s in passed] == [reworded.id]
    assert [r.rejection_reason for r in rejected] == [
        "fidelity_gate:identical_to_source",
        rejected[1].rejection_reason,
    ]
    assert rejected[1].rejection_reason.startswith("fidelity_gate_failed:")


def test_auto_target_field_across_task_types():
    samples = [
        DataSample(
            source_uri="t://",
            instruction="Q_es",
            output="A_es",
            task_type="instruction_following",
            metadata={"src": "Q_en\nA_en", "bt": "Q_en\nA_en"},
        ),
        DataSample(
            source_uri="t://",
            instruction="Prompt_es",
            chosen="Chosen_es",
            rejected="Rej_es",
            task_type="preference",
            metadata={"src": "Prompt_en\nChosen_en", "bt": "Prompt_en\nChosen_en"},
        ),
        DataSample(
            source_uri="t://",
            output="Body_es",
            task_type="language_modeling",
            metadata={"src": "Body_en", "bt": "Body_en"},
        ),
    ]
    gate = FidelityGate(threshold=0.9, source_field="src", back_translation_field="bt")
    passed, rejected = gate.run(samples)
    assert len(passed) == 3 and not rejected


# ── LLM back-translation, judge, custom scorer, async parity ──────────────────


def test_back_translate_mode_with_llm_and_callable():
    def fake_bt(prompt: str) -> str:
        if "GOOD_TX" in prompt:
            return "What is the melting point of iron?"
        return "Unrelated gibberish output"

    s_good = _sample("GOOD_TX", source_text="What is the melting point of iron?")
    s_bad = _sample("BAD_TX", source_text="What is the melting point of iron?")

    llm_gate = FidelityGate(
        threshold=0.5,
        source_field="source_text",
        mode="back_translate",
        llm=_FakeLLM(fake_bt),
    )
    passed, rejected = llm_gate.run([s_good, s_bad])
    assert [s.id for s in passed] == [s_good.id]
    assert [r.id for r in rejected] == [s_bad.id]
    assert passed[0].provenance_chain[-1].notes["back_translation"] == "What is the melting point of iron?"

    fn_gate = FidelityGate(
        threshold=0.5,
        source_field="source_text",
        mode="back_translate",
        back_translator=lambda text: "What is the melting point of iron?" if "GOOD" in text else "nope",
    )
    p2, r2 = fn_gate.run([_sample("GOOD", source_text="What is the melting point of iron?"), _sample("BAD", source_text="What is the melting point of iron?")])
    assert len(p2) == 1 and len(r2) == 1


def test_judge_mode_sync_async_and_fail_closed_error_handling():
    def judge_reply(prompt: str) -> str:
        if "FAITHFUL" in prompt:
            return '```json\n{"fidelity_score": 0.92, "verdict": "faithful", "notes": "exact"}\n```'
        if "DRIFT" in prompt:
            return '{"fidelity_score": 0.25, "verdict": "unfaithful", "notes": "wrong entity"}'
        return "not json at all"

    samples = [
        _sample("FAITHFUL", source_text="src1"),
        _sample("DRIFT", source_text="src2"),
        _sample("BROKEN", source_text="src3"),
    ]
    llm = _FakeLLM(judge_reply)
    gate = FidelityGate(
        threshold=0.7,
        source_field="source_text",
        mode="judge",
        llm=llm,
        concurrency=2,
        on_judge_error="reject",
    )
    with pytest.warns(UserWarning, match="judge failed on 1/3"):
        passed, rejected = gate.run(samples)

    assert [s.instruction for s in passed] == ["FAITHFUL"]
    assert [r.instruction for r in rejected] == ["DRIFT", "BROKEN"]
    assert rejected[0].rejection_reason == "fidelity_gate_failed:0.25"
    assert rejected[1].rejection_reason == "judge_error:JudgeParseError"

    # Async execution preserves exact order and honours on_judge_error="pass"
    async_gate = FidelityGate(
        threshold=0.7,
        source_field="source_text",
        mode="judge",
        llm=_FakeLLM(judge_reply),
        concurrency=3,
        on_judge_error="pass",
    )
    with pytest.warns(UserWarning, match="judge failed on 1/3"):
        p_async, r_async = asyncio.run(async_gate.run_async(samples))
    assert [s.instruction for s in p_async] == ["FAITHFUL", "BROKEN"]
    assert [r.instruction for r in r_async] == ["DRIFT"]
    assert p_async[1].provenance_chain[-1].notes["passed_on_error"] is True


def test_custom_scorer_and_out_of_range_error():
    gate = FidelityGate(
        threshold=0.8,
        source_field="source_text",
        scorer=lambda src, tgt: 0.9 if "ok" in tgt else 1.5,
    )
    with pytest.warns(UserWarning, match="judge failed on 1/2"):
        passed, rejected = gate.run(
            [_sample("ok", source_text="s"), _sample("bad", source_text="s")]
        )
    assert len(passed) == 1
    assert rejected[0].rejection_reason == "judge_error:ValueError"


# ── End-to-end Curator, manifest stage_counts, and YAML/CLI wiring ────────────


def test_curator_end_to_end_records_stage_counts_even_when_zero_rejected(tmp_path: Path):
    data_path = tmp_path / "probes.jsonl"
    rows = [
        {
            "prompt": "¿Cuál es la enzima que sintetiza ARN a partir de ADN?",
            "source_question": "Which enzyme synthesizes RNA from DNA?",
            "back_translation": "Which enzyme synthesizes RNA from DNA?",
        },
        {
            "prompt": "¿Qué organismo causa el carbunco?",
            "source_question": "Which organism causes anthrax?",
            "back_translation": "Which organism causes anthrax?",
        },
    ]
    data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_all_pass = tmp_path / "out_pass"
    res = Curator(
        CuratorConfig(
            dataset=str(data_path),
            output_dir=out_all_pass,
            min_tokens=3,
            fidelity_threshold=0.35,
            fidelity_source_field="source_question",
            fidelity_back_translation_field="back_translation",
        )
    ).run()

    assert len(res.passed) == 2 and not res.rejected
    manifest = json.loads((out_all_pass / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage_counts"]["FidelityGate"] == {
        "input_count": 2,
        "output_count": 2,
        "probe_recovered": 0,
        "rejected_count": 0,
    }


def test_curator_rejects_unfaithful_translation_into_rejected_sidecar(tmp_path: Path):
    data_path = tmp_path / "probes.jsonl"
    rows = [
        {
            "prompt": "¿Cuál es la enzima que sintetiza ARN a partir de ADN?",
            "source_question": "Which enzyme synthesizes RNA from DNA?",
            "back_translation": "Which enzyme synthesizes RNA from DNA?",
        },
        {
            "prompt": "Una traducción completamente equivocada sobre clima",
            "source_question": "Which enzyme synthesizes RNA from DNA?",
            "back_translation": "The weather today is sunny and warm in Lisbon",
        },
    ]
    data_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_mixed"
    res = Curator(
        CuratorConfig(
            dataset=str(data_path),
            output_dir=out_dir,
            min_tokens=3,
            fidelity_threshold=0.35,
            fidelity_source_field="source_question",
            fidelity_back_translation_field="back_translation",
        )
    ).run()

    assert len(res.passed) == 1 and len(res.rejected) == 1
    manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stage_counts"]["FidelityGate"]["rejected_count"] == 1
    rejected_lines = [
        json.loads(line)
        for line in (out_dir / "rejected.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert rejected_lines[0]["rejecting_step"] == "FidelityGate"
    assert rejected_lines[0]["rejection_reason"].startswith("fidelity_gate_failed:")


def test_curator_judge_mode_requires_model_when_none_configured(tmp_path: Path):
    data_path = tmp_path / "probes.jsonl"
    data_path.write_text('{"prompt": "hi", "source_text": "hello"}\n', encoding="utf-8")
    curator = Curator(
        CuratorConfig(
            dataset=str(data_path),
            output_dir=tmp_path / "out",
            fidelity_threshold=0.7,
            fidelity_mode="judge",
        )
    )
    with pytest.raises(ValueError, match="requires an llm"):
        curator._build_steps()


def test_yaml_and_cli_build_fidelity_gate(tmp_path: Path, capsys):
    yaml_chrf = tmp_path / "chrf.yaml"
    yaml_chrf.write_text(
        """
name: fidelity_chrf_test
readers:
  - type: jsonl
    path: data.jsonl
gates:
  - type: fidelity
    fidelity_threshold: 0.4
    fidelity_source_field: source_q
    fidelity_back_translation_field: bt
    fidelity_reject_identical: true
exporters:
  - type: corpus
""".strip()
        + "\n",
        encoding="utf-8",
    )
    cfg = PipelineConfig.from_yaml(yaml_chrf)
    steps, _ = cli_build_steps(cfg, verbose=False)
    fid = next(s for s in steps if isinstance(s, FidelityGate))
    assert fid.threshold == 0.4
    assert fid.source_field == "source_q"
    assert fid.back_translation_field == "bt"
    assert fid.reject_identical is True
    assert fid.llm is None

    _print_dry_run_plan(cfg, tmp_path / "out")
    assert "Gate: fidelity" in capsys.readouterr().out

    # Judge mode YAML picks up fidelity_llm_model (even alongside fidelity_llm without model)
    yaml_judge = tmp_path / "judge.yaml"
    yaml_judge.write_text(
        """
name: fidelity_judge_test
llm:
  model: ollama/qwen2.5:3b
readers:
  - type: jsonl
    path: data.jsonl
gates:
  - type: fidelity
    fidelity_threshold: 0.75
    fidelity_mode: back_translate
    fidelity_source_language: English
    fidelity_llm_model: ollama/qwen2.5:7b
    fidelity_llm:
      temperature: 0.2
exporters:
  - type: corpus
""".strip()
        + "\n",
        encoding="utf-8",
    )
    cfg_j = PipelineConfig.from_yaml(yaml_judge)
    steps_j, _ = cli_build_steps(cfg_j, verbose=False)
    fid_j = next(s for s in steps_j if isinstance(s, FidelityGate))
    assert fid_j.mode == "back_translate"
    assert fid_j.llm is not None and fid_j.llm.model == "qwen2.5:7b"
    assert fid_j.llm.temperature == 0.2

    # Step_models provenance does not record an unused judge_model in chrf mode
    from curatorkit.manifest import step_models

    chrf_with_unused_llm = FidelityGate(
        mode="chrf",
        llm=_FakeLLM(lambda _: "{}"),
        source_field="source_text",
    )
    assert step_models([chrf_with_unused_llm])["judge_model"] is None

    # CuratorConfig validates fidelity_mode and fidelity_threshold eagerly
    dummy_ds = str(tmp_path / "data.jsonl")
    with pytest.raises(ValueError, match="fidelity_mode"):
        CuratorConfig(dataset=dummy_ds, fidelity_mode="bogus")
    with pytest.raises(ValueError, match="fidelity_threshold"):
        CuratorConfig(dataset=dummy_ds, fidelity_threshold=1.5)

    # Pre-generation placement when generation_task is set with metadata source_field
    gen_curator = Curator(
        CuratorConfig(
            dataset=dummy_ds,
            output_dir=tmp_path / "out_gen",
            llm_model="ollama/qwen2.5:3b",
            generation_task="qa",
            fidelity_threshold=0.35,
            fidelity_source_field="source_question",
            fidelity_back_translation_field="back_translation",
        )
    )
    gen_steps = gen_curator._build_steps()
    step_names = [type(s).__name__ for s in gen_steps]
    assert step_names.index("FidelityGate") < step_names.index("QAGenerationTask")

    # Duplicate DataSample object references in one batch do not collide
    dup = _sample("a paraphrase", source_text="a paraphrase text")
    p_dup, r_dup = FidelityGate(
        threshold=0.2, source_field="source_text", scorer=lambda s, t: 0.9
    ).run([dup, dup])
    assert len(p_dup) == 2 and not r_dup


async def test_run_async_chunks_tasks_preserves_order_and_bounds_memory():
    import tracemalloc

    # 1. Active tasks per chunk stay capped at max(concurrency * 4, 128) and preserve order.
    in_flight = 0
    max_in_flight = 0

    class _SlowOrderedLLM(BaseLLM):
        def __init__(self) -> None:
            super().__init__(model="fake/order", temperature=0.0, max_tokens=64, max_retries=0)

        def _call(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
            return LLMResponse(text='{"fidelity_score": 0.9, "notes": "ok"}', model=self.model)

        async def _acall(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                content = messages[-1]["content"]
                await asyncio.sleep(0.002 if "item-0" in content or "item-2" in content else 0.0)
                return self._call(messages, **kwargs)
            finally:
                in_flight -= 1

    gate_io = FidelityGate(
        mode="judge",
        llm=_SlowOrderedLLM(),
        threshold=0.5,
        source_field="source_text",
        concurrency=2,
    )
    samples = [_sample(f"item-{i}", source_text=f"src-{i}") for i in range(300)]

    orig_run_one = gate_io._run_one_async
    live_coroutines = 0
    max_live_coroutines = 0

    async def tracked_run_one(*args, **kwargs):
        nonlocal live_coroutines, max_live_coroutines
        live_coroutines += 1
        max_live_coroutines = max(max_live_coroutines, live_coroutines)
        try:
            return await orig_run_one(*args, **kwargs)
        finally:
            live_coroutines -= 1

    gate_io._run_one_async = tracked_run_one  # type: ignore[method-assign]
    passed, rejected = await gate_io.run_async(samples)
    assert not rejected
    assert [s.instruction for s in passed] == [f"item-{i}" for i in range(300)]
    assert max_live_coroutines <= max(gate_io.concurrency * 4, 128)
    assert max_in_flight <= gate_io.concurrency

    # 2. Cancelling run_async mid-chunk cancels in-flight chunk tasks cleanly.
    entered = asyncio.Event()
    cancelled_tasks = 0

    class _BlockingLLM(BaseLLM):
        def __init__(self) -> None:
            super().__init__(model="fake/block", temperature=0.0, max_tokens=64, max_retries=0)

        def _call(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
            return LLMResponse(text='{"fidelity_score": 0.9}', model=self.model)

        async def _acall(self, messages: list[dict[str, str]], **kwargs) -> LLMResponse:
            nonlocal cancelled_tasks
            entered.set()
            try:
                await asyncio.sleep(10)
                return self._call(messages, **kwargs)
            except asyncio.CancelledError:
                cancelled_tasks += 1
                raise

    gate_cancel = FidelityGate(
        mode="judge",
        llm=_BlockingLLM(),
        threshold=0.5,
        source_field="source_text",
        concurrency=3,
    )
    run_task = asyncio.create_task(
        gate_cancel.run_async([_sample(f"c-{i}", source_text="src") for i in range(6)])
    )
    await entered.wait()
    run_task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run_task
    assert cancelled_tasks >= 1

    # 3. Peak transient memory above live output storage stays small across chunks.
    base = _sample("a paraphrase", source_text="a paraphrase text")
    many_samples = [base] * 1500
    gate_mem = FidelityGate(
        threshold=0.2,
        source_field="source_text",
        scorer=lambda s, t: 0.9,
        concurrency=2,
    )
    tracemalloc.start()
    try:
        p_many, r_many = await gate_mem.run_async(many_samples)
        cur_bytes, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert len(p_many) == 1500 and not r_many
    assert (peak_bytes - cur_bytes) < 2 * 1024 * 1024


