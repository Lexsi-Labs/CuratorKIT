"""
FidelityGate — verify translated or paraphrased samples preserve source meaning.

Supports both zero-dependency character n-gram F-score (chrF) against a
pre-computed back-translation column or source text, and LLM-based checking
via either back-translation + chrF or direct semantic fidelity judging.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import unicodedata
import warnings
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from typing import Any, Literal

from tqdm import tqdm

from curatorkit.gates._judge import (
    check_on_judge_error,
    judge_error_result,
    warn_judge_errors,
)
from curatorkit.gates._score_parsing import (
    _finite,
    extract_score,
    parse_judge_reply,
    template_mentions_key,
)
from curatorkit.interfaces import BaseGate
from curatorkit.llm.base import BaseLLM
from curatorkit.schema import DataSample, ProvenanceRecord, RejectedSample
from curatorkit.utils.prompt_validation import validate_prompt_template

STEP_VERSION = "1.0.0"

FIDELITY_MODES = ("auto", "chrf", "back_translate", "judge")
_SAMPLE_TEXT_FIELDS = frozenset({"instruction", "input", "output", "chosen", "rejected"})
_PREFERENCE_TYPES = frozenset({"preference", "implicit_preference"})

_DEFAULT_BACK_TRANSLATE_PROMPT = """Translate the following text into {source_language}.
Preserve names, numbers, options, and exact meaning. Output ONLY the translation with no commentary.

Text:
---
{target_text}
---"""

_DEFAULT_JUDGE_PROMPT = """You are an expert bilingual evaluator. Rate how faithfully the candidate text preserves the meaning of the source text.

Source text ({source_language}):
---
{source_text}
---

Candidate text{target_lang_clause}:
---
{target_text}
---

Check for:
1. Semantic equivalence — Are all facts, entities, numbers, answer choices, and intent preserved?
2. Completeness — Were key clauses omitted or hallucinated?
3. Coherence — Is the candidate intelligible rather than garbled or untranslated?

Respond in JSON format ONLY:
{{
  "fidelity_score": 0.XX,
  "verdict": "faithful | partial | unfaithful",
  "notes": "brief explanation"
}}

Score guidelines:
  0.9-1.0 = accurate translation or paraphrase preserving full meaning
  0.7-0.8 = minor wording/register differences, core meaning intact
  0.4-0.6 = partial meaning preserved, notable omissions or distortions
  0.0-0.3 = wrong meaning, hallucinated content, or garbled text

/no_think"""


def chrf_score(
    reference: str,
    hypothesis: str,
    *,
    n_order: int = 6,
    beta: float = 2.0,
) -> float:
    """Compute Popović (2015) character n-gram F-score (chrF) in ``[0.0, 1.0]``.

    Inputs are NFC-normalised and whitespace is stripped before extracting
    character n-grams of orders ``1..n_order`` (capped at
    ``max(len(ref), len(hyp))`` so identical short strings score ``1.0``).
    """
    if isinstance(n_order, bool) or not isinstance(n_order, int) or n_order < 1:
        raise ValueError(f"n_order must be an int >= 1, got {n_order!r}")
    if isinstance(beta, bool) or not isinstance(beta, (int, float)) or not math.isfinite(beta) or beta <= 0.0:
        raise ValueError(f"beta must be a finite number > 0, got {beta!r}")

    ref = "".join(unicodedata.normalize("NFC", reference).split())
    hyp = "".join(unicodedata.normalize("NFC", hypothesis).split())
    if not ref or not hyp:
        return 0.0

    max_order = min(n_order, max(len(ref), len(hyp)))
    prec_sum = 0.0
    rec_sum = 0.0
    for k in range(1, max_order + 1):
        ref_ngrams = Counter(ref[i : i + k] for i in range(max(0, len(ref) - k + 1)))
        hyp_ngrams = Counter(hyp[i : i + k] for i in range(max(0, len(hyp) - k + 1)))
        ref_total = sum(ref_ngrams.values())
        hyp_total = sum(hyp_ngrams.values())
        overlap = sum(min(c, hyp_ngrams[g]) for g, c in ref_ngrams.items())
        prec_sum += overlap / hyp_total if hyp_total else 0.0
        rec_sum += overlap / ref_total if ref_total else 0.0

    avg_p = prec_sum / max_order
    avg_r = rec_sum / max_order
    if avg_p == 0.0 or avg_r == 0.0:
        return 0.0
    beta_sq = beta * beta
    score = ((1.0 + beta_sq) * avg_p * avg_r) / (beta_sq * avg_p + avg_r)
    return min(1.0, max(0.0, score))


def _norm_ws(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _resolve_field_text(sample: DataSample, field_name: str) -> str | None:
    if field_name in _SAMPLE_TEXT_FIELDS:
        raw = getattr(sample, field_name, "")
    else:
        raw = sample.metadata.get(field_name)
    if raw is None:
        return None
    text = str(raw).strip()
    return text or None


class FidelityGate(BaseGate):
    """Filter translated or paraphrased samples for source-meaning fidelity.

    Parameters
    ----------
    threshold : float
        Minimum fidelity score in ``[0.0, 1.0]``. For chrF this is equivalent to
        ``chrF / 100`` (for example ``0.35`` corresponds to chrF 35).
    source_field : str
        ``DataSample`` text field or ``metadata`` key holding the original source text.
    target_field : str
        ``"auto"`` (selects text by ``sample.task_type``) or a specific field /
        ``metadata`` key holding the translated/paraphrased text.
    back_translation_field : str | None
        Optional field / ``metadata`` key holding a pre-computed back-translation.
        When present, chrF compares it against ``source_field`` without any LLM call.
    mode : {"auto", "chrf", "back_translate", "judge"}
        Scoring strategy:
          - ``"chrf"``: character n-gram F-score against ``back_translation_field`` (if
            set) or ``target_field`` directly.
          - ``"back_translate"``: translate ``target_field`` back into
            ``source_language`` via ``llm`` / ``back_translator``, then score with chrF.
          - ``"judge"``: score semantic equivalence directly via an LLM judge.
          - ``"auto"``: ``scorer`` → ``back_translation_field`` → ``back_translator`` →
            ``llm`` (judge) → ``chrf``.
    llm : BaseLLM | None
        LLM backend used by ``"judge"`` and ``"back_translate"`` modes.
    source_language : str
        Name of the source language for LLM prompts.
    target_language : str | None
        Optional name of the target language for judge prompts.
    prompt_template : str | None
        Custom judge prompt (must include ``{source_text}`` and ``{target_text}``, and
        ask for JSON key ``"fidelity_score"``).
    back_translate_prompt_template : str | None
        Custom back-translation prompt (must include ``{target_text}`` and
        ``{source_language}``).
    scorer : Callable[[str, str], float] | None
        Custom ``(source_text, target_text) -> float`` scorer returning ``[0.0, 1.0]``.
    back_translator : Callable[[str], str] | None
        Custom ``(target_text) -> str`` back-translation callable.
    skip_if_no_source : bool
        If True (default), samples without ``source_field`` pass with a ``skipped``
        provenance note; if False, they are rejected as ``fidelity_gate:no_source_text``.
    reject_identical : bool
        If True, reject samples whose NFC/whitespace-normalised target text equals
        their normalised source text (catches copy-throughs and unedited rewordings).
    store_score_in_label : bool
        If True, store the fidelity score in ``sample.label`` when ``sample.label`` is None.
    concurrency : int
        Worker count for sync thread pooling and max concurrent async calls.
    on_judge_error : {"reject", "pass"}
        How to handle LLM/scorer errors or unparseable judge replies.
    """

    def __init__(
        self,
        threshold: float = 0.35,
        *,
        source_field: str = "source_text",
        target_field: str = "auto",
        back_translation_field: str | None = None,
        mode: Literal["auto", "chrf", "back_translate", "judge"] = "auto",
        llm: BaseLLM | None = None,
        source_language: str = "English",
        target_language: str | None = None,
        prompt_template: str | None = None,
        back_translate_prompt_template: str | None = None,
        scorer: Callable[[str, str], float] | None = None,
        back_translator: Callable[[str], str] | None = None,
        skip_if_no_source: bool = True,
        reject_identical: bool = False,
        store_score_in_label: bool = False,
        concurrency: int = 16,
        on_judge_error: str = "reject",
    ) -> None:
        if isinstance(threshold, bool) or not math.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
            raise ValueError(f"threshold must be between 0.0 and 1.0, got {threshold!r}")
        if mode not in FIDELITY_MODES:
            raise ValueError(f"mode must be one of {FIDELITY_MODES}, got {mode!r}")
        if mode == "judge" and llm is None and scorer is None:
            raise ValueError("FidelityGate mode='judge' requires an llm (or custom scorer).")
        if mode == "back_translate" and llm is None and back_translator is None:
            raise ValueError(
                "FidelityGate mode='back_translate' requires an llm or back_translator."
            )

        self.threshold = float(threshold)
        self.source_field = source_field
        self.target_field = target_field
        self.back_translation_field = back_translation_field
        self.mode = mode
        # Only retain llm when a code path can actually invoke it, so provenance
        # step_models() never records an unused judge_model in chrf/scorer modes.
        llm_unused = mode == "chrf" or scorer is not None or (
            mode == "auto" and back_translator is not None
        )
        self.llm: BaseLLM | None = None if llm_unused else llm
        self.source_language = source_language
        self.target_language = target_language
        self.prompt_template = prompt_template or _DEFAULT_JUDGE_PROMPT
        self.back_translate_prompt_template = (
            back_translate_prompt_template or _DEFAULT_BACK_TRANSLATE_PROMPT
        )
        self.scorer = scorer
        self.back_translator = back_translator
        self.skip_if_no_source = skip_if_no_source
        self.reject_identical = reject_identical
        self.store_score_in_label = store_score_in_label
        self.concurrency = max(1, concurrency)
        self.on_judge_error = check_on_judge_error(on_judge_error)

        if prompt_template is not None:
            validate_prompt_template(
                prompt_template,
                ["source_text", "target_text"],
                "fidelity_prompt_template",
            )
            try:
                self._format_judge_prompt("src", "tgt")
            except (KeyError, ValueError, IndexError) as exc:
                raise ValueError(
                    f"Invalid fidelity_prompt_template format string: {exc}. "
                    "Escape literal JSON braces as '{{' and '}}'."
                ) from exc
        if not template_mentions_key(prompt_template, "fidelity_score"):
            warnings.warn(
                "fidelity_prompt_template does not mention 'fidelity_score' — "
                "FidelityGate parses that exact key from the judge's JSON response to "
                "decide pass/fail. Without it, every reply is rejected. Scores come from JSON "
                'only. Add `"fidelity_score": 0.XX` to your template\'s expected output JSON.',
                UserWarning,
                stacklevel=2,
            )

        if back_translate_prompt_template is not None:
            validate_prompt_template(
                back_translate_prompt_template,
                ["target_text", "source_language"],
                "fidelity_back_translate_prompt_template",
            )
            try:
                self._format_back_translate_prompt("tgt")
            except (KeyError, ValueError, IndexError) as exc:
                raise ValueError(
                    f"Invalid fidelity_back_translate_prompt_template format string: {exc}."
                ) from exc

    def _config_hash(self) -> str:
        payload = json.dumps(
            {
                "threshold": self.threshold,
                "source_field": self.source_field,
                "target_field": self.target_field,
                "back_translation_field": self.back_translation_field,
                "mode": self.mode,
                "source_language": self.source_language,
                "target_language": self.target_language,
                "prompt_template_hash": hashlib.sha256(self.prompt_template.encode()).hexdigest()[:16],
                "bt_template_hash": hashlib.sha256(
                    self.back_translate_prompt_template.encode()
                ).hexdigest()[:16],
                "skip_if_no_source": self.skip_if_no_source,
                "reject_identical": self.reject_identical,
                "store_score_in_label": self.store_score_in_label,
                "on_judge_error": self.on_judge_error,
                "llm_model": self.llm.model if self.llm is not None else None,
            },
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode()).hexdigest()[:16]

    def _get_target_text(self, sample: DataSample) -> str | None:
        if self.target_field != "auto":
            return _resolve_field_text(sample, self.target_field)

        task = sample.task_type
        if task == "language_modeling":
            return sample.output.strip() or None
        if task in _PREFERENCE_TYPES:
            parts = [p.strip() for p in (sample.instruction, sample.chosen) if p.strip()]
            return "\n".join(parts) or None
        if task == "grpo":
            parts = [sample.instruction.strip()]
            if sample.responses:
                parts.append(sample.responses[0].strip())
            return "\n".join(p for p in parts if p) or None
        if task == "prompt_only":
            return sample.instruction.strip() or None
        if task == "conversational":
            turns = sample.metadata.get("turns")
            if isinstance(turns, list) and turns:
                turn_texts = [
                    str(t.get("content") or t.get("value") or "").strip()
                    for t in turns
                    if isinstance(t, dict)
                ]
                joined = "\n".join(p for p in turn_texts if p)
                if joined:
                    return joined
        parts = [p.strip() for p in (sample.instruction, sample.output) if p.strip()]
        return "\n".join(parts) or None

    @staticmethod
    def _reject_early(
        sample: DataSample,
        *,
        rejection_reason: str,
        notes: dict[str, Any],
        cfg_hash: str,
        ts: datetime,
    ) -> tuple[None, RejectedSample]:
        rej = RejectedSample(
            **sample.model_dump(),
            rejection_reason=rejection_reason,
            rejecting_step="FidelityGate",
        )
        rej.append_provenance(
            ProvenanceRecord(
                step_name="FidelityGate",
                step_version=STEP_VERSION,
                timestamp=ts,
                config_hash=cfg_hash,
                notes={"passed": False, **notes},
            )
        )
        return None, rej

    def _prepare_sample(
        self, sample: DataSample, cfg_hash: str, ts: datetime
    ) -> tuple[
        str | None,
        str | None,
        str | None,
        tuple[DataSample | None, RejectedSample | None] | None,
    ]:
        """Extract inputs and handle pre-scoring skips/rejects."""
        source_text = _resolve_field_text(sample, self.source_field)
        if source_text is None:
            if self.skip_if_no_source:
                sample.append_provenance(
                    ProvenanceRecord(
                        step_name="FidelityGate",
                        step_version=STEP_VERSION,
                        timestamp=ts,
                        config_hash=cfg_hash,
                        notes={"skipped": True, "reason": "no_source_text"},
                    )
                )
                return None, None, None, (sample, None)
            return None, None, None, self._reject_early(
                sample,
                rejection_reason="fidelity_gate:no_source_text",
                notes={"reason": "no_source_text", "source_field": self.source_field},
                cfg_hash=cfg_hash,
                ts=ts,
            )

        target_text = self._get_target_text(sample)
        if target_text is None:
            return None, None, None, self._reject_early(
                sample,
                rejection_reason="fidelity_gate:empty_target",
                notes={"reason": "empty_target", "target_field": self.target_field},
                cfg_hash=cfg_hash,
                ts=ts,
            )

        if self.reject_identical and _norm_ws(target_text) == _norm_ws(source_text):
            return None, None, None, self._reject_early(
                sample,
                rejection_reason="fidelity_gate:identical_to_source",
                notes={"identical_to_source": True},
                cfg_hash=cfg_hash,
                ts=ts,
            )

        back_tx = (
            _resolve_field_text(sample, self.back_translation_field)
            if self.back_translation_field
            else None
        )
        return source_text, target_text, back_tx, None

    def _resolve_strategy(self, back_tx: str | None) -> str:
        """Choose concrete evaluation strategy for one sample."""
        if self.mode == "chrf":
            if self.back_translation_field and back_tx is None:
                return "missing_back_translation"
            return "back_translation_chrf" if back_tx is not None else "direct_chrf"
        if self.mode == "back_translate":
            return "back_translate"
        if self.mode == "judge":
            return "scorer" if self.scorer is not None else "judge"

        # mode == "auto"
        if self.scorer is not None:
            return "scorer"
        if self.back_translation_field is not None:
            if back_tx is not None:
                return "back_translation_chrf"
            if self.back_translator is not None or self.llm is not None:
                return "back_translate"
            return "missing_back_translation"
        if self.back_translator is not None:
            return "back_translate"
        if self.llm is not None:
            return "judge"
        return "direct_chrf"

    def _missing_back_tx_outcome(
        self, sample: DataSample, cfg_hash: str, ts: datetime
    ) -> tuple[DataSample | None, RejectedSample | None]:
        if self.skip_if_no_source:
            sample.append_provenance(
                ProvenanceRecord(
                    step_name="FidelityGate",
                    step_version=STEP_VERSION,
                    timestamp=ts,
                    config_hash=cfg_hash,
                    notes={"skipped": True, "reason": "no_back_translation"},
                )
            )
            return sample, None
        return self._reject_early(
            sample,
            rejection_reason="fidelity_gate:no_back_translation",
            notes={
                "reason": "no_back_translation",
                "back_translation_field": self.back_translation_field,
            },
            cfg_hash=cfg_hash,
            ts=ts,
        )

    def _apply_score(
        self,
        sample: DataSample,
        score: float,
        details: dict[str, Any],
        cfg_hash: str,
        ts: datetime,
    ) -> tuple[DataSample | None, RejectedSample | None]:
        score = _finite(score)
        if not 0.0 <= score <= 1.0:
            raise ValueError(f"Fidelity score must be between 0.0 and 1.0, got {score!r}")

        passed = score >= self.threshold
        record = ProvenanceRecord(
            step_name="FidelityGate",
            step_version=STEP_VERSION,
            timestamp=ts,
            config_hash=cfg_hash,
            notes={
                "fidelity_score": round(score, 4),
                "threshold": self.threshold,
                "passed": passed,
                **details,
            },
        )
        if passed:
            sample.append_provenance(record)
            if self.store_score_in_label and sample.label is None:
                sample.label = score
            return sample, None

        rej = RejectedSample(
            **sample.model_dump(),
            rejection_reason=f"fidelity_gate_failed:{score:.2f}",
            rejecting_step="FidelityGate",
        )
        rej.append_provenance(record)
        return None, rej

    def _parse_judge_reply(self, reply_text: str) -> tuple[float, dict[str, Any]]:
        text, parsed = parse_judge_reply(reply_text)
        score, _ = extract_score(parsed, text, "fidelity_score")
        details: dict[str, Any] = {"mode": "judge"}
        if isinstance(parsed, dict):
            if "verdict" in parsed:
                details["verdict"] = str(parsed["verdict"])
            if "notes" in parsed:
                details["judge_notes"] = str(parsed["notes"])[:200]
        return score, details

    def _score_chrf_strategy(
        self,
        strategy: str,
        source_text: str,
        target_text: str,
        back_tx: str | None,
    ) -> tuple[float, dict[str, Any]] | None:
        if strategy == "back_translation_chrf":
            assert back_tx is not None
            return chrf_score(source_text, back_tx), {
                "mode": "chrf",
                "back_translation_field": self.back_translation_field,
            }
        if strategy == "direct_chrf":
            return chrf_score(source_text, target_text), {"mode": "chrf"}
        return None

    def _format_judge_prompt(self, source_text: str, target_text: str) -> str:
        target_lang_clause = f" ({self.target_language})" if self.target_language else ""
        return self.prompt_template.format(
            source_text=source_text,
            target_text=target_text,
            source_language=self.source_language,
            target_language=self.target_language or "",
            target_lang_clause=target_lang_clause,
        )

    def _format_back_translate_prompt(self, target_text: str) -> str:
        return self.back_translate_prompt_template.format(
            target_text=target_text,
            source_language=self.source_language,
        )

    def _apply_back_translation(self, source_text: str, bt: str) -> tuple[float, dict[str, Any]]:
        bt = bt.strip()
        if not bt:
            raise ValueError("Back-translator returned empty text")
        score = chrf_score(source_text, bt)
        return score, {"mode": "back_translate", "back_translation": bt[:500]}

    def _run_one(
        self, sample: DataSample, cfg_hash: str, ts: datetime
    ) -> tuple[DataSample | None, RejectedSample | None]:
        source_text, target_text, back_tx, early = self._prepare_sample(sample, cfg_hash, ts)
        if early is not None:
            return early
        assert source_text is not None and target_text is not None

        strategy = self._resolve_strategy(back_tx)
        if strategy == "missing_back_translation":
            return self._missing_back_tx_outcome(sample, cfg_hash, ts)

        try:
            chrf_out = self._score_chrf_strategy(strategy, source_text, target_text, back_tx)
            if chrf_out is not None:
                score, details = chrf_out
            elif strategy == "scorer":
                assert self.scorer is not None
                score = self.scorer(source_text, target_text)
                details = {"mode": "scorer"}
            elif strategy == "back_translate":
                if self.back_translator is not None:
                    bt = self.back_translator(target_text)
                else:
                    assert self.llm is not None
                    resp = self.llm.generate(
                        [{"role": "user", "content": self._format_back_translate_prompt(target_text)}],
                        temperature=self.llm.temperature,
                        max_tokens=self.llm.max_tokens,
                    )
                    bt = resp.text
                score, details = self._apply_back_translation(source_text, bt)
            else:  # judge
                assert self.llm is not None
                resp = self.llm.generate(
                    [{"role": "user", "content": self._format_judge_prompt(source_text, target_text)}],
                    temperature=self.llm.temperature,
                    max_tokens=self.llm.max_tokens,
                )
                score, details = self._parse_judge_reply(resp.text)

            return self._apply_score(sample, score, details, cfg_hash, ts)
        except Exception as exc:
            return judge_error_result(
                sample,
                exc,
                on_judge_error=self.on_judge_error,
                step_name="FidelityGate",
                step_version=STEP_VERSION,
                cfg_hash=cfg_hash,
                ts=ts,
            )

    async def _run_one_async(
        self,
        sample: DataSample,
        cfg_hash: str,
        ts: datetime,
        sem: asyncio.Semaphore,
    ) -> tuple[DataSample | None, RejectedSample | None]:
        source_text, target_text, back_tx, early = self._prepare_sample(sample, cfg_hash, ts)
        if early is not None:
            return early
        assert source_text is not None and target_text is not None

        strategy = self._resolve_strategy(back_tx)
        if strategy == "missing_back_translation":
            return self._missing_back_tx_outcome(sample, cfg_hash, ts)

        try:
            chrf_out = self._score_chrf_strategy(strategy, source_text, target_text, back_tx)
            if chrf_out is not None:
                score, details = chrf_out
            elif strategy == "scorer":
                assert self.scorer is not None
                async with sem:
                    score = await asyncio.to_thread(self.scorer, source_text, target_text)
                details = {"mode": "scorer"}
            elif strategy == "back_translate":
                if self.back_translator is not None:
                    async with sem:
                        bt = await asyncio.to_thread(self.back_translator, target_text)
                else:
                    assert self.llm is not None
                    async with sem:
                        resp = await self.llm.agenerate(
                            [
                                {
                                    "role": "user",
                                    "content": self._format_back_translate_prompt(target_text),
                                }
                            ],
                            temperature=self.llm.temperature,
                            max_tokens=self.llm.max_tokens,
                        )
                    bt = resp.text
                score, details = self._apply_back_translation(source_text, bt)
            else:  # judge
                assert self.llm is not None
                async with sem:
                    resp = await self.llm.agenerate(
                        [
                            {
                                "role": "user",
                                "content": self._format_judge_prompt(source_text, target_text),
                            }
                        ],
                        temperature=self.llm.temperature,
                        max_tokens=self.llm.max_tokens,
                    )
                score, details = self._parse_judge_reply(resp.text)

            return self._apply_score(sample, score, details, cfg_hash, ts)
        except Exception as exc:
            return judge_error_result(
                sample,
                exc,
                on_judge_error=self.on_judge_error,
                step_name="FidelityGate",
                step_version=STEP_VERSION,
                cfg_hash=cfg_hash,
                ts=ts,
            )

    def _uses_io(self) -> bool:
        return self.llm is not None or self.scorer is not None or self.back_translator is not None

    def _warn_if_all_skipped(self, total: int, passed: list[DataSample]) -> None:
        if total == 0 or len(passed) != total:
            return
        skipped = [
            rec.notes.get("reason")
            for s in passed
            if (rec := s.provenance_chain[-1] if s.provenance_chain else None) is not None
            and rec.step_name == "FidelityGate"
            and rec.notes.get("skipped")
        ]
        if len(skipped) == total:
            reasons = sorted({str(r) for r in skipped if r})
            warnings.warn(
                f"FidelityGate: skipped all {total} samples ({', '.join(reasons)}) — "
                f"check source_field={self.source_field!r}"
                + (
                    f" and back_translation_field={self.back_translation_field!r}"
                    if self.back_translation_field
                    else ""
                )
                + ".",
                UserWarning,
                stacklevel=3,
            )

    def _collect_outcomes(
        self,
        total: int,
        results: list[tuple[DataSample | None, RejectedSample | None] | None],
    ) -> tuple[list[DataSample], list[RejectedSample]]:
        passed: list[DataSample] = []
        rejected: list[RejectedSample] = []
        for outcome in results:
            assert outcome is not None
            p, r = outcome
            if p is not None:
                passed.append(p)
            if r is not None:
                rejected.append(r)
        warn_judge_errors("FidelityGate", passed, rejected)
        self._warn_if_all_skipped(total, passed)
        return passed, rejected

    def _io_chunk_size(self, total: int) -> int:
        return min(max(self.concurrency * 4, 128), total)

    @staticmethod
    def _advance_pbar(
        pbar: tqdm[Any],
        passed_sample: DataSample | None,
        n_passed: int,
        n_rejected: int,
    ) -> tuple[int, int]:
        if passed_sample is not None:
            n_passed += 1
        else:
            n_rejected += 1
        pbar.set_postfix(passed=n_passed, rejected=n_rejected)
        pbar.update(1)
        return n_passed, n_rejected

    def _run_io_sync(
        self, samples: list[DataSample], cfg_hash: str, ts: datetime
    ) -> tuple[list[DataSample], list[RejectedSample]]:
        results: list[tuple[DataSample | None, RejectedSample | None] | None] = [None] * len(
            samples
        )
        chunk_size = self._io_chunk_size(len(samples))

        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            with tqdm(
                total=len(samples),
                desc="FidelityGate",
                unit="sample",
                disable=len(samples) <= 1,
            ) as pbar:
                n_passed = n_rejected = 0
                for chunk_start in range(0, len(samples), chunk_size):
                    chunk = samples[chunk_start : chunk_start + chunk_size]
                    futures = {
                        pool.submit(self._run_one, s, cfg_hash, ts): chunk_start + j
                        for j, s in enumerate(chunk)
                    }
                    for future in as_completed(futures):
                        idx = futures[future]
                        p, r = future.result()
                        results[idx] = (p, r)
                        n_passed, n_rejected = self._advance_pbar(pbar, p, n_passed, n_rejected)

        return self._collect_outcomes(len(samples), results)

    def run(self, samples: list[DataSample]) -> tuple[list[DataSample], list[RejectedSample]]:
        """Evaluate fidelity for all samples synchronously using thread pooling for I/O."""
        if not samples:
            return [], []

        cfg_hash = self._config_hash()
        ts = datetime.now(UTC).replace(tzinfo=None)

        if not self._uses_io():
            passed: list[DataSample] = []
            rejected: list[RejectedSample] = []
            for sample in tqdm(
                samples, desc="FidelityGate", unit="sample", disable=len(samples) <= 1
            ):
                p, r = self._run_one(sample, cfg_hash, ts)
                if p is not None:
                    passed.append(p)
                if r is not None:
                    rejected.append(r)
            self._warn_if_all_skipped(len(samples), passed)
            return passed, rejected

        return self._run_io_sync(samples, cfg_hash, ts)

    async def run_async(
        self, samples: list[DataSample]
    ) -> tuple[list[DataSample], list[RejectedSample]]:
        """Evaluate fidelity for all samples asynchronously with bounded-window task dispatch."""
        if not samples:
            return [], []

        if not self._uses_io():
            return self.run(samples)

        cfg_hash = self._config_hash()
        ts = datetime.now(UTC).replace(tzinfo=None)
        sem = asyncio.Semaphore(self.concurrency)
        chunk_size = self._io_chunk_size(len(samples))
        results: list[tuple[DataSample | None, RejectedSample | None] | None] = [None] * len(
            samples
        )

        with tqdm(
            total=len(samples),
            desc="FidelityGate",
            unit="sample",
            disable=len(samples) <= 1,
        ) as pbar:
            n_passed = n_rejected = 0
            for chunk_start in range(0, len(samples), chunk_size):
                chunk = samples[chunk_start : chunk_start + chunk_size]
                pending_map: dict[
                    asyncio.Task[tuple[DataSample | None, RejectedSample | None]], int
                ] = {
                    asyncio.create_task(self._run_one_async(s, cfg_hash, ts, sem)): chunk_start + j
                    for j, s in enumerate(chunk)
                }
                pending: set[asyncio.Task[tuple[DataSample | None, RejectedSample | None]]] = set(
                    pending_map
                )
                try:
                    while pending:
                        done, pending = await asyncio.wait(
                            pending, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done:
                            idx = pending_map.pop(task)
                            p, r = task.result()
                            results[idx] = (p, r)
                            n_passed, n_rejected = self._advance_pbar(pbar, p, n_passed, n_rejected)
                except BaseException:
                    for task in pending:
                        task.cancel()
                    if pending:
                        await asyncio.gather(*pending, return_exceptions=True)
                    raise

        return self._collect_outcomes(len(samples), results)
