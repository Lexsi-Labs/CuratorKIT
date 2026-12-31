# Quality Filtering

Quality gates run after generation (or after cleaning, for non-generation pipelines). Each gate produces `(passed, rejected)` — rejected samples are never silently dropped; they become `RejectedSample` objects with a structured `rejection_reason` string and land in `rejected.jsonl`.

Gates are optional and additive. Configure any combination. The execution order is fixed:

```
[Generation] → HallucinationGate → RewardGate → FidelityGate → DiversityGate → [Exporters]
```
*(When `generation_task` is set and `fidelity_source_field != "input"`, `FidelityGate` runs before generation on the seed dataset so metadata-backed source columns are checked before generation.)*

---

## SchemaGate

Runs by default, immediately after all readers. Disable with `schema_gate=False`.

Validates field presence, token length, and encoding for each `task_type`:

| task_type | Required fields |
|-----------|----------------|
| `preference`, `implicit_preference` | `chosen` + `rejected` |
| `grpo` | `instruction` + `responses` (non-empty list) |
| `language_modeling` | `output` |
| `prompt_only` | `instruction` |
| `source_chunk` | `input` |
| Default (SFT) | `instruction` + `output` |

```python
CuratorConfig(
    min_tokens    = 10,
    max_tokens    = 2048,
    use_tiktoken  = False,   # True for tiktoken cl100k token counts
    schema_gate   = True,
)
```

**Rejection reasons:** `missing_field:{field}`, `below_min_tokens:{n}`, `above_max_tokens:{n}`, `encoding_error:null_byte_in_{field}`

---

## HallucinationGate

Verifies that each generated answer is grounded in its source text using an LLM judge (CheckEval-style). Only fires when `hallucination_threshold` is set.

```python
CuratorConfig(
    hallucination_threshold = 0.7,    # None = gate off
    judge_llm_model         = "openai/gpt-4o",   # recommended: different from generator
)
```

**What it checks:** The judge receives `source_text` (from `sample.input`) and `answer` (from `sample.output` or `sample.chosen`) and scores grounding 0.0–1.0.

**Key behaviour:**
- Samples with no `input` (no source context) pass through silently by default. To reject them instead, use `skip_if_no_context: false` in the YAML gate config or construct `HallucinationGate(skip_if_no_context=False)` directly — this parameter is not exposed in `CuratorConfig`.
- The judge always sees the exact source chunk that generated the sample — not a retrieved approximation.

**Rejection reason:** `hallucination_contract_failed:{score:.2f}`

**Same-model warning:** If `judge_llm_model` is the same model as `llm_model`, the judge scores its own outputs leniently. Use a different model for the judge whenever possible.

**Per-gate sampling params:** `hallucination_llm`/`reward_llm`/`toxicity_llm` accept the same
dict-of-fields as `judge_llm` — set a gate-specific `temperature`/`max_tokens`/`concurrency` etc.
without touching the shared judge bucket:

```python
CuratorConfig(
    hallucination_threshold = 0.7,
    judge_llm_model         = "openai/gpt-4o",
    hallucination_llm       = {"temperature": 0.0, "max_tokens": 300},  # gate-specific override
)
```

See [Per-role LLM overrides](../reference/configuration.md#per-role-llm-overrides-llmoverride) for
the full field list and cascade order.

---

## RewardGate

Scores response quality across configurable dimensions using an LLM judge (UltraFeedback rubric). Only fires when `reward_threshold` is set.

```python
CuratorConfig(
    reward_threshold   = 0.7,     # None = gate off
    reward_dimensions  = ["helpfulness", "honesty", "instruction_following", "depth"],
    judge_llm_model    = "openai/gpt-4o",
)
```

**Available dimensions** (all built-in, no custom strings):

| Dimension | What it penalises |
|-----------|------------------|
| `helpfulness` | Unhelpful, irrelevant responses |
| `honesty` | False or misleading claims |
| `instruction_following` | Not addressing what was asked |
| `truthfulness` | Factual errors |
| `depth` | Shallow, vague answers lacking specifics |
| `creativity` | Formulaic, uncreative responses |
| `coherence` | Poor structure, hard to follow |

The `overall_score` is the mean of all dimension scores. Samples where `overall_score < threshold` are rejected.

**Custom rubrics:** If the built-in dimensions don't fit your domain, use `reward_prompt_template` to write any rubric you want. See [Customisation](customisation.md).

**Rejection reason:** `below_reward_threshold:{score:.2f}`

### Dual-scoring for DPO preference pairs

When the sample has both `chosen` and `rejected` fields, RewardGate scores both:

```
chosen_score  >= threshold  → chosen is good enough
rejected_score < threshold  → rejected is noticeably worse

Both conditions must hold to pass.
```

| Failure | Rejection reason | Meaning |
|---------|-----------------|---------|
| `chosen_score < threshold` | `dpo_pair_failed:chosen_below_threshold:{score}` | Chosen response too weak |
| `rejected_score >= threshold` | `dpo_pair_failed:rejected_above_threshold:{score}` | Rejected response too good — insufficient quality contrast |

`rejected_above_threshold` is a **generation problem**, not a gate problem. The probe cannot recover it (it exits immediately with 0 LLM calls). Fix it by: raising `reward_threshold`, adding `"depth"` to `reward_dimensions`, using `preference_mode="two_pass"`, or using a different judge model.

---

## FidelityGate

Verifies that translated or paraphrased samples preserve the meaning of a source column (`metadata[source_field]` or a `DataSample` text field). Only runs when `fidelity_threshold` is set.

Two zero-LLM paths and two LLM paths are supported via `fidelity_mode`:

- **`"chrf"` (zero dependencies):** computes character n-gram F-score (chrF in `0.0–1.0`, e.g. `0.35` = chrF 35) against `fidelity_back_translation_field` when set, or directly against the target text for same-language paraphrases. Set `fidelity_reject_identical=True` to reject verbatim copy-throughs.
- **`"back_translate"`:** asks an LLM (or `back_translator=` callable) to translate the candidate back into `fidelity_source_language`, then scores chrF against the source column.
- **`"judge"`:** asks a bilingual LLM judge to rate semantic equivalence (`"fidelity_score"` in `0.0–1.0`).
- **`"auto"` (default):** when configuring `FidelityGate(...)` directly in Python, selects `scorer=` → `fidelity_back_translation_field` (chrF) → `back_translator=` → `llm` (`"judge"`) → direct chrF. (`scorer=` and `back_translator=` are `FidelityGate(...)` constructor arguments; in `CuratorConfig` / YAML, setting `fidelity_back_translation_field` keeps `llm=None` unless `fidelity_llm` or `fidelity_mode="back_translate"` is set.)

```python
# Zero-LLM check against a pre-computed back-translation column (e.g. chrF >= 35)
CuratorConfig(
    fidelity_threshold              = 0.35,
    fidelity_source_field           = "source_question",
    fidelity_back_translation_field = "back_translation",
)

# LLM back-translation + chrF
CuratorConfig(
    fidelity_threshold       = 0.35,
    fidelity_source_field    = "source_question",
    fidelity_mode            = "back_translate",
    fidelity_source_language = "English",
    judge_llm_model          = "openai/gpt-4o-mini",
)
```

**Rejection reasons:** `fidelity_gate_failed:{score:.2f}`, `fidelity_gate:identical_to_source`, `fidelity_gate:empty_target`, `fidelity_gate:no_source_text` / `fidelity_gate:no_back_translation` (when `fidelity_skip_if_no_source=False`), `judge_error:{ExceptionType}`.

---

## DiversityGate

Filters samples that are too semantically similar to already-accepted samples in the batch. Uses sentence-transformer embeddings + cosine similarity. Requires `pip install "curatorkit[embedding]"`.

```python
CuratorConfig(
    # None = gate off. Samples with similarity ABOVE this value are rejected,
    # so a lower threshold rejects more (stricter).
    diversity_threshold = 0.92,
    embedding_model     = "sentence-transformers/all-MiniLM-L6-v2",
    embedding_device    = None,   # "cuda" | "cpu" | None (auto-detect)
)
```

**What text is embedded** (automatic by `task_type`):
- `preference` → `instruction + chosen`
- `grpo` → `instruction + first_response`
- `conversational` → `instruction + output`
- Default → `instruction + output`

**ANN backend:** Uses FAISS if installed (`[embedding-faiss]`), falls back to numpy brute-force otherwise.

**Rejection reason:** `diversity_gate:too_similar:{similarity:.3f}`

---

## Cross-run embedding deduplication

Separate from DiversityGate — this persists an embedding index across multiple runs so you can deduplicate against previously generated data.

```python
CuratorConfig(
    embedding_dedup           = True,
    embedding_index_dir       = "output/embedding_index",
    embedding_dedup_threshold = 0.92,
    embedding_reset_index     = False,   # True = start fresh
)
```

---

## Combining gates

All four quality gates can run together. Each one's rejects are independent — a sample that fails HallucinationGate never reaches RewardGate. Read per-gate counts in `result.stage_counts`:

```python
result.stage_counts["HallucinationGate"]
# {"input_count": 2850, "output_count": 2210, "probe_recovered": 0, "rejected_count": 640}
result.stage_counts["RewardGate"]
# {"input_count": 2210, "output_count": 1890, "probe_recovered": 0, "rejected_count": 320}
result.stage_counts["DiversityGate"]
# {"input_count": 1890, "output_count": 1740, "probe_recovered": 0, "rejected_count": 150}
```

(`probe_recovered` is non-zero when the [diagnostic probe](adaptive-recovery.md) is enabled and recovers samples inline.)

---

## Rejection reason reference

| Reason string | Gate | Fix |
|--------------|------|-----|
| `missing_field:{field}` | Schema | Check field_mapping or generation task output |
| `below_min_tokens:{n}` | Schema | Lower `min_tokens` or filter short source chunks |
| `above_max_tokens:{n}` | Schema | Raise `max_tokens` or chunk source documents |
| `hallucination_contract_failed:{score}` | Hallucination | Lower threshold, use different judge, or enable probe |
| `below_reward_threshold:{score}` | Reward | Lower threshold, change dimensions, or enable refiner |
| `dpo_pair_failed:chosen_below_threshold:{score}` | Reward | Enable refiner; chosen response too weak |
| `dpo_pair_failed:rejected_above_threshold:{score}` | Reward | Generation contrast too small; fix in generation config |
| `diversity_gate:too_similar:{similarity}` | Diversity | Raise `diversity_threshold` or reduce `num_questions` |
| `fidelity_gate_failed:{score}` | Fidelity | Lower `fidelity_threshold`, improve translation quality, or check `fidelity_source_field` |
| `fidelity_gate:identical_to_source` | Fidelity | Disable `fidelity_reject_identical` if exact copies are intentional |
| `fidelity_gate:empty_target` | Fidelity | Check `fidelity_target_field` or ensure translated fields are populated |
| `fidelity_gate:no_source_text` / `fidelity_gate:no_back_translation` | Fidelity | Set `fidelity_source_field` / `fidelity_back_translation_field` or `fidelity_skip_if_no_source=True` |
| `judge_error:{ExceptionType}` | Hallucination, Reward, Fidelity | Judge call failed or returned no parseable score. Check the judge key/endpoint, raise `judge_llm_max_tokens`, or use a stronger judge. `judge_on_error="pass"` keeps these samples instead. Not sent to the probe or refiner. |

---

## Next: [Adaptive recovery →](adaptive-recovery.md)
