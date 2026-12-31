# CuratorConfig Parameter Reference

All parameters for the `CuratorConfig` dataclass, grouped by category. Every field has a default — none are required. The minimal working config is just `dataset` + `llm_model` + `generation_task`.

```python
from curatorkit import Curator, CuratorConfig
```

---

## Data source

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dataset` | `str \| dict \| list` | `""` | Input path, HuggingFace dataset name, dict with reader options, or list for multi-source |
| `split` | `str` | `"train"` | Dataset split when loading from HuggingFace (`"train"`, `"test"`, etc.) |
| `subset` | `str \| None` | `None` | HuggingFace dataset configuration name (e.g. `"en"` for multilingual datasets) |
| `streaming` | `bool` | `False` | Stream the dataset instead of loading into memory (HuggingFace only) |
| `hf_token` | `str \| None` | `None` | HuggingFace API token for gated datasets |
| `hf_subset` | `str \| None` | `None` | Alias for `subset` |
| `hf_columns` | `list[str] \| None` | `None` | Load only these columns (reduces memory for large HF datasets) |
| `max_samples` | `int \| None` | `None` | Hard cap on the final sample count, applied late (after gates, dedup, and resampling) so distributions are preserved. To cap how much is *read* from a large source, use the per-reader form: `dataset={"name": "...", "max_samples": N}`. |

---

## Column mapping

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `format` | `str` | `"auto"` | Force a specific input format: `"alpaca"`, `"sharegpt"`, `"preference"`, `"implicit_preference"`, `"unpaired_preference"`, `"grpo"`, `"prompt_only"`, `"pretrain"`. `"auto"` detects from column names. |
| `field_mapping` | `dict[str, str]` | `{}` | Rename source columns to DataSample fields, as `{source_column: datasample_field}` — keys are *your* columns. E.g. `{"user_query": "instruction", "response": "output"}`. Keys may use dot notation for nested dict values: `{"meta.prompt": "instruction"}`. |
| `preprocessing_fn` | `Callable \| list \| None` | `None` | Function `(dict) -> dict \| None` applied to every raw row. Return `None` to drop. |

---

## Quality filters (pre-generation)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `min_tokens` | `int` | `10` | Minimum token count. Samples below this are rejected by SchemaGate. |
| `max_tokens` | `int` | `2048` | Maximum token count. Samples above this are rejected by SchemaGate. |
| `use_tiktoken` | `bool` | `False` | Use tiktoken for token counting instead of the built-in estimate (whitespace words; one token per character for CJK, Thai and other unspaced scripts) |
| `schema_use_tiktoken` | `bool` | `False` | Use tiktoken specifically for SchemaGate (overrides `use_tiktoken` for gate only) |
| `schema_enforce_task_types` | `list[str]` | `[]` | Only pass samples with these `task_type` values. Empty = pass all. |
| `schema_gate` | `bool` | `True` | Enable SchemaGate. Set `False` to skip all schema checks. |
| `schema_required_fields` | `list[str]` | `[]` | Additional DataSample fields that must be non-empty to pass SchemaGate |

---

## Deduplication

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `dedup` | `str` | `"exact"` | Deduplication strategy: `"exact"`, `"minhash"`, `"none"` |
| `minhash_threshold` | `float` | `0.85` | Jaccard similarity threshold for MinHash dedup. Higher = more aggressive. |
| `minhash_ngram` | `int` | `3` | N-gram size for MinHash shingle construction |
| `minhash_num_perm` | `int` | `128` | Number of hash permutations. Higher = more accurate but slower. |
| `minhash_seed` | `int` | `42` | Random seed for MinHash permutations |

---

## Text cleaning

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `clean` | `bool` | `True` | Enable text cleaning |
| `clean_transforms` | `dict[str, bool]` | `{}` | Toggle specific transforms. Keys: `"normalise_unicode"`, `"fix_encoding_artifacts"`, `"collapse_whitespace"`, `"remove_control_chars"`, `"strip_html"`. Default: all enabled. `strip_html` deletes anything shaped like a tag, including tag-based prompt injections (`<system>...</system>`) in safety or red-teaming data; set `{"strip_html": False}` for those datasets. Rows it changes are listed in the `TextCleaner` provenance note `html_stripped_fields`, and a warning reports the count. |
| `clean_fields` | `list[str]` | `[]` | Apply cleaning to these DataSample fields. Empty = applies to `instruction`, `input`, and `output`. |

---

## Data hygiene (pre-generation)

Hygiene steps run after text cleaning and before any generation task. Execution order is
fixed: `SecretsGate → PIIPseudonymizer → ToxicityGate`. See [Data hygiene](../guides/data-hygiene.md)
for full usage examples.

### SecretsGate

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `secrets_gate` | `bool` | `False` | Enable `SecretsGate`. Rejects samples containing API keys, tokens, private keys, or high-entropy secrets detected by the `detect-secrets` battery. |
| `secrets_code_corpus_mode` | `bool` | `False` | Enable `KeywordDetector` in addition to entropy-based detectors. Set `True` for code datasets; leave `False` for prose (too noisy). |

### PIIPseudonymizer

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pii_pseudonymize` | `bool` | `False` | Enable `PIIPseudonymizer`. Replaces detected PII entities with consistent Faker-generated values. Modifies samples in-place; does not reject. |
| `pii_entity_types` | `list[str]` | `[]` | Presidio entity types to detect. Empty list = default set (`PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `US_SSN`, `CREDIT_CARD`, `IBAN_CODE`, `IP_ADDRESS`). Use `ENTITY_TYPES_CLINICAL` from `curatorkit.hygiene.pii` for medical/legal corpora. |
| `pii_score_threshold` | `float` | `0.7` | Presidio confidence threshold. Detections below this score are ignored. Lower values catch more PII at the cost of higher false-positive rate. |
| `pii_nlp_engine` | `str` | `"spacy"` | NER backend: `"spacy"`, `"transformers"`, or `"stanza"`. Transformers/stanza need the `hygiene-transformers`/`hygiene-stanza` extras. See `curatorkit.hygiene.pii.RECOMMENDED_NER_MODELS` for model choices per domain. |
| `pii_spacy_model` | `str` | `"en_core_web_lg"` | spaCy model for NER. `"en_core_web_lg"` for production; `"en_core_web_sm"` for dev/CI. When `pii_nlp_engine="transformers"`, this is only the tokenizer — `"en_core_web_sm"` is enough. |
| `pii_transformer_model` | `str \| None` | `None` | HuggingFace model id, required when `pii_nlp_engine="transformers"` (e.g. `"StanfordAIMI/stanford-deidentifier-base"`). |
| `pii_stanza_model` | `str` | `"en"` | Language code, used when `pii_nlp_engine="stanza"`. |
| `pii_ner_model_configuration` | `dict \| None` | `None` | Advanced label-mapping/aggregation override for the transformers engine. `None` = built-in default covering all `RECOMMENDED_NER_MODELS` entries. |
| `pii_faker_seed` | `int` | `42` | Seed for Faker replacements. Same seed = same fake entities across runs for reproducibility. |

### ToxicityGate

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `toxicity_gate` | `bool` | `False` | Enable `ToxicityGate`. Two-stage: Stage 1 (local Detoxify classifier) first, then optional Stage 2 (LLM judge) for borderline samples. |
| `toxicity_classifier_pass_threshold` | `float` | `0.1` | Max-dimension Detoxify score below this → immediate pass (no LLM call). |
| `toxicity_classifier_reject_threshold` | `float` | `0.5` | Max-dimension Detoxify score above this → immediate reject (no LLM call). Scores between the two thresholds are escalated to the LLM judge if `toxicity_llm_judge=True`. |
| `toxicity_detoxify_model` | `str` | `"unbiased"` | Detoxify model variant. `"unbiased"` for general corpora; `"original"` for informal web text; `"multilingual"` for English, French, Spanish, Italian, Portuguese, Turkish and Russian only. Text mostly in another script (Korean, Chinese, Arabic, ...) is not screened: it passes with `unscreened_fields` in its provenance and a warning. Other Latin-script languages (Swahili, for example) are not detected. |
| `toxicity_llm_judge` | `bool` | `False` | Enable LLM second opinion for borderline samples. Requires `llm_model` to be set. |
| `toxicity_llm_reject_threshold` | `float` | `0.5` | LLM judge score at or above which a borderline sample is rejected (only used when `toxicity_llm_judge=True`). |
| `toxicity_device` | `str \| None` | `None` | Where Detoxify runs. `None` picks `cuda` when available, else `cpu` (never MPS); or `"cuda:1"`, `"cpu"`, ... Recorded as `device` in the provenance; decisions do not depend on it. YAML: `toxicity_device` on a `type: toxicity` gate. |
| `guard_gate` | `bool` | `False` | Enable `GuardModelGate` (runs after `ToxicityGate`): a Hugging Face guard model screens each field and the sample is rejected on an unsafe verdict. Reads languages Detoxify cannot (Korean, Chinese, Swahili, ...). Needs `pip install "curatorkit[guard]"`. YAML: a gate with `type: guard` and the same settings prefixed `guard_`. |
| `guard_model` | `str` | `"Qwen/Qwen3Guard-Gen-0.6B"` | Guard model id. Qwen3Guard-Gen (`Safety: ...` replies) and Llama Guard 3 (`safe` / `unsafe` + `S1,...`) replies are parsed. |
| `guard_only_unscreened` | `bool` | `False` | Screen only the fields `ToxicityGate` listed as `unscreened_fields`; other samples pass with a `skipped` note. That list goes by script, so Latin-script languages Detoxify does not read (Swahili) are not routed; leave this off to screen everything. |
| `guard_reject_controversial` | `bool` | `True` | Reject Qwen3Guard's `Controversial` verdict too. |
| `guard_on_parse_error` | `str` | `"reject"` | `"reject"` or `"pass"` when the guard's reply has no verdict. |
| `guard_batch_size` | `int` | `8` | Conversations per `generate` call. |
| `guard_device` | `str \| None` | `None` | `None` picks `cuda` when available, else `cpu` (never MPS); or `"cuda:1"`, `"cpu"`, ... |
| `guard_revision` | `str \| None` | `None` | Model revision to pin; part of the config hash. |
| `guard_text_field` | `str` | `"auto"` | Same field selection as `toxicity_text_field`. |

---

## Export

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `output_dir` | `str \| Path` | `"output"` | Directory for all output files |
| `export_formats` | `list[str] \| None` | `None` (auto) | Which exporters to run. Options: `"alpaca"`, `"sharegpt"`, `"dpo"`, `"grpo"`, `"ppo"`, `"corpus"`. `None` auto-aligns to whichever task_type `generation_task` produces, or (with no `generation_task`) to whatever task_type the readers actually emit — see [Exporters → Compatibility](../guides/exporters.md#compatibility-matrix). Set explicitly to override. |
| `output_split` | `dict[str, float] \| None` | `None` | Split accepted samples into subdirectories. E.g. `{"train": 0.8, "val": 0.1, "test": 0.1}`. Must sum to 1.0. |
| `output_split_seed` | `int` | `42` | Seed for the pre-split shuffle. Set the same value across runs to get identical train/val/test assignments. |
| `output_split_group` | `str \| None` | `None` | Metadata key that keeps a group in one split, so translations can't land in both. Split sizes then only approximate the fractions. See [Train / val / test splits](../guides/exporters.md#train-val-test-splits). |
| `output_split_near_dup_threshold` | `float \| None` | `0.8` | With `output_split_group`, warn about prompts in more than one split at or above this MinHash Jaccard similarity. `None` skips the near-duplicate pass; groups and exact duplicates are still checked. |
| `write_hf_readme` | `bool` | `True` | Also write `README.md` with `load_dataset` configs. An existing `README.md` that CuratorKIT did not write is never overwritten. Also a YAML top-level key. |

---

## Misc

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `name` | `str` | `"curatorkit_run"` | Pipeline name, written to `manifest.json` and `dataset_card.md` |
| `detection_sample_size` | `int` | `10` | Number of rows to inspect for auto-format detection |

---

## Checkpoints and resuming

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable_checkpoint` | `bool` | `False` | Save each finished stage and each batch of generated samples, so a run that stopped can resume instead of starting again. |
| `checkpoint_dir` | `str \| None` | `None` | Where checkpoint files go. `None` uses `{output_dir}/.checkpoints`. |
| `checkpoint_batch_size` | `int` | `256` | Samples per saved generation batch. At most one batch is redone after a crash. |

A checkpoint is reused only when the config is the same. CuratorKIT hashes every `CuratorConfig` field
except the ones that only say where files go, how the run executes or how it signs in:

- paths and naming: `output_dir`, `checkpoint_dir`, `name`
- checkpoint tuning: `enable_checkpoint`, `checkpoint_batch_size`
- export layout (exporters run after the checkpointed stages): `export_formats`, `write_hf_readme`,
  `output_split`, `output_split_seed`, `output_split_group`, `output_split_near_dup_threshold`
- execution: `llm_concurrency`, `generation_concurrency`, `judge_concurrency`, `llm_timeout`,
  `judge_llm_timeout`, `llm_max_retries`, `judge_llm_max_retries`, `llm_retry_after_max`,
  `embedding_device`, `toxicity_device`, `guard_device`, `embedding_batch_size`, `guard_batch_size`
- credentials: `hf_token`, `llm_api_key`

In an `LLMOverride`, `api_key`, `concurrency`, `timeout` and `max_retries` are skipped the same way.
Change any other setting, including a PII, toxicity or guard option, a prompt template, `llm_api_base`
or a per-role model, and the next run ignores the old checkpoint and starts again. The hash covers a
`preprocessing_fn` by its name, not its code, so delete the checkpoint directory after editing the body
of that function. A checkpoint written before this hash covered the whole config (0.1.31 and earlier)
does not match, so the first run after upgrading starts again.

---

## Resampling

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `resample` | `bool` | `False` | Enable stratified resampling to match `target_distribution` |
| `target_distribution` | `dict[str, float]` | `{}` | Target class proportions. E.g. `{"finance": 0.5, "legal": 0.3, "general": 0.2}`. Must sum to 1.0. |
| `resample_field` | `str` | `"source_dataset"` | DataSample metadata field used as the stratification key |
| `resample_seed` | `int` | `42` | Random seed for resampling |

---

## Generator LLM

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `llm_model` | `str \| None` | `None` | LiteLLM model string. E.g. `"openai/gpt-4o-mini"`, `"ollama/llama3.1:8b"`. Required for generation tasks. |
| `llm_temperature` | `float` | `0.7` | Sampling temperature for generation |
| `llm_max_tokens` | `int` | `1024` | Max tokens per LLM response |
| `llm_api_key` | `str \| None` | `None` | API key. Falls back to environment variable (e.g. `OPENAI_API_KEY`) if `None`. |
| `llm_api_base` | `str \| None` | `None` | Custom base URL for OpenAI-compatible endpoints (vLLM, Ollama, etc.) |
| `llm_concurrency` | `int` | `10` | Max parallel LLM requests for generation |
| `llm_timeout` | `float` | `120.0` | Request timeout in seconds |
| `llm_max_retries` | `int` | `3` | Retry attempts on transient errors |
| `llm_retry_after_max` | `float` | `60.0` | Longest wait, in seconds, honoured from a provider's `Retry-After` (or `retry_after` / `retry-after-ms`, and on a 429 `x-ratelimit-reset-requests`) before a retry. With no such header the wait is 1 s, 2 s, 4 s ... (up to 30 s) with jitter. One value for every role (generator, judge, probe, refiner); YAML: `llm.retry_after_max` |
| `llm_drop_params` | `bool` | `True` | Silently drop unsupported params rather than raising (LiteLLM behaviour) |
| `llm_extra_body` | `dict` | `{}` | Extra fields forwarded verbatim in the API request body (e.g. `{"chat_template_kwargs": {"enable_thinking": True}}`) |

---

## Judge LLM

Used by HallucinationGate and RewardGate. Defaults to the generator LLM when not set.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `judge_llm_model` | `str \| None` | `None` | Model for quality scoring. `None` = use `llm_model`. **Recommended**: set a separate model to avoid self-leniency bias. |
| `judge_llm_api_base` | `str \| None` | `None` | Base URL for judge model endpoint |
| `judge_llm_temperature` | `float` | `0.1` | Low temperature for deterministic scoring |
| `judge_llm_max_tokens` | `int` | `512` | Max tokens for judge responses (scores are short) |
| `judge_llm_timeout` | `float` | `120.0` | Judge request timeout in seconds |
| `judge_llm_max_retries` | `int` | `3` | Retry attempts for judge requests |
| `judge_llm_extra_body` | `dict` | `{}` | Extra body params for judge model (e.g. disable thinking mode for structured output) |
| `judge_on_error` | `str` | `"reject"` | When a judge call fails or returns no parseable score: `"reject"` rejects the sample as `judge_error:<type>`; `"pass"` keeps it (legacy fail-open). The error is recorded in provenance either way. |

---

## Per-role LLM overrides (`LLMOverride`)

CuratorConfig exposes one `LLMOverride` field per LLM "role": `generator_llm`, `judge_llm`,
`hallucination_llm`, `reward_llm`, `toxicity_llm`, `grpo_scoring_llm`, `probe_llm`, `refiner_llm`.
Each accepts a plain dict — it's coerced into an `LLMOverride` automatically — with any of ten
fields: `model`, `api_base`, `api_key`, `temperature`, `max_tokens`, `timeout`, `max_retries`,
`extra_body`, `drop_params`, `concurrency`. Leave a field unset (`None`) to inherit it from the next
tier down.

```python
config = CuratorConfig(
    dataset="my-dataset",
    llm_model="openai/gpt-4o-mini",
    hallucination_llm={"model": "openai/gpt-4o-mini", "temperature": 0.0, "max_tokens": 300},
    toxicity_llm={"model": "openai/gpt-4o-mini", "temperature": 0.0},
    refiner_llm={"temperature": 0.5, "concurrency": 8},
)
```

**Resolution is a cascade** — role-specific override → mid-tier bucket → terminal default. For the four judging roles, a flat `judge_llm_temperature` / `judge_llm_max_tokens` set to a non-default value sits between `judge_llm` and the terminal default. A flat value equal to its default (0.1 and 512) counts as unset, so the role's own default still applies:

| Role | Mid-tier bucket | Terminal default (temperature / max_tokens) |
|------|------------------|----------------------------------------------|
| `generator_llm` | — (top of the generation branch) | `llm_temperature` / `llm_max_tokens` |
| `judge_llm` | — (top of the judging branch) | `judge_llm_temperature` / `judge_llm_max_tokens` |
| `hallucination_llm` | `judge_llm` | `0.1` / `512` |
| `reward_llm` | `judge_llm` | `0.1` / `512` |
| `toxicity_llm` | `judge_llm` | `0.1` / `200` |
| `grpo_scoring_llm` | `judge_llm` | `0.1` / `256` |
| `probe_llm` | `generator_llm` | *(temperature swept per-call)* / `512` |
| `refiner_llm` | `generator_llm` | `0.4` / `512` |

`timeout`/`max_retries`/`extra_body`/`drop_params` for the six second-class roles fall back to the
judging bucket (`hallucination_llm`/`reward_llm`/`toxicity_llm`/`grpo_scoring_llm`) or generation
bucket (`probe_llm`/`refiner_llm`) — there's no historical mismatch there, unlike temperature/max_tokens.

`concurrency` controls executor parallelism for the role's gate/task wrapper (e.g.
`HallucinationGate`, `DiagnosticProbe`, `RewardRefiner`) — it cascades the same way, falling back to
`judge_concurrency`/`generation_concurrency`/`llm_concurrency` (or `32` for probe/refiner, which had
no config knob at all before this).

**`enable_thinking`**: `probe_llm`/`refiner_llm` force `chat_template_kwargs.enable_thinking = False`
by default (probe/refiner need structured text, not a reasoning preamble) — but if you explicitly set
`enable_thinking` in the role's `extra_body`, that value is respected instead of being overwritten.

This same per-role override shape is also available in the YAML/CLI pipeline config — see
[YAML per-role LLM overrides](#yaml-per-role-llm-overrides) below.

---

## YAML per-role LLM overrides

The YAML/CLI pipeline config (`PipelineConfig`) mirrors `CuratorConfig`'s per-role override shape.
Two new top-level mid-tier buckets, `generator_llm:` and `judge_llm:`, sit between each role's own
override and the global `llm:` block:

```yaml
llm:
  model: openai/gpt-4o-mini
judge_llm:
  temperature: 0.1          # applies to hallucination/reward/toxicity/grpo_scoring by default

gates:
  - type: hallucination
    hallucination_threshold: 0.7
    hallucination_llm:                 # per-gate override — wins over judge_llm:
      model: openai/gpt-4o-mini
      temperature: 0.0
      max_tokens: 300
      concurrency: 5
  - type: reward
    reward_threshold: 0.7
    enable_reward_refiner: true        # previously unavailable in YAML at all
    refiner_llm:
      temperature: 0.5
      concurrency: 8

generators:
  - type: grpo
    llm_model: openai/gpt-4o-mini
    grpo_scoring_llm:                  # previously unavailable in YAML at all
      model: openai/gpt-4o
      temperature: 0.05
```

The legacy bare model-string fields (`hallucination_llm_model`, `reward_llm_model`,
`toxicity_llm_model`, `llm_model` on a generator, `probe_generator_model`) still work unchanged —
they're treated as `{model: "..."}` shorthand and only apply when the corresponding nested block
(`hallucination_llm:`, etc.) is absent.

Same 3-tier cascade and role-default table as the Python API (see above), including the
`enable_thinking` behavior.

---

## Generation task

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `generation_task` | `str \| None` | `None` | Which task to run: `"qa"`, `"preference"`, `"grpo"`, `"multiturn"`, `"evol"`, `"cot"`, `"adversarial_preference"`, `"adversarial_qa"`. `None` = no generation, cleaning/filtering only. |
| `num_questions` | `int` | `3` | Number of QA pairs or questions to generate per source chunk (`qa`, `adversarial_qa`) |
| `num_responses` | `int` | `4` | Number of rollout responses per prompt (`grpo`) |
| `num_turns` | `int` | `3` | Number of turns in a multi-turn conversation (`multiturn`) |
| `num_evolutions` | `int` | `1` | Number of evolution rounds per instruction (`evol`) |
| `difficulty` | `str` | `"medium"` | Question difficulty level: `"easy"`, `"medium"`, `"hard"` (`qa`, `adversarial_qa`) |
| `score_responses` | `bool` | `True` | Score each rollout response after generation (`grpo`) |
| `generate_answers` | `bool` | `True` | Generate answers for evolved instructions (`evol`) |
| `cot_mode` | `str` | `"generate"` | Chain-of-thought mode: `"generate"` (LLM produces CoT from scratch) or `"wrap"` (wrap an existing answer with reasoning) |
| `cot_marker` | `str \| None` | `None` | Separator inserted between the reasoning block and the final answer in `cot` output. `None` = the built-in separator (`"\n\n## Answer\n"`). |
| `preference_mode` | `str` | `"single_call"` | Preference pair generation: `"single_call"` (one call for both chosen/rejected) or `"two_pass"` (separate calls) |
| `rejected_temperature_offset` | `float` | `0.3` | `preference_mode="two_pass"`: the rejected answer is sampled at the LLM temperature plus this (at most 1.5, or the base temperature if higher). `0` samples both sides at the same temperature. Both temperatures are recorded per sample (`metadata["chosen_temperature"]`, `["rejected_temperature"]`) and in its provenance record. |
| `multiturn_mode` | `str` | `"turn_by_turn"` | Multi-turn generation: `"turn_by_turn"` (each turn is its own LLM call, conditioned on prior real turns) or `"single_call"` (one call generates the whole conversation — required for `multiturn_prompt_template` to have any effect) |
| `generation_concurrency` | `int \| None` | `None` | Concurrency for the generation task. `None` = use `llm_concurrency`. |
| `judge_concurrency` | `int \| None` | `None` | Concurrency for scoring/judging calls. `None` = use `llm_concurrency`. |

---

## GRPO-specific

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `grpo_temperature_spread` | `float` | `0.0` | Spread applied around `llm_temperature` to create a range of rollout temperatures. `0.0` = all rollouts use the same temperature. |
| `grpo_temperatures` | `list[float] \| None` | `None` | Explicit per-rollout temperatures. Overrides `grpo_temperature_spread`. Cycled if shorter than `num_responses`. |
| `grpo_scoring_llm_model` | `str \| None` | `None` | Model for scoring GRPO responses. `None` = use `llm_model` (the generator). |

---

## Prompt templates

Override the default LLM prompt for each task. If you provide a template, all required placeholder variables must be present or construction raises `ValueError`.

| Parameter | Required variables | Task |
|-----------|-------------------|------|
| `qa_prompt_template` | `{context}`, `{num_questions}` (optional: `{difficulty}` — if absent and `difficulty != "medium"`, a difficulty hint is appended as a suffix) | `qa` |
| `qa_table_prompt_template` | `{context}`, `{num_questions}` (optional: `{difficulty}`) | `qa` — separate prompt used for table-derived chunks |
| `evol_prompt_template` | `{instruction}`, `{strategy}`, `{context}` | `evol` |
| `evol_answer_prompt_template` | `{instruction}` | `evol` — answer pass for evolved instructions without source context (requires `generate_answers=True`) |
| `preference_prompt_template` | `{instruction}`, `{context_section}` | `preference` (`single_call` mode) |
| `preference_chosen_prompt` | `{instruction}`, `{context_section}` | `preference` (`two_pass` mode) — chosen-response generation |
| `preference_rejected_prompt` | `{instruction}`, `{context_section}` | `preference` (`two_pass` mode) — rejected-response generation |
| `grpo_prompt_template` | `{instruction}`, `{context_section}` | `grpo` — `{context_section}` is the source passage when the sample has one, else `""`; always used either way (never swapped for a different built-in prompt just because context is present) |
| `multiturn_prompt_template` | `{num_turns}`, `{context_section}`, `{initial_question}` | `multiturn` — only used when `multiturn_mode="single_call"`; ignored (no effect) in the default `"turn_by_turn"` mode |
| `cot_prompt_template` | `{instruction}`, `{context_section}` (generate mode); `{instruction}`, `{answer}` (wrap mode) | `cot` — same `{context_section}` contract as `grpo_prompt_template` in generate mode |
| `adversarial_prompt_template` | `{context}`, `{question}` | `adversarial_preference` (template for the adversarially-corrupted rejected response) |
| `llm_prompt_template` | n/a — not part of `CuratorConfig`'s normal generation path | Read only by `AdaptivePass2Runner` (offline patch-sweep tool), via `CuratorConfig.apply_patch({"prompt_template": ...})`. Not a per-task override. |

All default to `None` (built-in template used). `multiturn_mode` defaults to `"turn_by_turn"` — set it to `"single_call"` for `multiturn_prompt_template` to take effect.

---

## Adversarial generation

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `injection_rate` | `float` | `0.5` | Fraction of questions to inject adversarial hallucinations into (0.0–1.0) |
| `injection_types` | `list[str]` | `[]` | Which injection strategies to use. For `adversarial_preference`: `"contradicts_source"`, `"parametric_drift"`, `"domain_mismatch"`, `"instruction_quality"`. For `adversarial_qa`: same four plus `"high_temperature_drift"`. Empty = all types for the active task. |
| `injection_seed` | `int` | `42` | Random seed for injection sampling |
| `adversarial_temperature` | `float` | `0.8` | `adversarial_preference`: temperature of the call that writes an adversarial rejected answer |
| `naive_rejected_temperature` | `float` | `0.9` | `adversarial_preference`: temperature of the call that writes a naive, degraded rejected answer. The chosen answer uses the LLM temperature. Both sides' temperatures are recorded per sample like `rejected_temperature_offset` |
| `high_temp` | `float` | `1.4` | Sampling temperature used for the `high_temperature_drift` injection type (`adversarial_qa` only) |

---

## Quality gates (post-generation)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hallucination_threshold` | `float \| None` | `None` | Enable HallucinationGate. Samples below this score are rejected. Range 0.0–1.0. `None` = gate disabled. |
| `hallucination_prompt_template` | `str \| None` | `None` | Custom hallucination judge prompt. Required variables: `{source_text}`, `{question}`, `{answer}`. Expected output JSON **must include `"grounding_score": 0.XX`** — that exact key is what the gate parses to decide pass/fail; see the note below. |
| `reward_threshold` | `float \| None` | `None` | Enable RewardGate. Samples below this score are rejected. Range 0.0–1.0. `None` = gate disabled. |
| `reward_dimensions` | `list[str]` | `["helpfulness", "honesty", "instruction_following"]` | Built-in scoring axes. Valid values: `"helpfulness"`, `"honesty"`, `"instruction_following"`, `"truthfulness"`, `"depth"`, `"creativity"`, `"coherence"`. |
| `reward_prompt_template` | `str \| None` | `None` | Replace the entire reward judge prompt with a custom rubric. Required variables: `{instruction}`, `{response}`. Expected output JSON **must include `"overall_score": 0.XX`** — that exact key is what the gate parses to decide pass/fail; see the note below. |

> **Custom judge prompt templates and scoring**: `reward_prompt_template`/`hallucination_prompt_template` replace the entire prompt text, but the gate still parses one specific top-level JSON key out of the judge's response (`overall_score` / `grounding_score`) — that key is never computed by CuratorKIT, it's whatever the LLM returns. If your custom template's expected output doesn't ask for that exact key, the gate can't find it and falls back to averaging your `reward_dimensions` (if present flat in the response), which can behave very differently from what you intended. Scores come from JSON only: any other reply is rejected as `judge_error:JudgeParseError`, including prose, cut-off JSON, JSON with no requested key, and a requested key that is not a number from 0 to 1 (see `judge_on_error`). CuratorKIT warns you twice if this happens: once immediately at gate construction (a cheap check of whether the key literally appears in your template text, before any LLM calls), and once after a run if fallback parsing was actually used. When writing a custom template, always include the required key explicitly in the JSON shape you ask the model for.
| `reward_store_score` | `bool` | `True` | Write the overall reward score to each sample's `label` field (used by the reward refiner and downstream filtering) |
| `fidelity_threshold` | `float \| None` | `None` | Enable `FidelityGate` to verify translated or paraphrased samples against a source column. Range `0.0–1.0` (`0.35` corresponds to chrF 35). `None` = gate disabled. YAML: `type: fidelity`. |
| `fidelity_source_field` | `str` | `"source_text"` | `DataSample` field or `metadata` key holding the original source text |
| `fidelity_target_field` | `str` | `"auto"` | Field or `metadata` key holding the translated/paraphrased text (`"auto"` selects by `task_type`) |
| `fidelity_back_translation_field` | `str \| None` | `None` | Optional field or `metadata` key with a pre-computed back-translation; scored against `fidelity_source_field` with chrF without any LLM call (to use an LLM fallback for rows missing this column, set `fidelity_llm` or `fidelity_mode="back_translate"`) |
| `fidelity_mode` | `str` | `"auto"` | Scoring mode: `"auto"`, `"chrf"`, `"back_translate"`, or `"judge"` |
| `fidelity_source_language` | `str` | `"English"` | Source language name used by `"back_translate"` and `"judge"` prompts |
| `fidelity_target_language` | `str \| None` | `None` | Optional target language name included in `"judge"` prompts |
| `fidelity_skip_if_no_source` | `bool` | `True` | Pass samples missing `fidelity_source_field` (or missing `fidelity_back_translation_field` when no LLM fallback is configured) with a `skipped` provenance note; `False` rejects them |
| `fidelity_reject_identical` | `bool` | `False` | Reject samples whose whitespace-normalised target text is identical to `fidelity_source_field` (useful for rewording/paraphrase checks) |
| `fidelity_store_score` | `bool` | `False` | Write the fidelity score to `sample.label` when `sample.label` is `None` |
| `fidelity_prompt_template` | `str \| None` | `None` | Custom fidelity judge prompt. Required variables: `{source_text}`, `{target_text}`. Expected JSON output must include `"fidelity_score": 0.XX`. |
| `fidelity_back_translate_prompt_template` | `str \| None` | `None` | Custom back-translation prompt. Required variables: `{target_text}`, `{source_language}`. |
| `fidelity_llm` | `LLMOverride \| dict` | `{}` | Gate-specific LLM override (model, temperature, concurrency, etc.) for `FidelityGate` |
| `diversity_threshold` | `float \| None` | `None` | Enable DiversityGate. Samples with cosine similarity above this to any accepted sample are rejected. Range 0.0–1.0. `None` = gate disabled. |

---

## Inline recovery (adaptive probe)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `enable_diagnostic_probe` | `bool` | `False` | Enable the inline probe. Fires after each gate's rejects, before the next gate sees samples. |
| `probe_temperatures` | `list[float]` | `[0.3, 0.5]` | Temperature values to try during the temperature sweep recovery path |
| `probe_generator_model` | `str \| None` | `None` | Model for probe re-generation. `None` = use `llm_model`. |
| `probe_score_split` | `float` | `0.5` | Score boundary for routing. Samples above this go to the temperature path; below go to the strict grounding path. |
| `probe_extra_templates` | `dict[str, str]` | `{}` | Override built-in probe templates (`"default"`, `"strict_grounding"`, `"domain_specific"`) or add new keys, selected per sample via `metadata["domain_prompt_key"]`. Each template requires `{source}` and `{question}`. See [Customisation](../guides/customisation.md#custom-probe-templates) for routing details. |
| `enable_reward_refiner` | `bool` | `False` | Enable the post-pipeline reward refiner (rewrites answers targeting the weakest quality dimension) |
| `reward_refine_prompt_template` | `str \| None` | `None` | Custom refiner prompt. Required variables: `{axis}`, `{weakness}`, `{instruction}`, `{source}`, `{answer}`. `None` = built-in template. |
| `reward_instruction_refine_template` | `str \| None` | `None` | Custom template for instruction rewrites (used when `instruction_quality` failure mode is detected). Required variables: `{weakness}`, `{source}`, `{question}`. `None` = built-in. |

---

## Embedding (diversity gate + dedup)

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embedding_model` | `str` | `"sentence-transformers/all-MiniLM-L6-v2"` | SentenceTransformer model for diversity gate and embedding dedup |
| `diversity_embedding_model` | `str \| None` | `None` | Override `embedding_model` for the diversity gate only |
| `embedding_dedup_model` | `str \| None` | `None` | Override `embedding_model` for the embedding dedup normalizer only |
| `embedding_device` | `str \| None` | `None` | Device for embedding inference: `"cpu"`, `"cuda"`, `"mps"`. `None` = auto-detect. |
| `embedding_batch_size` | `int` | `64` | Batch size for embedding model inference |

---

## Cross-run embedding dedup

Persists an FAISS index across runs to reject samples already seen in previous runs.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `embedding_dedup` | `bool` | `False` | Enable cross-run embedding dedup |
| `embedding_index_dir` | `str` | `"output/embedding_index"` | Directory where the FAISS index is stored and loaded |
| `embedding_dedup_threshold` | `float` | `0.92` | Cosine similarity threshold. Samples above this are rejected as near-duplicates of previously indexed samples. |
| `embedding_reset_index` | `bool` | `False` | Delete and rebuild the index at the start of this run |

---

## PDF extraction

Controls how PDFs are chunked when `dataset` points to a `.pdf` file.

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `pdf_output_mode` | `str` | `"chunk"` | How to yield content: `"chunk"` (raw source chunks), `"qa"`, `"preference"`, `"grpo"`, or `"multiturn"` (LLM generation runs inline in the reader). Use `"chunk"` and set `generation_task` separately — inline modes are legacy. |
| `pdf_chunk_strategy` | `str` | `"heading"` | Chunking strategy: `"heading"` (split on heading boundaries), `"sentence"` (sentence boundaries), or `"fixed"` (fixed token size) |
| `pdf_chunk_max_tokens` | `int` | `512` | Target max tokens per chunk |
| `pdf_chunk_overlap_tokens` | `int` | `50` | Token overlap between adjacent chunks |
| `pdf_extract_tables` | `bool` | `False` | Include table cells as text in chunks |
| `pdf_ocr` | `bool` | `False` | Run OCR on scanned pages (requires MinerU GPU setup) |
| `pdf_min_section_tokens` | `int` | `30` | Discard sections shorter than this (headers, footers, captions) |

---

## See also

- [CLI and YAML pipeline](cli.md) — equivalent config via YAML
- [Data sources](../guides/data-sources.md) — reader-specific options
- [Generation](../guides/generation.md) — generation task details and prompt templates
- [Quality filtering](../guides/quality-gates.md) — gate behaviour and tuning
- [Adaptive recovery](../guides/adaptive-recovery.md) — probe and refiner details
- [Customisation](../guides/customisation.md) — custom prompts, backends, extensions
