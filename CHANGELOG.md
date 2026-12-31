# Changelog

All notable changes to CuratorKIT are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project adheres to
[Semantic Versioning](https://semver.org/).

## Unreleased

### Security

- GRPO rollout scoring reads the scorer's reply the way the judge gates do: only a
  `score` key in a reply that is the JSON object (or one code fence around it) counts.
  JSON quoted inside other text no longer sets a reward.
- The GRPO gold answer (`reference` in the export) is now scrubbed by the PII, secret and
  toxicity steps like the other GRPO text.
- The toxicity gate scores a sample's `input` field. The exporters append it to the user turn, so it was exported without being checked.
- `SecretsGate` and `PIIPseudonymizer` scan the `input` field of `source_chunk` samples,
  where corpus chunks are stored, as well as `output`; a secret or PII in a source chunk
  was exported without being checked.

> **On the version numbers below.** `curatorkit.__version__` and `CITATION.cff`
> both declare **0.1.21**, the version the release pipeline publishes next; the
> latest on PyPI is **0.1.20**. The tree had drifted -- it sat at 0.1.15 while
> PyPI served 0.1.20, so `curatorkit.__version__` misidentified every wheel built
> from it. The `Unreleased (draft "...")` sections below were planned against
> version numbers that were **never published**; nothing with those versions
> exists on PyPI. They are kept as the record of what the work was. To know what a
> given `pip install curatorkit` contains, use `curatorkit.__version__` or the
> PyPI page, not a heading here.

### Changed
- `TextCleaner` records which fields `strip_html` changed (`html_stripped_fields` in the provenance note) and logs a warning with the count of affected samples, so tag-based prompt injections in safety data are no longer removed silently. Default unchanged; documented in the configuration reference (#42).
- `sft_sharegpt.jsonl` keeps the ShareGPT `conversations` / `from` / `value` layout, but no longer
  drops data: `metadata["system_prompt"]` becomes a leading `system` turn, a non-empty `input` is
  appended to the first `human` turn, and later turns given as role/content are converted to
  from/value instead of being copied through as-is.
- The `SecretsGate` install error and the data-hygiene guide name `pip install detect-secrets`,
  the one package the gate needs; `curatorkit[hygiene]` stays the way to get every hygiene gate
  (#52).
- `PIIPseudonymizer` checks `nlp_engine` and `transformer_model` before importing Presidio, so
  an unknown engine or `nlp_engine="transformers"` without a model raises its `ValueError` even
  when the hygiene packages are not installed, instead of an `ImportError` for a missing package
  (#57).

### Added
- `FidelityGate` (`curatorkit.gates.fidelity`, `CuratorConfig.fidelity_threshold`, YAML `type: fidelity`) (#58): checks whether translated or paraphrased samples preserve the meaning of a source column (`fidelity_source_field`). Supports pure-Python chrF scoring (`chrf_score`, 0.0–1.0) directly or against a pre-computed `fidelity_back_translation_field` without any LLM or extra dependency, LLM back-translation + chrF (`fidelity_mode="back_translate"`), direct bilingual LLM judging (`fidelity_mode="judge"`), custom `scorer=` / `back_translator=` callables, and `fidelity_reject_identical=True` to reject unedited copy-throughs.
- `BaseLLM` waits as long as the provider asks before a retry (#54). A `retry_after` attribute on
  the error, or the response headers `retry-after-ms`, `retry-after` (seconds or an HTTP date)
  and, on a 429, `x-ratelimit-reset-requests`, set the delay, capped by the new `retry_after_max`
  (default 60 s; on `BaseLLM`, `LiteLLMBackend` and `OllamaBackend`; `llm_retry_after_max` in
  `CuratorConfig`, `llm.retry_after_max` in YAML, one value for every role). Before, every retry
  waited 1 s, 2 s, 4 s whatever the provider said, so with the default three retries all attempts
  fell inside one per-minute rate-limit window. Without such a header the wait is unchanged:
  1 s, 2 s, 4 s ... (up to 30 s) with jitter.
- `PreferenceGenerationTask(rejected_temperature_offset=0.3)` (#55): the `two_pass` rejected
  answer is sampled at the LLM temperature plus this offset (at most 1.5, or the base temperature
  if higher); `0` samples both sides at the same temperature. Default unchanged. Config:
  `rejected_temperature_offset` in `CuratorConfig` and on a YAML `type: preference` generator.
- `AdversarialPreferenceTask(adversarial_temperature=0.8, naive_rejected_temperature=0.9)`: the
  rejected-call temperatures that were hard-coded; same defaults. Config:
  `adversarial_temperature` / `naive_rejected_temperature` in `CuratorConfig` and YAML.
- Two-pass and adversarial preference samples record `chosen_temperature` and
  `rejected_temperature` in `metadata` (#55).
- Samples built from several LLM calls carry a generation provenance record, as one-call samples
  already did: two_pass preference, turn-by-turn multi-turn, GRPO rollouts and the evolved-answer
  pass (a second `EvolInstructTask` record with `stage: "answer"`). It has the model, token counts
  and latency summed over the calls, `prompt_hash`, `llm_calls` and `temperatures_used`; two_pass
  preference also has both temperatures and the offset (#55).
- `ToxicityGate(device="auto")`: Detoxify runs on CUDA when torch sees a GPU, else CPU (it always ran on
  CPU before); `"cuda:1"`, `"cpu"` etc. pick one. The device is recorded as `device` in the provenance;
  scores and decisions do not depend on it. Config: `toxicity_device` in `CuratorConfig` and on a YAML
  `type: toxicity` gate, like `guard_device`.
- `GuardModelGate` (#51): screens samples with a Hugging Face guard model, default
  `Qwen/Qwen3Guard-Gen-0.6B` (119 languages, no access request); Qwen3Guard-Gen and Llama Guard
  replies are parsed, and `parser=` / `generator=` take other formats and loaders. Each field
  ToxicityGate scores is screened (prompt-side as a user message, replies with their prompt),
  long text in the same 2 048-character windows, in batches, on CUDA when available, else CPU.
  `Unsafe` rejects; `Controversial` and unparseable replies reject by default. Provenance has the
  verdict and categories per field. `only_unscreened=True` screens only the fields ToxicityGate
  listed as `unscreened_fields`. Config: `guard_gate` / `guard_*` in `CuratorConfig`, `type: guard`
  in YAML; new extra `curatorkit[guard]`.
- `output_split_group` (`CuratorConfig`, YAML): a metadata key whose value keeps a group in one
  split, so the translations or paraphrases of an item can't land in both train and test. A group's
  split is a hash of its id and `output_split_seed`, so an item keeps its split as the corpus grows,
  and split sizes only approximate the fractions (closely with hundreds of groups, loosely with a
  few dozen). Without it, splitting is unchanged (#53).
- `curatorkit.splits`: `split_samples` (now the one split path for `Curator` and `curatorkit run`)
  and `leakage_report`, which finds groups, exact prompts and near-duplicate prompts in more than one
  split; a conversation's prompt is every user turn, not only the first. A grouped run warns when it
  finds any. `output_split_near_dup_threshold` (default `0.8`, `None` skips the MinHash pass) tunes
  the near-duplicate part (#53).
- `messages` exporter (`sft_messages.jsonl`): the same turns as chat `messages`
  (`[{"role", "content"}, ...]`), the layout TRL's `SFTTrainer` and tokenizer chat templates take
  directly. Auto-resolved `export_formats` include it wherever `sharegpt` is chosen.
- The export folder is a Hugging Face dataset folder: every run also writes `README.md`, the
  dataset card with YAML `configs:` (one config per non-empty export file, one split per
  `output_split` directory, `train` otherwise), so `datasets.load_dataset(output_dir, "dpo")`
  loads any export and `manifest.json` / `rejected.jsonl` / `lexsi_provenance.json` are never
  read as data. Each config's `description` carries the sha256 of its files, because `datasets`
  caches a local folder by its README and would otherwise serve a previous run's rows after a
  re-run into the same folder. A `README.md` curatorkit did not write is never overwritten (the
  run warns and skips it); `write_hf_readme=False` (`CuratorConfig`, YAML) skips it always.
- `lexsi_provenance.json` (`lexsi.provenance/1`) in every output folder, also embedded as
  `manifest["provenance"]`: version, method, inputs (with a parent folder's own provenance
  embedded), and the generator / judge / GRPO-scoring model ids that ran. Written by both
  `Curator.run` and `curatorkit run`.
- `curatorkit.exporters.EXPORTERS` (format name → exporter class, each with `filename` and
  `columns`), used by the Curator, the CLI and the dataset card.
- README: handing an output folder to AlignTune, SafeTune and AuditKIT.
- `CuratorResult.push_to_hub(repo_id, export_file="sft_alpaca.jsonl", private=True, ...)` pushes
  one export to the Hugging Face Hub as a dataset, one Hub split per `output_split` directory
  (needs the `hf` extra).
- `on_judge_error="reject" | "pass"` on `HallucinationGate` and `RewardGate`
  (`CuratorConfig.judge_on_error`, YAML `on_judge_error`).
- README: Cohere Aya quickstart (Cohere API, Ollama, OpenAI-compatible endpoint; Aya as judge).
- `ignore_for_dedup`: regex patterns whose matches are masked out (replaced with a space, then
  whitespace-collapsed) from a sample's text before deduplication compares or embeds it — lets a
  real but unimportant difference (a per-sample UUID, a timestamp, a boilerplate disclaimer) not
  itself prevent two otherwise-identical samples from being recognized as duplicates. Masking is
  applied per constituent field, before concatenation, so a pattern can't bleed across a field
  boundary (e.g. match trailing `instruction` chars and leading `chosen` chars as one span); it
  only ever transforms a throwaway comparison string, never the actual `DataSample` fields, so
  source grounding for downstream generation tasks and quality gates is unaffected. Available on
  all three dedup methods — `ExactDeduplicator`, `MinHashDeduplicator`, and
  `EmbeddingDeduplicator` (constructor param), plus `CuratorConfig.dedup_ignore_patterns` and
  YAML `NormalizerConfig.ignore_for_dedup` for the programmatic and CLI paths respectively. For
  `EmbeddingDeduplicator`, masking happens before encoding (not just before comparison), so a
  masked span is invisible to the embedding model too — since that changes what the persisted
  cross-run index actually contains, the index's `ignore_for_dedup` is recorded in a `config.json`
  sidecar and `run()` warns (without failing) if a later run's patterns don't match what the
  on-disk index was built with. `ExactDeduplicator`/`MinHashDeduplicator`'s task-type field
  selection (previously duplicated verbatim between the two classes) is now the single shared
  `_sample_dedup_text()`/`_dedup_fields()` helper in `curatorkit.normalizers.dedup`, and
  `ExactDeduplicator._config_hash()` — previously a hardcoded literal that never reflected actual
  config — now hashes real config including `ignore_for_dedup`.
- YAML/CLI pipeline config now mirrors `CuratorConfig`'s per-role LLM override shape
  (`generator_llm:`/`judge_llm:` buckets, nested `<role>_llm:` blocks), plus `grpo_scoring_llm`
  and `enable_reward_refiner`/`refiner_llm` YAML support. Legacy fields still work unchanged.
- `LLMOverride` now accepts `temperature`, `max_tokens`, `timeout`, `max_retries`, `extra_body`,
  `drop_params`, and `concurrency` per role (previously only `model`/`api_base`/`api_key`).
- `LiteLLMBackend` raises a clear `ImportError` when the `generation` extra is missing.
- `CuratorConfig.export_formats` now defaults to `None` ("auto") instead of a fixed
  `["alpaca", "sharegpt", "dpo"]`: it resolves to whichever export format(s) are actually
  designed for the task_type `generation_task` produces (e.g. `grpo`→`["grpo"]`,
  `preference`→`["dpo"]`), or — with no `generation_task` — to the task_type(s) the readers
  actually emit, resolved once they've run. See `curatorkit.exporters.compatibility`. An
  explicit `export_formats` is always honored as given; combining it with a `generation_task`
  it doesn't suit (e.g. `["dpo"]` with `generation_task="qa"`) now warns instead of silently
  writing a near-empty file.
- Every exporter now enforces `curatorkit.exporters.compatibility.TASK_TYPE_EXPORT_FORMATS` as
  a hard per-sample gate: a sample whose task_type isn't designed for that format is skipped and
  counted in a summary warning (one warning per run, not per row). Previously only `DPOExporter`
  did this — `AlpacaExporter`/`ShareGPTExporter` wrote every sample regardless of task_type
  (silently keeping only the first turn of `conversational` data and dropping the rest, or
  writing an empty `output` for `preference`/`grpo`/`prompt_only`/pretrain data), and
  `GRPOExporter`/`PPOExporter`/`CorpusExporter` accepted *any* task_type with a non-empty
  `instruction`/`output` (e.g. `instruction_following` data silently "passed" for GRPO/PPO/Corpus
  even though none of those are what it's for). `GRPOExporter` still never warns on empty
  `responses`/`rewards` alone within task_type `"grpo"` — that's the documented, intentional case
  of exporting seed prompts before `GRPORolloutTask` has run.

### Fixed
- A resumed run now starts over when any setting that affects the output has changed. The
  checkpoint check looked at only a handful of settings (dataset, split, format, `min_tokens`,
  `max_tokens`, dedup, model and generation task), so changing a PII, toxicity, guard, cleaning, dedup-pattern,
  prompt, temperature or per-role model setting resumed from the old results. It now covers every
  `CuratorConfig` field except where files go (`output_dir`, `checkpoint_dir`), checkpoint
  tuning (`enable_checkpoint`, `checkpoint_batch_size`), the run name, the export layout
  (`export_formats`, `output_split*`, `write_hf_readme`), how the run executes (concurrency,
  timeouts, retries, devices and batch sizes, so lowering a worker count after a rate limit
  still resumes) and credentials. Behaviour note: because the hash definition changed, a
  checkpoint written by 0.1.31 or earlier no longer matches, so the first run after upgrading starts from scratch. `pipeline_config_hash` in `manifest.json`
  uses the same hash, so it changes too.
- Resuming a run with a GRPO, evol-instruct, multi-turn, preference or adversarial generator called the model again for every sample; the finished generation stage is now saved, so a resume skips it.
- Resuming from a checkpoint no longer duplicates samples when a run stopped between writing a
  batch and saving the manifest, or when batches from a run with a different config were left
  in the checkpoint directory.
- Resuming now fails with a clear error if committed checkpoint data is missing, instead of
  silently skipping those inputs.
- Saving a checkpoint no longer fails on Windows, where the second manifest save raised
  `FileExistsError`. Checkpoint files are now read and written as UTF-8; a stage file saved earlier
  under a non-UTF-8 locale cannot be read.
- `OllamaBackend` reported an HTTP error from a running server (404 for an unknown model, 500,
  and so on) as "Could not connect to Ollama ... Is Ollama running?". It now raises an error
  with the status and the server's message; a refused connection still gives the connection
  message.
- `fixed` PDF chunking no longer ends with a chunk made only of words the previous chunk already
  contained. Once a window reached the end of the text, the loop still stepped forward and emitted
  the overlap again as a final short chunk.
- A table caption that MinerU reports before the table body is no longer lost: the PDF reader
  overwrote it when it read the body. The caption is kept, placed after the body: the table text
  is now the body followed by its captions and footnotes.
- `StratifiedSampler` no longer drops a row from the category that sets the output size when
  floating-point rounding put `total * fraction` just below a whole number (for example 21 rows
  at a fraction of 0.07 kept 20).
- `judge_llm_temperature` and `judge_llm_max_tokens` now reach the hallucination, reward,
  toxicity and GRPO-scoring judges. They were ignored there (those judges ran at their built-in
  temperature and token limit); the `judge_llm` bucket and each role's own override still take
  precedence. A flat value equal to its default (0.1, 512) counts as unset, so each judge keeps
  its own default.
- A reply from a model whose chat template opens the thinking block in the prompt, so only the
  closing `</think>` appears in the text, is now stripped up to that tag when the tag ends its
  line. Before, the reasoning stayed in the response and broke JSON parsing. A tag mentioned
  mid-line is answer text and left alone; a tag that ends a line is treated as the end of the
  thinking block.
- `MinHashDeduplicator` no longer collapses distinct texts shorter than the n-gram
  length (`minhash_ngram`, default 3) into one sample. They produced no n-grams, so
  every short sample got the same all-sentinel signature and was treated as a
  duplicate of the first; non-empty short texts now fall back to a whole-text n-gram.
- `ToxicityGate` passed text Detoxify cannot read (Korean, Chinese and other scripts the chosen
  model was not trained on) as clean, because the classifier gives it a low score. Such a pass now
  lists the fields under `unscreened_fields` in its provenance and the run logs a warning with the
  count; pass and reject decisions are unchanged. The check goes by script, so an unsupported
  Latin-script language such as Swahili is not flagged. The docs name the languages each Detoxify
  model reads instead of "multilingual for non-English" (#51).
- A generation call that raised (rate limit, timeout, HTTP 5xx) is recorded as
  `generation_failed:<ExceptionType>` in every generator, with the message in
  `metadata["error"]`, instead of being filed as a parse failure or lost. `PreferenceGenerationTask`
  `two_pass` (sync and async) recorded every error as `generation_parse_failed`, so a
  rate-limited run looked like bad model output (#54). `AdversarialPreferenceTask` swallowed an
  error from the rejected-answer call: `run()` re-ran the sample and recorded a parse failure,
  `run_async()` recorded nothing; the whole source sample is now rejected, with no partial pairs.
  `EvolInstructTask(generate_answers=True)` kept the sample with an empty answer when the answer
  call failed; it is now rejected. The reason no longer carries the message (it was
  `generation_failed:RuntimeError:LLM call failed after ...` in `BaseGenerationTask` and
  `GRPORolloutTask`), so `rejected_breakdown` in the manifest has one bucket per error type
  (`RateLimitError`, `Timeout`, ...), the type of the original error rather than the
  `RuntimeError` that `BaseLLM` wraps it in. Anything that matched the old text should match
  `generation_failed:` and read `metadata["error"]`. `generation_parse_failed` now means only
  that the model replied and the reply could not be used.
- `PIIPseudonymizer` replaces overlapping Presidio spans once, as the type of the span that starts first (on a tie, the longest, then the highest score). It used
  to replace each span in turn, so a date found inside an IBAN or card number shifted the offsets
  and left digits of the original value in the output. `entities_replaced` counts a merged group
  once. `PIIPseudonymizer` `STEP_VERSION` is now 1.1.0.
- The judge gates fail closed. A judge call that raised (bad key, HTTP 500, timeout) used to pass
  the sample, and judge output with no number in it scored a neutral 0.5 that cleared any
  threshold <= 0.5. Both now reject the sample as `judge_error:<ExceptionType>` and record the
  error in provenance; each run warns with the count. `DiagnosticProbe` and `RewardRefiner` skip
  these rejects. `HallucinationGate` / `RewardGate` `STEP_VERSION` is now 1.1.0.
- `ToxicityGate` rejects a borderline sample when the judge returns `NaN` for `toxicity_score`, and
  `RewardGate` no longer records a `NaN` dimension as 1.0 in its `dimension_scores` note.
- `GRPORolloutTask` carries an instruction row's gold answer to the `reference` column of
  `grpo.jsonl` (present only when a row has one), keeps it out of the rollout prompt, and rejects a
  rollout whose scoring failed (`scoring_failed:<ExceptionType>`) instead of giving it a reward of
  0.5 (@chayan-bit). Only an `instruction_following` row with an instruction supplies a reference: a
  passage used as source text, or an `unpaired_preference` completion (which may be a known-bad
  answer), is not a gold answer. The scorer accepts only a `score` from 0 to 1, from the reply
  as JSON or the first JSON object in it (`85` is rejected, not clamped to 1.0), so `Response 2 of 4 is weak.` is no longer a score of 0.2.
- `EvolInstructTask` and `Curator` with a generation task: seeds without an `output` are no longer
  rejected by `SchemaGate` (`output_generated_later`, which is part of the gate's config hash), a
  custom `answer_prompt_template` is used for every sample and may use `{context}`, a refusal or
  prose reply is no longer taken as the evolved instruction, and a prompt-only row keeps its
  context column as `input` (@AndrewFribush).
- Hygiene steps look at all of a sample's text. `ToxicityGate` passed toxic content after the first
  2 048 characters of a field, because the classifier truncates its input; it now scores overlapping
  2 048-character windows and the LLM judge reads the worst one (`STEP_VERSION` 1.1.0).
  `ToxicityGate`, `SecretsGate` and `PIIPseudonymizer` also skipped a conversation's system prompt
  and later turns (`metadata["system_prompt"]` and `metadata["turns"]`, which the exporters write), so a
  toxic reply, an API key or an email address there reached the export. All three now read them, in
  both turn shapes: `{"role", "content"}` from the connectors and `{"from", "value"}` from the
  generators, with text as a string or as a list of parts such as `{"type": "text", "text": ...}`
  (`SecretsGate` `STEP_VERSION` 1.1.0). The two steps that only read text also scan role names, other
  keys and every dict key, at any depth; the pseudonymizer rewrites text and leaves keys and
  `type`/`role` values alone.
- Generators no longer turn prose into training data. `PreferenceGenerationTask` read a JSON pair
  wrapped in prose as `chosen = '": "4", "rejected": ...'`, took any text containing "better" or
  "worse" as a pair, and accepted a pair whose two answers were the same. `QAGenerationTask`'s
  `Q:`/`A:` fallback matched the "q" of "questions" and the first "a" of a reply, so a refusal
  became a pair and a genuine `Q:`/`A:` reply was cut after one letter. `ChainOfThoughtTask` in
  `wrap` mode stored a refusal as the reasoning. `MultiTurnTask` exported conversations that began
  with an assistant or system turn, did not alternate, or held an empty or non-text turn, as rows
  with an empty prompt or answer. `AdversarialPreferenceTask` crashed on JSON that was not a list
  of objects and kept a rejected answer equal to the chosen one. JSON inside prose is now read from
  its outermost object or array; labels must start a line and end in a colon; identical pairs, a
  non-conforming conversation and non-JSON chain-of-thought replies are rejected. A conversation
  that ends on a user question keeps its earlier turns.
- `RewardGate.run` and `HallucinationGate.run` return `([], [])` for an empty batch instead of
  raising `ValueError: range() arg 3 must not be zero`, so a pipeline whose earlier step rejects
  every sample finishes and keeps its rejects.
- Token counting counts each Han, kana, Hangul, Thai, Lao, Khmer or Myanmar character as a token,
  so complete Chinese, Japanese, Korean and Thai rows are no longer rejected by the default
  `min_tokens=10`. SchemaGate's preference-length comparison uses the same counter.
- A judge score of `NaN` or `Infinity` no longer passes. `json.loads` accepts both and the 0-1 clamp
  turned them into 1.0, so `{"overall_score": NaN}` cleared any threshold.
- Judge scores come from JSON only. A reply is parsed as JSON, after removing one code fence if it
  wraps the whole reply, and read from its top-level keys; every requested key present must hold a
  number from 0 to 1. The first digit anywhere in the reply used to be the score, so `failed at step 9`
  scored 0.9 and `Response 2 of 4 is weak.` 0.2, and out-of-range numbers clamped to 1.0. **Replies
  that used to pass are now rejected as `judge_error:JudgeParseError`:** prose such as `8/10`, a bare
  number, cut-off JSON, JSON with text around it, `{"overall_score": 85}` and `{"overall_score": "0.9"}`.
  The default prompts already ask for JSON only. See `on_judge_error`.
- README: the PyPI badge showed a fixed `v0.1.0`; it now reads the live version. GitHub
  Discussions links (404) now point to Issues.
- The `trl` extra requires `transformers>=5.15,<6`.
- `PreferenceGenerationTask`'s `two_pass` mode (both `run()` and `run_async()`) crashed the whole
  curation run — instead of cleanly rejecting the one affected sample — whenever chosen/rejected
  generation failed for a sample (empty completion, or corpus-mode parse/incomplete failure). The
  rejection path built `RejectedSample(**sample.model_dump(), ..., metadata={...})`, but
  `sample.model_dump()` already includes `metadata`, so the explicit `metadata=` kwarg collided
  with it and raised `TypeError: RejectedSample() got multiple values for keyword argument
  'metadata'` — surfacing as a hard curation failure rather than a rejected-sample entry. Fixed by
  excluding `metadata` from the `model_dump()` call (`exclude={"metadata"}`), matching the pattern
  already used elsewhere in the codebase for this exact reason.
- `AdversarialPreferenceTask`'s naive (non-adversarial) rejected-answer path just re-asked the
  faithful QA prompt at `temperature=1.1` with no instruction to actually make the answer worse —
  relying entirely on sampling noise to produce something worse, which isn't guaranteed. It now
  uses an explicit degradation-instruction prompt (vague/incomplete/shallow, but still plausible)
  at `temperature=0.9`. Separately, this task had its own instance of the `run_async()` gap above:
  its `_parse_response()` — reused unchanged by the inherited generic async path — made *blocking*
  `self.llm.generate()` calls for every rejected-answer generation (both the adversarial and naive
  branches), which froze the entire event loop for that call's duration on every single sample,
  serializing what should have been `concurrency`-bounded concurrent work. Added a proper
  `run_async()` using `await self.llm.agenerate()` throughout, and factored the JSON-parsing and
  DataSample-construction logic (no I/O) into shared `_extract_pairs()`/`_build_pair_sample()`
  helpers so `run()` and `run_async()` can't drift apart again.
- `GRPORolloutTask`, `EvolInstructTask`, `MultiTurnTask`, and `AdversarialQAGenerationTask` each
  override the synchronous `run()` with real per-task logic (multi-rollout generation,
  strategy-cycling expansion, turn-by-turn conversation, adversarial injection planning) but
  never overrode `run_async()` — since `Curator.run()` always executes asynchronously whenever
  any `generation_task` is configured, and `Pipeline.run_async()` dispatches to `run_async()`
  whenever `hasattr(step, "run_async")` is true (which it always was, via inheritance from
  `BaseGenerationTask`), every one of these tasks silently used the wrong, generic
  single-response async path on every real invocation through `Curator` — this bug has been
  present since the library's first public release. For `GRPORolloutTask` this was total and
  loud: its `_parse_response()` is an intentional no-op (`run()` handles multi-response
  generation directly), so **100% of samples were rejected with `generation_parse_failed` and
  zero rollouts were ever produced** — `generation_task="grpo"` was completely non-functional
  through the standard API. For the other three it was silent and partial: `EvolInstructTask`
  silently skipped `num_evolutions` expansion and the `generate_answers` pass; `MultiTurnTask`
  always behaved like `single_call` regardless of `multiturn_mode`/its `turn_by_turn` default;
  `AdversarialQAGenerationTask` silently produced zero adversarial samples regardless of
  `injection_rate`, since its injection plan is only built inside `run()`. All four now have a
  proper `run_async()` mirroring their sync counterpart's logic with `agenerate`/`asyncio`
  concurrency. (`PreferenceGenerationTask` already had this fixed in a previous release —
  see its own `run_async()` — but the fix wasn't recognized as one instance of a general
  pattern at the time, so it wasn't applied to these four sibling classes.)
- Generation tasks discarded valid samples when a model nested a string field in an object
  (e.g. `{"chosen": {"poem": "..."}}`) — added a shared `coerce_text()` helper to unwrap these
  instead of failing downstream.
- `PreferenceGenerationTask.run_async()` ignored `preference_mode: "two_pass"`, always falling
  back to the single-call path under async invocation — it now dispatches on `mode` like `run()`.
- `max_retries` on any `*_max_retries` param was used as the total attempt count instead of
  "retries after the first attempt" — `max_retries=0` skipped the call entirely and raised a
  misleading "failed" error. Total calls is now `max_retries + 1` (0 = one attempt, no retries).
- `reward_prompt_template`/`hallucination_prompt_template` custom overrides that didn't return the
  expected `overall_score`/`grounding_score` key silently scored every sample 0.0. Now falls back
  to averaging dimension scores or extracting a number from the raw response, warns immediately if
  a custom template omits the key, and warns again after a run if the fallback was actually used.
- `enable_reward_refiner` recovery ran *after* exporters had already written files, so recovered
  samples showed up in `CuratorResult.passed` but not in the exported `sft_alpaca.jsonl`/etc. (e.g.
  13 initial passes + 2 recovered = 15 in memory, but 13 rows on disk). `Curator.run_async()` also
  never invoked the refiner at all, so `enable_reward_refiner` had no effect when called directly
  instead of through `run()`. Exporting is now deferred until after refiner recovery (and, when
  configured, `output_split`) completes in both `run()` and `run_async()`.
- `EvolInstructTask` required a custom `evol_prompt_template` to contain `{context}` (it's used in
  the with-context branch), but the no-context branch called `.format(instruction=, strategy=)`
  without passing `context=` at all — any template that passed validation still raised
  `KeyError('context')` the moment a sample had no source text (e.g. plain instruction-only data).
  Fixed by always passing `context=""` in that branch.
- Added the missing upfront placeholder validation (construction-time `ValueError` instead of a
  silently-broken prompt at generation time) to `QAGenerationTask.prompt_template`/
  `table_prompt_template`, `AdversarialPreferenceTask.faithful_prompt_template`/
  `adversarial_prompt_template`, `HallucinationGate.prompt_template`, `RewardGate.prompt_template`,
  `RewardRefiner.refine_prompt_template`/`instruction_refine_template`, and
  `DiagnosticProbe.extra_templates` — previously only `cot_prompt_template`, `evol_prompt_template`,
  `preference_prompt_template`, and `grpo_prompt_template`/`scoring_prompt` validated their
  placeholders; the rest silently dropped the real data from the prompt on a typo instead of
  raising. Extracted the shared check into `curatorkit.utils.prompt_validation` so gates and the
  recovery modules (not `BaseGenerationTask` subclasses) can use it too.
- `multiturn_prompt_template` had no effect at all: `MultiTurnTask` only reads it in
  `mode="single_call"`, but `Curator` never passed a `mode`, so it always used the constructor's
  `"turn_by_turn"` default. Added `CuratorConfig.multiturn_mode` (mirroring the existing
  `preference_mode`/`cot_mode` pattern) so `multiturn_prompt_template` can actually take effect.
- `CuratorConfig.apply_patch({"prompt_template": ...})` (used by `AdaptivePass2Runner` for offline
  patch-sweep analysis) set `llm_prompt_template` on the patched config, but nothing ever read that
  field back — the patch had zero effect on the actual regeneration call, only `llm_temperature`
  did. `_regenerate_sample` now swaps the generator's `prompt_template` for the duration of the
  call too, restoring it afterward.
- `grpo_prompt_template` and `cot_prompt_template` (`cot_mode="generate"`) were silently dropped
  the moment a sample carried source context — even with an instruction present — in favor of a
  different, non-customizable built-in prompt, so a custom template had no effect at all on any
  PDF/corpus-derived pipeline. Both now always use the custom template, with context threaded in
  through a new required `{context_section}` placeholder (empty string when there's no context) —
  the same pattern `preference_prompt_template`/`evol_prompt_template` already used. Added
  `BaseGenerationTask._context_section()` as the shared implementation (previously duplicated only
  in `PreferenceGenerationTask`). `qa_prompt_template`, `preference_prompt_template`,
  `evol_prompt_template`, `multiturn_prompt_template` (`single_call`), and the adversarial
  templates were already always honored regardless of context and needed no change.
- With MinHash deduplication, `dedup_stats` in the manifest and dataset card now includes the exact duplicates
  removed before it. It reported only the near-duplicate pass.

## Unreleased (draft "1.0.0" — never published)

First public release.

### Added
- Data hygiene gates: `SecretsGate` (credential/API-key detection), `ToxicityGate`
  (local classifier with optional LLM-judge escalation), and `PIIPseudonymizer`
  (Presidio-based entity replacement), available in Python, YAML, and CLI channels.
- Adversarial generation tasks: `adversarial_qa` and `adversarial_preference`.
- Layout-aware PDF ingestion via the MinerU 3.x SDK (`pdf` extra).
- Tutorial notebooks covering generation, ingestion, cleaning, recovery, adversarial
  data, and hygiene, each runnable in Colab.
- Streaming ingestion support for large HuggingFace datasets.
- Documentation site with guides, config reference, architecture notes, tutorials, and FAQ.
- CI (lint, test matrix on Python 3.11-3.13, wheel-build validation, quickstart e2e,
  docs build), docs deployment, and PyPI publishing workflows.
- `py.typed` marker: the package ships its type annotations (PEP 561).

### Fixed
- Async event-loop handling in notebooks/Jupyter; missing exporter imports in split exports.

## Unreleased (draft "0.2.0" — never published)

### Added
- LLM generation tasks: QA, preference pairs, GRPO rollouts, multi-turn, Evol-Instruct,
  and chain-of-thought, via LiteLLM-compatible APIs and local Ollama.
- Quality gates: provenance-grounded hallucination gate, multi-dimension reward gate,
  and embedding-based diversity gate.
- Adaptive recovery: inline diagnostic probe, failure-mode taxonomy, and reward refiner.
- Trainer-ready exporters: Alpaca, ShareGPT, DPO, GRPO, PPO with train/val/test splits.
- Declarative YAML pipelines and the `curatorkit` CLI.
- Provenance manifest, dataset card, rejection log, and checksums on every run.

## Unreleased (draft "0.1.0" — never published)

### Added
- Core ingestion connectors: JSONL, JSON, CSV, Parquet, HuggingFace datasets, PDF.
- Cleaning and deduplication: text cleaner, exact and MinHash dedup, stratified sampling.
- Schema gate and the `DataSample` / provenance record data model.
