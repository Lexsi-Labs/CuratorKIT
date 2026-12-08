"""
CLI entry point: curatorkit

Commands:
  curatorkit run <pipeline_yaml> [--output-dir] [--dry-run] [--verbose] [--async] [--version]
  curatorkit setup-pdf [--check]

Features:
  - Sync and async pipeline execution (--async)
  - Generation tasks (qa, evol_instruct, preference, grpo, multiturn, cot)
  - Quality gates (hallucination, reward, diversity)
  - Exact, MinHash, and embedding-based deduplication
  - LLM backend construction from config
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Annotated

import typer

from curatorkit import __version__

app = typer.Typer(
    name="curatorkit",
    help="CuratorKIT data pipeline CLI — curate and export LLM training data.",
    add_completion=False,
    no_args_is_help=True,
)


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"curatorkit {__version__}")
        raise typer.Exit()


@app.callback()
def _main(
    version: Annotated[
        bool | None,
        typer.Option(
            "--version", callback=_version_callback, is_eager=True, help="Show the version and exit"
        ),
    ] = None,
) -> None:
    """CuratorKIT data pipeline CLI."""


@app.command("run")
def run(
    pipeline_yaml: Annotated[Path, typer.Argument(help="Path to pipeline YAML config")],
    output_dir: Annotated[Path, typer.Option("--output-dir", "-o", help="Output directory")] = Path(
        "output"
    ),
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Validate config, print plan, then exit")
    ] = False,
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Verbose logging")] = False,
    use_async: Annotated[
        bool, typer.Option("--async", help="Use async pipeline runner for generation tasks")
    ] = False,
    reset_index: Annotated[
        bool,
        typer.Option("--reset-index", help="Delete embedding-dedup index dir(s) before running"),
    ] = False,
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version_callback, is_eager=True),
    ] = None,
) -> None:
    """Run a CuratorKIT data pipeline from a YAML config file."""
    from curatorkit.config import PipelineConfig

    if not pipeline_yaml.exists():
        typer.echo(f"Error: config file not found: {pipeline_yaml}", err=True)
        raise typer.Exit(1)

    try:
        config = PipelineConfig.from_yaml(pipeline_yaml)
    except Exception as e:
        typer.echo(f"Error: invalid pipeline config: {e}", err=True)
        raise typer.Exit(1)

    config_hash = hashlib.sha256(pipeline_yaml.read_bytes()).hexdigest()[:16]

    if verbose:
        typer.echo(f"Pipeline: {config.name} v{config.version}")
        typer.echo(f"Config hash: {config_hash}")

    if dry_run:
        _print_dry_run_plan(config, output_dir)
        raise typer.Exit(0)

    # Optional reset of any embedding-dedup persistent indices before run
    if reset_index:
        import shutil

        for n in config.normalizers:
            if n.type == "embedding_dedup":
                idx = Path(n.embedding_index_dir)
                if idx.exists():
                    if verbose:
                        typer.echo(f"Resetting embedding index: {idx}")
                    shutil.rmtree(idx)

    splitting = bool(getattr(config, "output_split", None))
    steps, reward_refiner = _build_steps(config, verbose, include_exporters=not splitting)
    output_dir.mkdir(parents=True, exist_ok=True)

    from curatorkit.exporters import EXPORTERS
    from curatorkit.manifest import (
        DatasetCardGenerator,
        ProvenanceManifest,
        build_provenance,
        dataset_input,
        step_models,
    )
    from curatorkit.pipeline import Pipeline

    # Attach a PipelineDiagnostics accumulator if the diagnostic probe is enabled
    diagnostics = None
    if config.diagnostic is not None and config.diagnostic.enable_probe:
        try:
            from curatorkit.diagnostic.diagnostics import PipelineDiagnostics

            diagnostics = PipelineDiagnostics()
        except ImportError:
            diagnostics = None

    pipeline = Pipeline(steps, output_dir=output_dir, diagnostics=diagnostics)

    if verbose:
        mode = "async" if use_async else "sync"
        typer.echo(f"Running pipeline ({mode})...")

    if use_async:
        import asyncio

        result = asyncio.run(pipeline.run_async())
    else:
        result = pipeline.run()

    # Reward refiner — post-pipeline recovery, same as Curator.run()'s handling
    # of CuratorConfig.enable_reward_refiner.
    if reward_refiner is not None:
        reward_rejects = [r for r in result.rejected if r.rejecting_step == "RewardGate"]
        if reward_rejects:
            recovered, still_rejected = reward_refiner.refine(reward_rejects)
            result.passed.extend(recovered)
            result.rejected = [
                r for r in result.rejected if r.rejecting_step != "RewardGate"
            ] + still_rejected

    # Write diagnostic_summary.json when diagnostics were collected
    if result.diagnostics is not None:
        result.diagnostics.write_summary(output_dir / "diagnostic_summary.json")

    # Output split — shuffle accepted samples and export each split to a subdir
    if splitting:
        from curatorkit.splits import split_samples, warn_on_leakage

        split_def = config.output_split
        total_frac = sum(split_def.values())
        if abs(total_frac - 1.0) > 1e-6:
            typer.echo(
                f"Error: output_split fractions sum to {total_frac:.4f}, must be 1.0",
                err=True,
            )
            raise typer.Exit(1)

        group_key = getattr(config, "output_split_group", None)
        splits = split_samples(
            result.passed,
            split_def,
            seed=getattr(config, "output_split_seed", 42),
            group_key=group_key,
        )
        if group_key:
            warn_on_leakage(
                splits,
                group_key,
                near_dup_threshold=getattr(config, "output_split_near_dup_threshold", 0.8),
            )
        for split_name, rows in splits.items():
            split_dir = output_dir / split_name
            split_dir.mkdir(parents=True, exist_ok=True)
            for e in config.exporters:
                cls = EXPORTERS.get(e.type)
                if cls:
                    cls().export(rows, split_dir)
            if verbose:
                typer.echo(f"  {split_name}: {len(rows):,} samples → {split_dir}/")

    provenance = build_provenance(
        method=",".join(g.type for g in config.generators) or "curate",
        inputs=[dataset_input(r.path, r.hf_subset) for r in config.readers if r.path],
        params={
            **step_models(steps),
            "export_formats": [e.type for e in config.exporters],
            "output_split": config.output_split,
            "output_split_group": getattr(config, "output_split_group", None),
            "output_split_near_dup_threshold": getattr(config, "output_split_near_dup_threshold", 0.8),
            "pipeline_config_hash": config_hash,
        },
    )
    manifest_builder = ProvenanceManifest(
        result=result,
        pipeline_config_hash=config_hash,
        output_dir=output_dir,
        provenance=provenance,
    )
    manifest_path = manifest_builder.write()
    sidecar_path = manifest_builder.write_rejected_sidecar()
    output_files = [manifest_path, sidecar_path, output_dir / "lexsi_provenance.json"] + [
        output_dir / cls.filename
        for cls in EXPORTERS.values()
        if (output_dir / cls.filename).exists()
    ]
    checksums_path = manifest_builder.write_checksums(output_files)

    manifest_data = manifest_builder.build()
    card_gen = DatasetCardGenerator()
    card_path = card_gen.generate(
        manifest_data, output_dir, pipeline_name=config.name, write_readme=config.write_hf_readme
    )

    if verbose:
        typer.echo(f"Passed:   {len(result.passed)}")
        typer.echo(f"Rejected: {len(result.rejected)}")
        typer.echo(f"Wall clock: {result.wall_clock_seconds:.2f}s")

    typer.echo(f"Output written to: {output_dir}/")
    typer.echo(f"  manifest.json   — {manifest_path}")
    typer.echo(f"  rejected.jsonl  — {sidecar_path}")
    typer.echo(f"  dataset_card.md — {card_path}")
    if config.write_hf_readme:
        typer.echo(f"  README.md       — {output_dir / 'README.md'} (load_dataset config card)")
    typer.echo(f"  checksums.txt   — {checksums_path}")
    if result.diagnostics is not None:
        typer.echo(f"  diagnostic_summary.json — {output_dir / 'diagnostic_summary.json'}")


# ---------------------------------------------------------------------------
# Dry-run plan printer
# ---------------------------------------------------------------------------


def _print_dry_run_plan(config: object, output_dir: Path) -> None:
    from curatorkit.config import PipelineConfig

    assert isinstance(config, PipelineConfig)

    typer.echo("\n=== DRY RUN — execution plan ===\n")
    typer.echo(f"Pipeline: {config.name} v{config.version}")
    typer.echo(f"Output dir: {output_dir}\n")

    if config.llm:
        typer.echo(
            f"LLM: {config.llm.model} (temp={config.llm.temperature}, "
            f"concurrency={config.llm.concurrency})"
        )

    if config.diagnostic and config.diagnostic.enable_probe:
        typer.echo(
            f"Diagnostic probe: enabled "
            f"(temperatures={config.diagnostic.probe_temperatures}, "
            f"score_split={config.diagnostic.score_split})"
        )

    typer.echo("\nSteps (in order):")

    step_num = 1
    for r in config.readers:
        typer.echo(f"  {step_num}. Reader: {r.type} <- {r.path or '?'}")
        typer.echo(f"       format: {r.format}  detection_sample_size: {r.detection_sample_size}")
        if r.type == "pdf" and r.output_mode != "chunk":
            typer.echo(f"       output_mode: {r.output_mode} (LLM generation per chunk)")
        if r.field_mapping:
            typer.echo(f"       field_mapping: {r.field_mapping}")
        step_num += 1

    if config.max_samples is not None:
        typer.echo(f"  {step_num}. MaxSamplesTruncator(max_samples={config.max_samples})")
        step_num += 1

    for g in config.gates:
        if g.type == "schema":
            typer.echo(f"  {step_num}. Gate: schema (min={g.min_tokens}, max={g.max_tokens})")
        elif g.type == "hallucination":
            typer.echo(f"  {step_num}. Gate: hallucination (threshold={g.hallucination_threshold})")
        elif g.type == "reward":
            typer.echo(
                f"  {step_num}. Gate: reward (threshold={g.reward_threshold}, "
                f"dims={g.reward_dimensions})"
            )
        elif g.type == "fidelity":
            typer.echo(
                f"  {step_num}. Gate: fidelity (threshold={g.fidelity_threshold}, "
                f"mode={g.fidelity_mode}, source_field={g.fidelity_source_field})"
            )
        elif g.type == "diversity":
            typer.echo(
                f"  {step_num}. Gate: diversity (threshold={g.similarity_threshold}, "
                f"model={g.embedding_model})"
            )
        elif g.type == "secrets":
            typer.echo(
                f"  {step_num}. Gate: secrets (code_corpus_mode={g.secrets_code_corpus_mode})"
            )
        elif g.type == "toxicity":
            typer.echo(
                f"  {step_num}. Gate: toxicity "
                f"(pass={g.toxicity_classifier_pass_threshold}, "
                f"reject={g.toxicity_classifier_reject_threshold})"
            )
        elif g.type == "guard":
            typer.echo(
                f"  {step_num}. Gate: guard (model={g.guard_model}, "
                f"only_unscreened={g.guard_only_unscreened})"
            )
        step_num += 1

    for gen in config.generators:
        typer.echo(f"  {step_num}. Generator: {gen.type}")
        if gen.type == "qa":
            typer.echo(f"       num_questions={gen.num_questions}, difficulty={gen.difficulty}")
        elif gen.type == "grpo":
            typer.echo(f"       num_responses={gen.num_responses}, score={gen.score_responses}")
        step_num += 1

    for n in config.normalizers:
        typer.echo(f"  {step_num}. Normalizer: {n.type}")
        step_num += 1

    for e in config.exporters:
        typer.echo(f"  {step_num}. Exporter: {e.type}")
        step_num += 1

    if getattr(config, "output_split", None):
        typer.echo(f"\nOutput split: {config.output_split}  → subdirs per split")
    typer.echo("\nAlways emitted: manifest.json, dataset_card.md, rejected.jsonl, checksums.txt")
    typer.echo("\n=== END DRY RUN ===\n")


# ---------------------------------------------------------------------------
# LLM builder helper
# ---------------------------------------------------------------------------


def _pick(*values):
    """Return the first value that is not None — cascade-resolution helper."""
    for v in values:
        if v is not None:
            return v
    return None


def _mid_tier(config: object, role: str) -> object:
    """Return the generator_llm/judge_llm mid-tier bucket, or an empty override if unset."""
    from curatorkit.config import LLMOverrideConfig

    bucket = config.generator_llm if role == "generation" else config.judge_llm
    return bucket or LLMOverrideConfig()


def _as_override(override, config: object) -> object:
    """Coerce a bare model-name string (legacy) or None into an LLMOverrideConfig."""
    from curatorkit.config import LLMOverrideConfig

    if isinstance(override, str):
        return LLMOverrideConfig(model=override)
    if override is None:
        return LLMOverrideConfig()
    return override


def _build_llm(
    override: object,
    config: object,
    role: str = "generation",
    role_defaults: dict | None = None,
) -> object:
    """Build an LLM backend via the 3-tier cascade: override -> mid-tier bucket -> role default/global.

    `override` may be a bare model-name string (legacy `*_llm_model` fields),
    an `LLMOverrideConfig`, or None. `role` is "generation" or "judging" and
    selects the mid-tier bucket (`config.generator_llm` / `config.judge_llm`).
    `role_defaults` is an optional {"temperature": ..., "max_tokens": ...}
    dict (see `curatorkit.curator._ROLE_DEFAULT_LLM_PARAMS`) used as the
    terminal fallback for temperature/max_tokens only — every other field
    falls back to the global `llm:` block.
    """
    from curatorkit.config import LLMConfig, PipelineConfig
    from curatorkit.llm.litellm import LiteLLMBackend

    assert isinstance(config, PipelineConfig)
    llm_cfg = config.llm or LLMConfig()
    override = _as_override(override, config)
    mid = _mid_tier(config, role)
    defaults = role_defaults or {}

    effective_model = _pick(override.model, mid.model, llm_cfg.model)
    temperature = _pick(override.temperature, mid.temperature, defaults.get("temperature"), llm_cfg.temperature)
    max_tokens = _pick(override.max_tokens, mid.max_tokens, defaults.get("max_tokens"), llm_cfg.max_tokens)
    timeout = _pick(override.timeout, mid.timeout, llm_cfg.timeout)
    max_retries = _pick(override.max_retries, mid.max_retries, llm_cfg.max_retries)
    drop_params = _pick(override.drop_params, mid.drop_params, llm_cfg.drop_params)
    extra_body = _pick(override.extra_body, mid.extra_body, llm_cfg.extra_body)
    api_base = _pick(override.api_base, mid.api_base, llm_cfg.api_base)
    api_key = _pick(override.api_key, mid.api_key, llm_cfg.api_key)

    # Route Ollama models to the Ollama backend
    if effective_model.startswith("ollama/") or effective_model.startswith("ollama_chat/"):
        from curatorkit.llm.ollama import OllamaBackend

        return OllamaBackend(
            model=effective_model.split("/", 1)[1],
            base_url=api_base or "http://localhost:11434",
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            max_retries=max_retries,
            retry_after_max=llm_cfg.retry_after_max,
        )

    return LiteLLMBackend(
        model=effective_model,
        temperature=temperature,
        max_tokens=max_tokens,
        api_key=api_key,
        api_base=api_base,
        timeout=timeout,
        max_retries=max_retries,
        retry_after_max=llm_cfg.retry_after_max,
        drop_params=drop_params,
        extra_body=extra_body or None,
    )


def _resolve_concurrency(override: object, config: object, role: str = "generation", default: int = 10) -> int:
    """Resolve a role's executor concurrency: override -> mid-tier bucket -> default."""
    override = _as_override(override, config)
    mid = _mid_tier(config, role)
    return _pick(override.concurrency, mid.concurrency, default)


# ---------------------------------------------------------------------------
# Step builder — all reader/gate/normalizer/generator/exporter types wired
# ---------------------------------------------------------------------------


def _build_steps(config: object, verbose: bool, include_exporters: bool = True) -> tuple[list, object | None]:
    """Build the pipeline step list. Returns (steps, reward_refiner) — reward_refiner is
    a RewardRefiner instance when `enable_reward_refiner` is set on a reward gate, else
    None. It runs post-pipeline (see the `run` command), same as Curator.run()'s handling
    of CuratorConfig.enable_reward_refiner."""
    from curatorkit.config import PipelineConfig
    from curatorkit.connectors.csv_reader import CSVReader
    from curatorkit.connectors.huggingface import HuggingFaceReader
    from curatorkit.connectors.json_reader import JSONReader
    from curatorkit.connectors.jsonl import JSONLReader
    from curatorkit.connectors.parquet_reader import ParquetReader
    from curatorkit.exporters import EXPORTERS
    from curatorkit.gates.schema import SchemaGate
    from curatorkit.normalizers.clean import TextCleaner
    from curatorkit.normalizers.dedup import ExactDeduplicator, MinHashDeduplicator
    from curatorkit.normalizers.sample import StratifiedSampler

    assert isinstance(config, PipelineConfig)
    steps = []
    reward_refiner = None

    # ---- Readers ----
    for r in config.readers:
        common = dict(
            field_mapping=r.field_mapping,
            format=r.format,
            source_uri=r.source_uri,
            preprocessing_fn=r.preprocessing_fn,
            detection_sample_size=r.detection_sample_size,
        )

        if r.type == "jsonl":
            steps.append(JSONLReader(path=r.path, **common))
        elif r.type == "json":
            steps.append(JSONReader(path=r.path, data_key=r.json_data_key, **common))
        elif r.type == "csv":
            steps.append(
                CSVReader(
                    path=r.path,
                    delimiter=r.csv_delimiter,
                    parse_json_cells=r.csv_parse_json_cells,
                    **common,
                )
            )
        elif r.type == "parquet":
            steps.append(
                ParquetReader(
                    path=r.path,
                    columns=r.parquet_columns,
                    batch_size=r.parquet_batch_size,
                    **common,
                )
            )
        elif r.type == "huggingface":
            hf_common = {k: v for k, v in common.items() if k != "source_uri"}
            steps.append(
                HuggingFaceReader(
                    dataset_name=str(r.path) if r.path else "",
                    split=r.hf_split,
                    subset=r.hf_subset,
                    streaming=r.hf_streaming,
                    token=r.hf_token,
                    columns=r.hf_columns,
                    source_uri=r.source_uri,
                    **hf_common,
                )
            )
        elif r.type == "pdf":
            from curatorkit.connectors.pdf import PDFReader

            llm_cfg = config.llm
            steps.append(
                PDFReader(
                    path=r.path,
                    chunk_strategy=r.chunk_strategy,
                    chunk_max_tokens=r.chunk_max_tokens,
                    chunk_overlap_tokens=r.chunk_overlap_tokens,
                    extract_tables=r.extract_tables,
                    ocr=r.ocr,
                    min_section_tokens=r.min_section_tokens,
                    output_mode=r.output_mode,
                    llm_model=r.llm_model or (llm_cfg.model if llm_cfg else None),
                    llm_temperature=llm_cfg.temperature if llm_cfg else 0.7,
                    llm_max_tokens=llm_cfg.max_tokens if llm_cfg else 1024,
                    llm_api_key=llm_cfg.api_key if llm_cfg else None,
                )
            )

    # ---- Max samples cap (immediately after readers) ----
    if config.max_samples is not None:
        from curatorkit.normalizers.truncate import MaxSamplesTruncator

        steps.append(MaxSamplesTruncator(config.max_samples))

    # ---- Gates (first pass — schema gate typically comes before generators) ----
    for g in config.gates:
        if g.type == "schema":
            steps.append(
                SchemaGate(
                    required_fields=g.required_fields,
                    min_tokens=g.min_tokens,
                    max_tokens=g.max_tokens,
                    use_tiktoken=g.use_tiktoken,
                    enforce_task_types=g.enforce_task_types or None,
                )
            )

    # ---- Cleaning normalizers (dedup + clean, before generation) ----
    for n in config.normalizers:
        if n.type == "exact_dedup":
            steps.append(ExactDeduplicator(ignore_for_dedup=n.ignore_for_dedup or None))
        elif n.type == "minhash_dedup":
            steps.append(
                MinHashDeduplicator(
                    threshold=n.minhash_threshold,
                    ngram=n.minhash_ngram,
                    num_perm=n.minhash_num_perm,
                    seed=n.minhash_seed,
                    ignore_for_dedup=n.ignore_for_dedup or None,
                )
            )
        elif n.type == "text_cleaner":
            steps.append(
                TextCleaner(
                    transforms=n.transforms,
                    fields=n.clean_fields or None,
                )
            )
        elif n.type == "pii_pseudonymizer":
            from curatorkit.hygiene.pii import PIIPseudonymizer

            steps.append(
                PIIPseudonymizer(
                    entity_types=n.pii_entity_types or None,
                    fields=n.pii_fields or None,
                    score_threshold=n.pii_score_threshold,
                    faker_seed=n.pii_faker_seed,
                    language=n.pii_language,
                    nlp_engine=n.pii_nlp_engine,
                    spacy_model=n.pii_spacy_model,
                    transformer_model=n.pii_transformer_model,
                    stanza_model=n.pii_stanza_model,
                    ner_model_configuration=n.pii_ner_model_configuration,
                )
            )

    # ---- Data hygiene gates (SecretsGate, ToxicityGate — before generation) ----
    for g in config.gates:
        if g.type == "secrets":
            from curatorkit.hygiene.secrets import (
                _PLUGIN_KEYWORD,
                _PLUGINS_BASE,
                SecretsGate,
            )

            plugins = [
                {**p, "limit": g.secrets_hex_limit}
                if p["name"] == "HexHighEntropyString"
                else {**p, "limit": g.secrets_base64_limit}
                if p["name"] == "Base64HighEntropyString"
                else p
                for p in _PLUGINS_BASE
            ]
            if g.secrets_code_corpus_mode:
                plugins.append(_PLUGIN_KEYWORD)
            steps.append(
                SecretsGate(
                    fields=g.secrets_fields or None,
                    plugins=plugins,
                )
            )
        elif g.type == "toxicity":
            from curatorkit.curator import _ROLE_DEFAULT_LLM_PARAMS
            from curatorkit.hygiene.toxicity import ToxicityGate

            _tox_override = g.toxicity_llm or g.toxicity_llm_model
            tox_llm = (
                _build_llm(_tox_override, config, role="judging", role_defaults=_ROLE_DEFAULT_LLM_PARAMS["toxicity"])
                if _tox_override
                else None
            )
            steps.append(
                ToxicityGate(
                    classifier_pass_threshold=g.toxicity_classifier_pass_threshold,
                    classifier_reject_threshold=g.toxicity_classifier_reject_threshold,
                    detoxify_model=g.toxicity_detoxify_model,
                    llm=tox_llm,
                    llm_reject_threshold=g.toxicity_llm_reject_threshold,
                    text_field=g.toxicity_text_field,
                    device=g.toxicity_device,
                )
            )
        elif g.type == "guard":
            from curatorkit.hygiene.guard import GuardModelGate

            steps.append(
                GuardModelGate(
                    model=g.guard_model,
                    revision=g.guard_revision,
                    text_field=g.guard_text_field,
                    only_unscreened=g.guard_only_unscreened,
                    reject_controversial=g.guard_reject_controversial,
                    on_parse_error=g.guard_on_parse_error,
                    batch_size=g.guard_batch_size,
                    device=g.guard_device,
                    max_new_tokens=g.guard_max_new_tokens,
                    content_parts=g.guard_content_parts,
                )
            )

    # ---- Generation tasks ----
    for gen in config.generators:
        llm = _build_llm(gen.llm or gen.llm_model, config, role="generation")
        concurrency = _resolve_concurrency(gen.llm or gen.llm_model, config, role="generation", default=config.llm.concurrency if config.llm else 10)

        if gen.type == "qa":
            from curatorkit.generators.qa_generator import QAGenerationTask

            steps.append(
                QAGenerationTask(
                    llm=llm,
                    prompt_template=gen.prompt_template,
                    table_prompt_template=gen.table_prompt_template,
                    num_questions=gen.num_questions,
                    difficulty=gen.difficulty,
                    concurrency=concurrency,
                )
            )
        elif gen.type == "evol_instruct":
            from curatorkit.generators.evol_instruct import EvolInstructTask

            steps.append(
                EvolInstructTask(
                    llm=llm,
                    prompt_template=gen.prompt_template,
                    answer_prompt_template=gen.answer_prompt_template,
                    num_evolutions=gen.num_evolutions,
                    strategies=gen.strategies,
                    generate_answers=gen.generate_answers,
                    concurrency=concurrency,
                )
            )
        elif gen.type == "preference":
            from curatorkit.generators.preference_gen import PreferenceGenerationTask

            steps.append(
                PreferenceGenerationTask(
                    llm=llm,
                    prompt_template=gen.prompt_template,
                    chosen_prompt=gen.chosen_prompt_template,
                    rejected_prompt=gen.rejected_prompt_template,
                    mode=gen.preference_mode,
                    concurrency=concurrency,
                    rejected_temperature_offset=gen.rejected_temperature_offset,
                )
            )
        elif gen.type == "grpo":
            from curatorkit.curator import _ROLE_DEFAULT_LLM_PARAMS
            from curatorkit.generators.grpo_rollout import GRPORolloutTask

            scoring_llm = (
                _build_llm(gen.grpo_scoring_llm, config, role="judging", role_defaults=_ROLE_DEFAULT_LLM_PARAMS["grpo_scoring"])
                if gen.score_responses
                else None
            )
            steps.append(
                GRPORolloutTask(
                    llm=llm,
                    scoring_llm=scoring_llm,
                    response_prompt=gen.prompt_template,
                    num_responses=gen.num_responses,
                    score_responses=gen.score_responses,
                    temperature_spread=gen.temperature_spread,
                    concurrency=concurrency,
                )
            )
        elif gen.type == "adversarial_preference":
            from curatorkit.generators.adversarial_preference import AdversarialPreferenceTask

            steps.append(
                AdversarialPreferenceTask(
                    llm=llm,
                    num_questions=gen.num_questions,
                    injection_rate=gen.injection_rate,
                    injection_types=gen.injection_types or None,
                    seed=gen.injection_seed,
                    faithful_prompt_template=gen.prompt_template,
                    adversarial_prompt_template=gen.adversarial_prompt_template,
                    difficulty=gen.difficulty,
                    concurrency=concurrency,
                    adversarial_temperature=gen.adversarial_temperature,
                    naive_rejected_temperature=gen.naive_rejected_temperature,
                )
            )
        elif gen.type == "adversarial_qa":
            from curatorkit.generators.adversarial_qa_generator import AdversarialQAGenerationTask

            steps.append(
                AdversarialQAGenerationTask(
                    llm=llm,
                    num_questions=gen.num_questions,
                    injection_rate=gen.injection_rate,
                    injection_types=gen.injection_types or None,
                    seed=gen.injection_seed,
                    difficulty=gen.difficulty,
                    high_temp=gen.high_temp,
                    concurrency=concurrency,
                )
            )
        elif gen.type == "multiturn":
            from curatorkit.generators.multiturn_gen import MultiTurnTask

            steps.append(
                MultiTurnTask(
                    llm=llm,
                    num_turns=gen.num_turns,
                    prompt_template=gen.prompt_template,
                    include_context=gen.include_context,
                    concurrency=concurrency,
                )
            )
        elif gen.type == "cot":
            from curatorkit.generators.cot_generator import ChainOfThoughtTask

            steps.append(
                ChainOfThoughtTask(
                    llm=llm,
                    mode=gen.cot_mode,
                    prompt_template=gen.prompt_template,
                    cot_marker=gen.cot_marker,
                    concurrency=concurrency,
                )
            )

    # ---- Quality gates (after generation) ----
    for g in config.gates:
        if g.type == "hallucination":
            from curatorkit.curator import _ROLE_DEFAULT_LLM_PARAMS
            from curatorkit.gates.hallucination import HallucinationGate

            _hall_override = g.hallucination_llm or g.hallucination_llm_model
            llm = _build_llm(_hall_override, config, role="judging", role_defaults=_ROLE_DEFAULT_LLM_PARAMS["hallucination"])
            gate = HallucinationGate(
                llm=llm,
                threshold=g.hallucination_threshold,
                prompt_template=g.hallucination_prompt_template,
                skip_if_no_context=g.skip_if_no_context,
                concurrency=_resolve_concurrency(_hall_override, config, role="judging", default=16),
                on_judge_error=g.on_judge_error,
            )
            # ── Attach diagnostic probe if configured ───────────────────
            if config.diagnostic is not None and config.diagnostic.enable_probe:
                from curatorkit.diagnostic.probe import DiagnosticProbe

                _probe_override = (
                    config.diagnostic.probe_llm
                    or config.diagnostic.probe_generator_model
                    or _hall_override
                )
                probe_llm = _build_llm(
                    _probe_override, config, role="generation", role_defaults=_ROLE_DEFAULT_LLM_PARAMS["probe"]
                )
                gate.probe = DiagnosticProbe(
                    generator_llm=probe_llm,
                    gate=gate,
                    temperatures=config.diagnostic.probe_temperatures,
                    score_split=config.diagnostic.score_split,
                    extra_templates=config.diagnostic.extra_templates or None,
                    concurrency=_resolve_concurrency(_probe_override, config, role="generation", default=32),
                )
            steps.append(gate)
        elif g.type == "reward":
            from curatorkit.curator import _ROLE_DEFAULT_LLM_PARAMS
            from curatorkit.gates.reward import RewardGate

            _reward_override = g.reward_llm or g.reward_llm_model
            llm = _build_llm(_reward_override, config, role="judging", role_defaults=_ROLE_DEFAULT_LLM_PARAMS["reward"])
            reward_gate = RewardGate(
                llm=llm,
                threshold=g.reward_threshold,
                dimensions=g.reward_dimensions,
                prompt_template=g.reward_prompt_template,
                store_score_in_label=g.store_score_in_label,
                concurrency=_resolve_concurrency(_reward_override, config, role="judging", default=16),
                on_judge_error=g.on_judge_error,
            )
            if g.enable_reward_refiner:
                from curatorkit.diagnostic.reward_refine import RewardRefiner

                refiner_llm = _build_llm(
                    g.refiner_llm, config, role="generation", role_defaults=_ROLE_DEFAULT_LLM_PARAMS["refiner"]
                )
                reward_refiner = RewardRefiner(
                    generator_llm=refiner_llm,
                    reward_gate=reward_gate,
                    refine_prompt_template=g.reward_refine_prompt_template,
                    instruction_refine_template=g.reward_instruction_refine_template,
                    concurrency=_resolve_concurrency(g.refiner_llm, config, role="generation", default=32),
                )
            steps.append(reward_gate)
        elif g.type == "fidelity":
            from curatorkit.curator import _ROLE_DEFAULT_LLM_PARAMS
            from curatorkit.gates.fidelity import FidelityGate

            if g.fidelity_llm is not None:
                _fid_override = (
                    g.fidelity_llm.model_copy(update={"model": g.fidelity_llm_model})
                    if not g.fidelity_llm.model and g.fidelity_llm_model
                    else g.fidelity_llm
                )
            else:
                _fid_override = g.fidelity_llm_model
            _has_explicit_fid_model = bool(
                (g.fidelity_llm and g.fidelity_llm.model) or g.fidelity_llm_model
            )
            _has_fid_model = bool(
                _has_explicit_fid_model
                or (config.judge_llm and config.judge_llm.model)
                or (config.generator_llm and config.generator_llm.model)
                or (config.llm and config.llm.model)
            )
            _want_llm = g.fidelity_mode in ("judge", "back_translate") or (
                g.fidelity_mode == "auto"
                and (_has_explicit_fid_model or not g.fidelity_back_translation_field)
            )
            _fid_llm = (
                _build_llm(
                    _fid_override,
                    config,
                    role="judging",
                    role_defaults=_ROLE_DEFAULT_LLM_PARAMS["fidelity"],
                )
                if _want_llm and _has_fid_model
                else None
            )
            steps.append(
                FidelityGate(
                    threshold=g.fidelity_threshold,
                    source_field=g.fidelity_source_field,
                    target_field=g.fidelity_target_field,
                    back_translation_field=g.fidelity_back_translation_field,
                    mode=g.fidelity_mode,
                    llm=_fid_llm,
                    source_language=g.fidelity_source_language,
                    target_language=g.fidelity_target_language,
                    prompt_template=g.fidelity_prompt_template,
                    back_translate_prompt_template=g.fidelity_back_translate_prompt_template,
                    skip_if_no_source=g.fidelity_skip_if_no_source,
                    reject_identical=g.fidelity_reject_identical,
                    store_score_in_label=g.fidelity_store_score,
                    concurrency=_resolve_concurrency(
                        _fid_override,
                        config,
                        role="judging",
                        default=config.llm.concurrency if config.llm else 16,
                    ),
                    on_judge_error=g.on_judge_error,
                )
            )
        elif g.type == "diversity":
            from curatorkit.gates.diversity import DiversityGate

            steps.append(
                DiversityGate(
                    embedding_model=g.embedding_model,
                    similarity_threshold=g.similarity_threshold,
                    text_field=g.diversity_text_field,
                    coverage_field=g.coverage_field,
                    device=g.embedding_device,
                    batch_size=g.embedding_batch_size,
                )
            )

    # ---- Embedding dedup (after quality gates) ----
    for n in config.normalizers:
        if n.type == "embedding_dedup":
            from curatorkit.normalizers.embedding_dedup import EmbeddingDeduplicator

            steps.append(
                EmbeddingDeduplicator(
                    index_dir=n.embedding_index_dir,
                    model=n.embedding_model,
                    threshold=n.embedding_threshold,
                    text_field=n.embedding_text_field,
                    device=n.embedding_device,
                    batch_size=n.embedding_batch_size,
                    ignore_for_dedup=n.ignore_for_dedup or None,
                )
            )

    # ---- Stratified sampler (always after generation and filtering) ----
    for n in config.normalizers:
        if n.type == "stratified_sampler":
            steps.append(
                StratifiedSampler(
                    category_field=n.category_field,
                    target_distribution=n.target_distribution,
                    seed=n.sampler_seed,
                )
            )

    # ---- Exporters (skipped when output_split is set — handled post-pipeline) ----
    if include_exporters:
        for e in config.exporters:
            if e.type in EXPORTERS:
                steps.append(EXPORTERS[e.type]())

    return steps, reward_refiner


@app.command("setup-pdf")
def setup_pdf(
    check: Annotated[
        bool,
        typer.Option("--check", help="Verify mineru is installed and importable."),
    ] = False,
) -> None:
    """Verify MinerU is installed for PDF extraction.

    With mineru 3.x, model weights are downloaded automatically on first use.
    No manual setup is needed — just install the package.

    \b
    Examples:
      pip install "curatorkit[pdf]"   # PDF extraction support
      curatorkit setup-pdf --check    # Verify installation
    """
    from curatorkit.tools.setup_mineru import validate_setup

    ok, missing = validate_setup()
    if ok:
        typer.echo("MinerU is installed. Model weights download automatically on first PDF parse.")
    else:
        typer.echo("MinerU is not installed.", err=True)
        typer.echo("\nFix:", err=True)
        typer.echo('  pip install "curatorkit[pdf]"', err=True)
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
