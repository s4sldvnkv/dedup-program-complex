"""CLI entry point.

Commands:
  dedup run    -- deduplicate a file of vulnerability records (default)
  dedup train  -- train / retrain the ML classifier on labelled pairs
  dedup eval   -- evaluate a saved model on a labelled dataset
"""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path
from typing import Any

import click
import yaml
from pydantic import ValidationError

from dedup.models import VulnerabilityRecord
from dedup.pipeline import DeduplicationPipeline

logger = logging.getLogger("dedup.cli")


# ── Shared helpers ─────────────────────────────────────────────────────────────

def _load_config(config_path: Path | None) -> dict[str, Any]:
    if config_path is None:
        default = Path(__file__).parent.parent.parent / "config" / "config.yaml"
        if default.exists():
            config_path = default
        else:
            return {}
    with config_path.open() as fh:
        return yaml.safe_load(fh) or {}


def _load_records(
    input_path: Path,
) -> tuple[list[VulnerabilityRecord], list[dict[str, Any]]]:
    raw = input_path.read_text(encoding="utf-8").strip()
    items = json.loads(raw) if raw.startswith("[") else [
        json.loads(line) for line in raw.splitlines() if line.strip()
    ]
    records: list[VulnerabilityRecord] = []
    quarantine: list[dict[str, Any]] = []
    for item in items:
        try:
            records.append(VulnerabilityRecord.model_validate(item))
        except (ValidationError, Exception) as exc:
            quarantine.append({"raw": item, "error": str(exc)})
            logger.warning("Quarantined record: %s", exc)
    return records, quarantine


# ── CLI group ─────────────────────────────────────────────────────────────────

@click.group()
def main() -> None:
    """Dedup Complex — vulnerability report deduplication tool."""


# ── dedup run ─────────────────────────────────────────────────────────────────

@main.command("run")
@click.option("--input", "-i", "input_path",
              type=click.Path(exists=True, path_type=Path), required=True,
              help="Input JSON file (array or NDJSON).")
@click.option("--output", "-o", "output_path",
              type=click.Path(path_type=Path), required=True,
              help="Output JSON file.")
@click.option("--config", "-c", "config_path",
              type=click.Path(exists=True, path_type=Path), default=None,
              help="Config YAML (defaults to config/config.yaml).")
@click.option("--verbose", "-v", is_flag=True, default=False)
def cmd_run(input_path: Path, output_path: Path, config_path: Path | None, verbose: bool) -> None:
    """Deduplicate vulnerability records."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    cfg = _load_config(config_path)
    pipeline = DeduplicationPipeline.from_config(cfg)

    click.echo(f"Loading records from {input_path} …")
    records, quarantine = _load_records(input_path)
    click.echo(f"  Valid: {len(records)}, Quarantined: {len(quarantine)}")

    result = pipeline.run(records, quarantine=quarantine)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(result.model_dump(mode="json"), fh, indent=2, ensure_ascii=False)

    click.echo(
        f"Done. Input={result.total_input}, Unique≈{result.total_unique}, "
        f"Duplicates={result.total_duplicates}, NeedsReview={result.needs_review_count}, "
        f"Time={result.processing_time_seconds:.2f}s"
    )
    click.echo(f"Output written to {output_path}")

    if quarantine:
        qpath = output_path.with_suffix(".quarantine.json")
        with qpath.open("w", encoding="utf-8") as fh:
            json.dump(quarantine, fh, indent=2, ensure_ascii=False)
        click.echo(f"Quarantine log: {qpath}")

    sys.exit(0)


# ── dedup train ───────────────────────────────────────────────────────────────

@main.command("train")
@click.option("--dataset", "-d", "dataset_path",
              type=click.Path(exists=True, path_type=Path), required=True,
              help="Labelled pairs JSON / NDJSON or directory of JSONs.")
@click.option("--output", "-o", "output_path",
              type=click.Path(path_type=Path),
              default="models/trained/classifier.pkl",
              show_default=True,
              help="Where to save the trained model.")
@click.option("--threshold", default=0.85, show_default=True,
              help="ML decision threshold.")
@click.option("--no-cv", "skip_cv", is_flag=True, default=False,
              help="Skip cross-validation (faster).")
@click.option("--verbose", "-v", is_flag=True, default=False)
def cmd_train(
    dataset_path: Path,
    output_path: Path,
    threshold: float,
    skip_cv: bool,
    verbose: bool,
) -> None:
    """Train the duplicate classifier on labelled pairs."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    from dedup.train import TrainingPipeline

    click.echo(f"Loading labelled pairs from {dataset_path} …")
    tp = TrainingPipeline(ml_threshold=threshold)
    result = tp.fit_from_file(
        dataset_path,
        save_path=output_path,
        evaluate_cv=not skip_cv,
    )

    m = result.metrics
    click.echo(f"\nTraining complete ({result.n_pairs} pairs, {result.n_positive} positive)")
    if result.cv_f1_mean > 0:
        click.echo(f"  CV F1:       {result.cv_f1_mean:.4f} ± {result.cv_f1_std:.4f}")
    click.echo(f"  F1 (train):  {m.classification.f1:.4f}")
    click.echo(f"  Precision:   {m.classification.precision:.4f}")
    click.echo(f"  Recall:      {m.classification.recall:.4f}")
    click.echo(f"  FMR:         {m.false_merge_rate:.4f}")
    click.echo(f"  FSR:         {m.false_split_rate:.4f}")
    click.echo(f"  DR:          {m.deduplication_ratio:.4f}")

    targets_ok = m.passes_targets() if result.cv_f1_mean == 0 else True
    if targets_ok:
        click.echo("\nModel saved to: " + str(output_path))
    else:
        click.echo("\nWARNING: metrics below diploma targets — consider more training data.")
        click.echo("Model saved to: " + str(output_path))

    sys.exit(0)


# ── dedup eval ────────────────────────────────────────────────────────────────

@main.command("eval")
@click.option("--dataset", "-d", "dataset_path",
              type=click.Path(exists=True, path_type=Path), required=True,
              help="Labelled pairs for evaluation.")
@click.option("--model", "-m", "model_path",
              type=click.Path(exists=True, path_type=Path), required=True,
              help="Saved model .pkl file.")
@click.option("--threshold", default=0.85, show_default=True)
@click.option("--verbose", "-v", is_flag=True, default=False)
def cmd_eval(
    dataset_path: Path,
    model_path: Path,
    threshold: float,
    verbose: bool,
) -> None:
    """Evaluate a saved classifier on a labelled dataset."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    from dedup.train import TrainingPipeline

    tp = TrainingPipeline(ml_threshold=threshold)
    result = tp.evaluate_on_file(dataset_path, model_path)
    m = result.metrics

    click.echo(f"Evaluation on {result.n_pairs} pairs ({result.n_positive} positive)")
    click.echo(f"  F1:        {m.classification.f1:.4f}")
    click.echo(f"  Precision: {m.classification.precision:.4f}")
    click.echo(f"  Recall:    {m.classification.recall:.4f}")
    click.echo(f"  FMR:       {m.false_merge_rate:.4f}")
    click.echo(f"  FSR:       {m.false_split_rate:.4f}")

    if m.passes_targets():
        click.echo("  [PASS] All diploma quality targets met.")
    else:
        click.echo("  [FAIL] Some targets not met — see metrics above.")

    sys.exit(0)
