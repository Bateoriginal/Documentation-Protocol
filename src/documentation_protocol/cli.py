"""Typer CLI for Documentation Protocol."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import typer

from documentation_protocol.connectors import load_macro_table, load_target_series
from documentation_protocol.engine import run_walk_forward_backtest
from documentation_protocol.schemas import BacktestReport, CustomerProfile
from documentation_protocol.time_utils import align_macro_to_target_dates

app = typer.Typer(
    name="docproto",
    help="Documentation Protocol — frequency-agnostic regime detection & transferable tuning.",
    add_completion=False,
)


def _append_experiment_log(report: BacktestReport, log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile_key": report.profile_key,
        "display_name": report.display_name,
        "frequency": report.frequency,
        "config": report.config.model_dump(),
        "n_steps": report.n_steps,
        "directional_accuracy": report.directional_accuracy,
        "baseline_majority_accuracy": report.baseline_majority_accuracy,
        "f1_score": report.f1_score,
        "brier_score": report.brier_score,
        "mean_regime_fstat": report.mean_regime_fstat,
        "mean_regime_duration": report.mean_regime_duration,
        "mean_log_likelihood_per_obs": report.mean_log_likelihood_per_obs,
        "composite_reward": report.composite_reward,
        "top_features": report.top_features,
        "metadata": report.metadata,
    }
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


@app.command()
def inspect(
    profile: Path = typer.Option(..., "--profile", "-p", help="Path to customer profile YAML."),
    base_dir: Path = typer.Option(Path("."), "--base-dir", help="Repository root directory."),
) -> None:
    """Inspect a customer profile's loaded target series and aligned macro features."""
    prof = CustomerProfile.from_yaml(profile)
    target = load_target_series(prof, base_dir=base_dir)
    macro = load_macro_table(prof.macro_source, base_dir=base_dir)
    valid = target.dropna(subset=["yoy_growth"])
    aligned = align_macro_to_target_dates(macro, valid.index, freq=prof.frequency)

    typer.echo(f"Profile      : {prof.profile_key} ({prof.display_name})")
    typer.echo(f"Frequency    : {prof.frequency} | Sectors: {', '.join(prof.sector_tags)}")
    typer.echo(f"Raw periods  : {len(target)} ({target.index.min().date()} -> {target.index.max().date()})")
    typer.echo(f"YoY periods  : {len(valid)} ({valid.index.min().date()} -> {valid.index.max().date()})")
    typer.echo(f"Positive YoY : {(valid['yoy_growth'] > 0).mean():.1%} | Mean YoY: {valid['yoy_growth'].mean():.2f}%")
    typer.echo(f"Macro aligned: {aligned.shape[0]} rows x {aligned.shape[1]} indicators")


@app.command()
def backtest(
    profile: Path = typer.Option(..., "--profile", "-p", help="Path to customer profile YAML."),
    test_start: Optional[str] = typer.Option(None, "--test-start", help="Optional test cutoff date (YYYY-MM-DD)."),
    test_periods: int = typer.Option(12, "--test-periods", help="Number of trailing periods if --test-start omitted."),
    base_dir: Path = typer.Option(Path("."), "--base-dir", help="Repository root directory."),
    save_log: bool = typer.Option(False, "--save-log", help="Append run summary to knowledge_base/experiments.jsonl."),
    show_steps: bool = typer.Option(False, "--show-steps", help="Print per-period forecast table."),
) -> None:
    """Run leak-free expanding-window walk-forward backtest for one customer profile."""
    prof = CustomerProfile.from_yaml(profile)
    report = run_walk_forward_backtest(
        prof,
        test_start=test_start,
        test_periods=test_periods,
        base_dir=base_dir,
    )

    typer.echo(f"\n=== {report.display_name} [{report.profile_key}] ({report.frequency}) ===")
    typer.echo(f"Test range   : {report.metadata.get('test_range')} ({report.n_steps} steps)")
    typer.echo(
        f"OOS Accuracy : {report.directional_accuracy:.1%} "
        f"(Majority baseline: {report.baseline_majority_accuracy:.1%}) | "
        f"F1: {report.f1_score:.3f} | Brier: {report.brier_score:.3f}"
    )
    typer.echo(
        f"Regimes      : F-stat={report.mean_regime_fstat:.2f} | "
        f"Avg duration={report.mean_regime_duration:.2f} | "
        f"LL/obs={report.mean_log_likelihood_per_obs:.2f}"
    )
    typer.echo(f"Reward       : {report.composite_reward:.4f}")
    typer.echo(f"Top features : {', '.join(report.top_features[:6])}")

    if show_steps:
        typer.echo("\nTarget Date | Train End  | Regime (Conf) | Pred Dir (P+) | Actual YoY | Hit")
        typer.echo("-" * 76)
        for s in report.steps:
            hit = "OK" if s.correct else "MISS"
            typer.echo(
                f"{s.target_date}  | {s.train_end} | S{s.predicted_regime} ({s.regime_confidence:4.2f})     | "
                f"{'+' if s.predicted_direction else '-'} ({s.predicted_prob_positive:4.2f})      | "
                f"{s.actual_yoy:+7.2f}%  | {hit}"
            )

    if save_log:
        log_path = base_dir / "knowledge_base" / "experiments.jsonl"
        _append_experiment_log(report, log_path)
        typer.echo(f"\nLogged run -> {log_path}")


@app.command()
def benchmark(
    profiles_dir: Path = typer.Option(Path("profiles"), "--profiles-dir", help="Directory containing profile YAMLs."),
    test_start: Optional[str] = typer.Option(None, "--test-start", help="Optional test cutoff date (YYYY-MM-DD)."),
    test_periods: int = typer.Option(12, "--test-periods", help="Number of trailing periods if --test-start omitted."),
    base_dir: Path = typer.Option(Path("."), "--base-dir", help="Repository root directory."),
    save_log: bool = typer.Option(False, "--save-log", help="Append all runs to knowledge_base/experiments.jsonl."),
) -> None:
    """Run walk-forward backtests across all customer profiles in a directory."""
    yaml_files = sorted(profiles_dir.rglob("*.yaml"))
    if not yaml_files:
        typer.echo(f"No profile YAMLs found under {profiles_dir}")
        raise typer.Exit(code=1)

    header = (
        f"{'Profile':<28} {'Steps':>5} {'OOS Acc':>8} {'Base':>7} "
        f"{'F1':>6} {'Brier':>6} {'F-stat':>7} {'Reward':>7}"
    )
    typer.echo("\n" + header)
    typer.echo("-" * len(header))

    log_path = base_dir / "knowledge_base" / "experiments.jsonl"
    for yf in yaml_files:
        prof = CustomerProfile.from_yaml(yf)
        try:
            rep = run_walk_forward_backtest(
                prof,
                test_start=test_start,
                test_periods=test_periods,
                base_dir=base_dir,
            )
            typer.echo(
                f"{rep.profile_key:<28} {rep.n_steps:>5} {rep.directional_accuracy:>7.1%} "
                f"{rep.baseline_majority_accuracy:>6.1%} {rep.f1_score:>6.3f} "
                f"{rep.brier_score:>6.3f} {rep.mean_regime_fstat:>7.2f} {rep.composite_reward:>7.4f}"
            )
            if save_log:
                _append_experiment_log(rep, log_path)
        except Exception as exc:
            typer.echo(f"{prof.profile_key:<28} FAILED: {exc}")


if __name__ == "__main__":
    app()
