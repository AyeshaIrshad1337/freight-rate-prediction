"""Command line: python -m freight <command> [options].

  eda      exploratory figures and the evidence behind each cleaning rule
  select   backtest every candidate model and pick one by a written rule
  tune     hyperparameter search for the chosen model
  train    fit the chosen model on all clean January-October rows
  predict  write validation_predictions.csv and fill the December file
  all      select, tune, train and predict in one go
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from freight import config


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog="python -m freight", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR, help="folder holding the four provided CSVs")
    parser.add_argument("--reports-dir", type=Path, default=config.REPORTS_DIR)
    parser.add_argument("--project-dir", type=Path, default=config.PROJECT_ROOT, help="where validation_predictions.csv is written")
    parser.add_argument("--device", default="auto", help="cpu, cuda, or auto (cuda when an NVIDIA GPU is visible)")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("eda")
    sel = sub.add_parser("select")
    sel.add_argument("--families", nargs="+", default=None, help="subset of candidate families")
    tun = sub.add_parser("tune")
    tun.add_argument("--trials", type=int, default=30)
    sub.add_parser("train")
    sub.add_parser("predict")
    allp = sub.add_parser("all")
    allp.add_argument("--trials", type=int, default=30)
    args = parser.parse_args(argv)

    reports = args.reports_dir
    figures = reports / "figures"
    model_path = args.project_dir / "models" / "final.pkl"

    if args.command == "eda":
        from freight import eda
        summary = eda.run(args.data_dir, figures, reports / "eda_summary.json")
        print(json.dumps(summary, indent=2, default=str))
        return

    from freight.models import resolve_device
    from freight.pipeline import prepare
    device = resolve_device(args.device)
    print(f"device: {device}")
    P = prepare(args.data_dir)

    if args.command in ("select", "all"):
        from freight import select
        families = getattr(args, "families", None) or select.FAMILY_ORDER
        summary = select.run(P, device, figures, families=families)
        select.write(summary, reports / "selection.json")

    if args.command in ("tune", "all"):
        from freight import tune
        sel = json.loads((reports / "selection.json").read_text())
        win = sel["winner"]
        default_mae = sel["backtest"][win["family"]]["mae_clean_mean"] if win["trend"] == "feature" \
            else sel["trend_study"][win["trend"]]["rolling"]["mae_clean_mean"]
        result = tune.run(P, win["family"], win["trend"], device, args.trials, default_mae)
        (reports / "tuning.json").write_text(json.dumps(result, indent=2, default=str))
        print(f"tuning: default ${default_mae:.2f} -> best ${result.get('best_mae', default_mae):.2f}")

    if args.command in ("train", "all"):
        from freight import train
        cfg = train.final_config(reports)
        models = train.fit(P, cfg, device)
        train.save_models(models, cfg, model_path)
        print(f"trained {cfg} -> {model_path}")

    if args.command in ("predict", "all"):
        from freight import train
        models, cfg = train.load_models(model_path)
        summary = train.write_outputs(P, models, args.project_dir, args.data_dir, reports)
        (reports / "predictions_summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
