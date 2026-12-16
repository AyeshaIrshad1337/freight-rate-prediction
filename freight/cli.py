"""Command line: python -m freight <command> [options].

  eda      exploratory figures and the evidence behind each cleaning rule
  select   backtest every candidate model and pick one by a written rule
  tune     hyperparameter search for the chosen model
  train    fit the chosen model on all clean January-October rows
  predict  write validation_predictions.csv and fill the December file
  splitcheck  score the chosen model under a shuffled 5-fold split, for comparison
  report   build reports/report.pdf from the results
  all      select, tune, train, predict, splitcheck and report in one go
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
    sub.add_parser("splitcheck")
    sub.add_parser("figures", help="redraw the selection figures from reports/selection.json")
    sub.add_parser("report")
    allp = sub.add_parser("all")
    allp.add_argument("--trials", type=int, default=30)
    args = parser.parse_args(argv)

    reports = args.reports_dir
    figures = reports / "figures"
    model_path = args.project_dir / "models" / "final.pkl"

    if args.command == "report":
        from freight import report
        print(f"wrote {report.build(reports)}")
        return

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

    if args.command == "figures":
        from freight import select
        select.redraw(P, json.loads((reports / "selection.json").read_text()), device, figures)
        print(f"redrew selection figures in {figures}")
        return

    if args.command in ("tune", "all"):
        from freight import tune
        sel = json.loads((reports / "selection.json").read_text())
        win = sel["winner"]
        default_folds = [f["clean"]["mae"] for f in sel["backtest"][win["config"]]["folds"]]
        default_mae = sum(default_folds) / len(default_folds)
        result = tune.run(P, win["family"], win["trend"], device, args.trials, default_folds)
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

    if args.command in ("splitcheck", "all"):
        from freight import select
        sel = json.loads((reports / "selection.json").read_text())
        win = sel["winner"]
        result = select.split_check(P, win["family"], win["trend"], device, sel["backtest"][win["config"]]["mae_clean_mean"])
        (reports / "split_check.json").write_text(json.dumps(result, indent=2))
        print(f"random 5-fold MAE ${result['random_kfold_mae']:.2f} vs time-ordered ${result['rolling_mae']:.2f}")

    if args.command == "all":
        from freight import report
        print(f"wrote {report.build(reports)}")
