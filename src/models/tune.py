"""Optuna search. Score = mean PR-AUC over the walk-forward folds; test years are not touched."""
import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score

from src.config import CFG
from src.models import zoo

T = CFG["tuning"]


def _suggest(trial: optuna.Trial, space: dict) -> dict:
    out = {}
    for k, (lo, hi, scale) in space.items():
        if scale in ("int", "log_int"):
            out[k] = trial.suggest_int(k, lo, hi, log=scale == "log_int")
        else:
            out[k] = trial.suggest_float(k, lo, hi, log=scale == "log")
    return out


def tune(name: str, fold_frames: list[tuple[pd.DataFrame, pd.DataFrame]]) -> tuple[dict, pd.DataFrame, dict]:
    """Returns (best params, trial history, parameter importance)."""
    def objective(trial: optuna.Trial) -> float:
        params, scores = _suggest(trial, T["spaces"][name]), []
        # Newest fold first: it is the largest and most relevant, so weak trials stop early.
        for step, (train, val) in enumerate(reversed(fold_frames)):
            f = zoo.fit(name, params, train, T["horizon"])
            scores.append(average_precision_score(val["high_crime_day"], f.predict(val)["p"]))
            trial.report(float(np.mean(scores)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=CFG["seed"]),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=T["pruner_startup_trials"]))
    study.optimize(objective, n_trials=T["n_trials"], timeout=T["max_minutes_per_model"] * 60)

    rows = [{"model": name, "trial": t.number, "state": t.state.name,
             "value": t.value if t.state == optuna.trial.TrialState.COMPLETE else np.nan,
             "seconds": t.duration.total_seconds(), **{f"param_{k}": float(v) for k, v in t.params.items()}}
            for t in study.trials]
    history = pd.DataFrame(rows)
    history["best_so_far"] = history["value"].cummax().ffill()
    done = history["value"].notna().sum()
    importance = optuna.importance.get_param_importances(study) if done >= 4 else {}
    return study.best_params, history, importance
