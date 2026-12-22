from scipy.stats import t
import numpy as np
from config import TrainConfig
from training import train, check


def summarize(values):
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    mean = float(arr.mean())
    margin = float(t.ppf(0.975, n - 1) * arr.std(ddof=1) / np.sqrt(n)) if n > 1 else None
    return {
        "mean": mean,
        "ci95": [mean - margin, mean + margin] if margin is not None else None,
        "n": n,
    }


def sweep(cfg, root, job, emit, cancel):
    rows = []
    total = len(cfg.values) * cfg.repeats
    for i, val in enumerate(cfg.values):
        runs = []
        for j in range(cfg.repeats):
            check(cancel)
            base = TrainConfig.model_validate(
                {
                    **cfg.base.model_dump(),
                    cfg.parameter: val,
                    "seed": (cfg.base.seed + j) % (2**32),
                    "evaluation_split": "validation",
                }
            )

            def progress(event):
                emit(
                    {
                        **event,
                        "value": val,
                        "repeat": j + 1,
                        "progress": (i * cfg.repeats + j + event.get("progress", 0)) / total,
                    }
                )

            runs.append(train(base, root, f"{job}/{i}-{j}", progress, cancel))
        summaries = {}
        for model in runs[0]["models"]:
            summaries[model] = {
                metric: summarize([run["models"][model][metric] for run in runs])
                for metric in [
                    "accuracy",
                    "f1",
                    "latency_ms",
                    "train_seconds",
                    "dense_macs",
                    "energy_estimate_pj",
                ]
            }
        rows.append({"value": val, "runs": runs, "summary": summaries})
    return {
        "parameter": cfg.parameter,
        "config": cfg.model_dump(),
        "evaluation_split": "validation",
        "interpretation": "Exploratory validation results. Overlapping intervals do not establish a winner; reserve test data for a locked final comparison.",
        "rows": rows,
    }


def plasticity(cfg, root, job, emit, cancel):
    """Repeated STDP simulations including zero-learning-rate control."""
    from simulation import simulate
    from config import SimulationConfig

    rows = []
    for i, rate in enumerate(cfg.rates):
        runs = []
        for j in range(cfg.repeats):
            check(cancel)
            c = SimulationConfig.model_validate(
                {
                    **cfg.base.model_dump(),
                    "stdp": True,
                    "stdp_lr": rate,
                    "seed": (cfg.base.seed + j) % (2**32),
                }
            )
            r = simulate(c)
            delta = np.concatenate(
                [
                    (np.array(w) - np.array(a)).flatten()
                    for a, w in zip(r["initial_weights"], r["weights"])
                ]
            )
            runs.append(
                {
                    "seed": c.seed,
                    "mean_weight_change": float(delta.mean()),
                    "mean_absolute_weight_change": float(np.abs(delta).mean()),
                    "output_firing_rate": r["rates"][-1],
                    "spike_counts": r["spike_counts"],
                }
            )
            emit(
                {
                    "phase": "plasticity",
                    "value": rate,
                    "repeat": j + 1,
                    "progress": (i * cfg.repeats + j + 1) / (len(cfg.rates) * cfg.repeats),
                }
            )
        rows.append(
            {
                "value": rate,
                "runs": runs,
                "summary": {
                    k: summarize([r[k] for r in runs])
                    for k in [
                        "mean_weight_change",
                        "mean_absolute_weight_change",
                        "output_firing_rate",
                    ]
                },
            }
        )
    return {"parameter": "stdp_lr", "config": cfg.model_dump(), "plasticity_rows": rows}


def replication(cfg, root, job, emit, cancel):
    """Paired, predeclared seeds on a fixed train/validation/official-test split."""
    from pathlib import Path
    import json

    runs = []
    partial = Path(root) / "replications" / f"{job}.partial.json"
    partial.parent.mkdir(parents=True, exist_ok=True)
    for index, seed in enumerate(cfg.seeds):
        check(cancel)
        base = TrainConfig.model_validate(
            {
                **cfg.base.model_dump(),
                "seed": seed,
                "model": "both",
                "evaluation_split": "test",
            }
        )

        def progress(event):
            emit(
                {
                    **event,
                    "seed": seed,
                    "repeat": index + 1,
                    "repeats": len(cfg.seeds),
                    "progress": (index + event.get("progress", 0)) / len(cfg.seeds),
                }
            )

        runs.append(train(base, root, f"{job}/{index}", progress, cancel))
        # Preserve completed seeds for audit even if a future seed fails.
        temp = partial.with_suffix(".tmp")
        temp.write_text(json.dumps({"config": cfg.model_dump(), "runs": runs}, indent=2))
        temp.replace(partial)
    metrics = ["accuracy", "f1", "latency_ms", "train_seconds"]
    summary = {
        kind: {metric: summarize([r["models"][kind][metric] for r in runs]) for metric in metrics}
        for kind in ("ANN", "SNN")
    }
    paired = {
        metric: summarize([r["models"]["SNN"][metric] - r["models"]["ANN"][metric] for r in runs])
        for metric in ("accuracy", "f1", "latency_ms")
    }
    paired["latency_ratio_snn_over_ann"] = summarize(
        [r["models"]["SNN"]["latency_ms"] / r["models"]["ANN"]["latency_ms"] for r in runs]
    )
    ci = paired["accuracy"]["ci95"]
    interpretation = (
        "Paired accuracy interval includes zero; no reliable directional advantage established."
        if ci[0] <= 0 <= ci[1]
        else "Paired accuracy interval excludes zero on this fixed experimental protocol; not a general superiority claim."
    )
    return {
        "protocol": "fixed_holdout_paired_replication",
        "config": cfg.model_dump(),
        "evaluation_split": "test",
        "runs": runs,
        "summary": summary,
        "paired_differences": paired,
        "interpretation": interpretation,
    }
