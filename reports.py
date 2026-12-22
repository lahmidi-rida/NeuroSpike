"""Self-contained HTML research reports built exclusively from completed run results."""

import html, json, io, csv, base64
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from threading import Lock

_chart_lock = Lock()


def charts(result):
    with _chart_lock:
        figures = []

        def save(fig, title):
            buf = io.BytesIO()
            fig.tight_layout()
            fig.savefig(buf, format="png", dpi=130)
            plt.close(fig)
            figures.append(
                f'<h3>{html.escape(title)}</h3><img alt="{html.escape(title)}" src="data:image/png;base64,{base64.b64encode(buf.getvalue()).decode()}"/>'
            )

        if "paired_differences" in result:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name in ("ANN", "SNN"):
                ax.plot(
                    [str(r["config"]["seed"]) for r in result["runs"]],
                    [100 * r["models"][name]["accuracy"] for r in result["runs"]],
                    marker="o",
                    label=name,
                )
            ax.set(xlabel="Training seed", ylabel="Official test accuracy (%)")
            ax.legend()
            save(fig, "Paired full-test accuracy by training seed")
            fig, ax = plt.subplots(figsize=(7, 3))
            p = result["paired_differences"]["accuracy"]
            mean = p["mean"] * 100
            ci = [x * 100 for x in p["ci95"]]
            ax.errorbar(mean, 0, xerr=[[mean - ci[0]], [ci[1] - mean]], marker="o", capsize=5)
            ax.axvline(0, color="gray", linestyle="--")
            ax.set(yticks=[], xlabel="SNN − ANN accuracy (percentage points)")
            save(fig, "Paired mean difference and 95% t interval")
            import numpy as np

            for name in ("ANN", "SNN"):
                pooled = np.sum(
                    [run["models"][name]["confusion_matrix"] for run in result["runs"]], axis=0
                )
                fig, ax = plt.subplots(figsize=(5, 4))
                im = ax.imshow(pooled, cmap="Blues")
                fig.colorbar(im, ax=ax)
                ax.set(xlabel="Predicted class", ylabel="True class")
                save(
                    fig,
                    name + " pooled confusion counts (repeated predictions on the same holdout)",
                )

        elif "models" in result:
            names = list(result["models"])
            ms = list(result["models"].values())
            fig, ax = plt.subplots(figsize=(7, 3))
            ax.bar(
                names, [m["accuracy"] * 100 for m in ms], color=["#445da4", "#139eae"][: len(ms)]
            )
            ax.set_ylim(0, 100)
            ax.set_ylabel("Held-out accuracy (%)")
            save(fig, "Classification accuracy")
            fig, ax = plt.subplots(figsize=(7, 3))
            for name, m in result["models"].items():
                ax.plot(
                    [e["epoch"] for e in m["curve"]],
                    [e["loss"] for e in m["curve"]],
                    marker="o",
                    label=name,
                )
            ax.set(xlabel="Epoch", ylabel="Training cross-entropy")
            ax.legend()
            save(fig, "Learning curves")
            for name, m in result["models"].items():
                fig, ax = plt.subplots(figsize=(5, 4))
                im = ax.imshow(m["confusion_matrix"], cmap="Blues")
                fig.colorbar(im, ax=ax)
                ax.set(xlabel="Predicted class", ylabel="True class")
                save(fig, name + " confusion matrix")
        elif "plasticity_rows" in result:
            fig, ax = plt.subplots(figsize=(7, 4))
            rows = result["plasticity_rows"]
            y = [r["summary"]["mean_absolute_weight_change"]["mean"] for r in rows]
            err = [
                (
                    (
                        r["summary"]["mean_absolute_weight_change"]["ci95"][1]
                        - r["summary"]["mean_absolute_weight_change"]["mean"]
                    )
                    if r["summary"]["mean_absolute_weight_change"]["ci95"]
                    else 0
                )
                for r in rows
            ]
            ax.errorbar([str(r["value"]) for r in rows], y, yerr=err, marker="o", capsize=4)
            ax.set(xlabel="STDP learning rate", ylabel="Mean absolute synaptic weight change")
            save(fig, "STDP plasticity across seeds")
        elif "rows" in result:
            fig, ax = plt.subplots(figsize=(7, 4))
            for name in result["rows"][0]["summary"]:
                ss = [r["summary"][name]["accuracy"] for r in result["rows"]]
                y = [s["mean"] * 100 for s in ss]
                err = [(s["ci95"][1] - s["mean"]) * 100 if s["ci95"] else 0 for s in ss]
                ax.errorbar(range(len(y)), y, yerr=err, label=name, marker="o", capsize=4)
            ax.set_xticks(range(len(y)), [str(r["value"]) for r in result["rows"]])
            ax.set(xlabel=result["parameter"], ylabel="Accuracy (%)")
            ax.legend()
            save(fig, "Repeated experiment: mean and 95% t confidence interval")
        else:
            fig, ax = plt.subplots(figsize=(7, 3))
            for l, w in enumerate(result["widths"]):
                tx = []
                ny = []
                for f in result["frames"]:
                    for i, s in enumerate(f["spikes"][l]):
                        if s:
                            tx.append(f["t"])
                            ny.append(sum(result["widths"][:l]) + i)
                ax.scatter(tx, ny, s=3, label=f"Layer {l}")
            ax.set(xlabel="Time step", ylabel="Neuron index")
            ax.legend()
            save(fig, "Spike raster")
        return "".join(figures)


def report(job):
    r = job["result"]
    kind = job["kind"]
    esc = lambda o: html.escape(str(o))
    analysis = ""
    cfg = job["config"]
    rows = []
    if "paired_differences" in r:
        example = r["runs"][0]
        p = r["paired_differences"]["accuracy"]
        ratio = r["paired_differences"]["latency_ratio_snn_over_ann"]
        table = "<table><tr><th>Seed</th><th>ANN test accuracy</th><th>SNN test accuracy</th><th>Paired difference (pp)</th><th>SNN / ANN latency</th></tr>"
        for run in r["runs"]:
            ann, snn = run["models"]["ANN"], run["models"]["SNN"]
            table += f"<tr><td>{run['config']['seed']}</td><td>{ann['accuracy']:.2%}</td><td>{snn['accuracy']:.2%}</td><td>{100*(snn['accuracy']-ann['accuracy']):+.3f}</td><td>{snn['latency_ms']/ann['latency_ms']:.1f}×</td></tr>"
        table += "</table>"
        table += "<h3>Across-seed summary</h3><table><tr><th>Model</th><th>Mean accuracy</th><th>95% t interval</th><th>Mean latency ms</th><th>Mean training s</th></tr>"
        for name, summary in r["summary"].items():
            a = summary["accuracy"]
            ci = a["ci95"]
            table += f"<tr><td>{name}</td><td>{a['mean']:.3%}</td><td>{ci[0]:.3%} – {ci[1]:.3%}</td><td>{summary['latency_ms']['mean']:.5g}</td><td>{summary['train_seconds']['mean']:.4g}</td></tr>"
        table += "</table>"
        table += "<h3>Illustrative energy sensitivity (not measured)</h3><table><tr><th>Scenario</th><th>ANN modeled pJ</th><th>SNN modeled pJ</th></tr>"
        for i, sc in enumerate(example["models"]["ANN"]["energy_scenarios"]):
            a = sum(
                run["models"]["ANN"]["energy_scenarios"][i]["estimated_total_pj"]
                for run in r["runs"]
            ) / len(r["runs"])
            b = sum(
                run["models"]["SNN"]["energy_scenarios"][i]["estimated_total_pj"]
                for run in r["runs"]
            ) / len(r["runs"])
            table += f"<tr><td>{esc(sc['scenario'])}</td><td>{a:.5g}</td><td>{b:.5g}</td></tr>"
        table += "</table>"
        ci = p["ci95"]
        analysis = f"<p><strong>Paired difference:</strong> {p['mean']*100:+.3f} pp (95% t interval {ci[0]*100:+.3f} to {ci[1]*100:+.3f} pp). {esc(r['interpretation'])}</p><p><strong>Measured latency:</strong> mean SNN/ANN ratio {ratio['mean']:.1f}×. Arithmetic or modeled energy is not measured power.</p>"
        method = f"Fixed split: {example['train_samples']} fit, {example['validation_samples']} reserved validation, {example['evaluation_samples']} official test images. {len(r['runs'])} declared training seeds, same split, architecture, epochs and examples for both models. Test evaluated only after each fixed training schedule; no hyperparameter selection from test scores."
        abstract = "Paired replication of ANN/SNN classification on a locked data partition and model protocol."
        limits = "Seed intervals quantify training randomness on a fixed dataset, not test-population uncertainty. CPU latency is device-specific. Energy scenarios are illustrative arithmetic, neuron state and memory-access costs, not calibrated or measured total energy. Shared execution environment may affect timing. This is not a comparison of separately optimized state-of-the-art models."
    elif "models" in r:
        for k, m in r["models"].items():
            rows.append(
                "<tr><td>"
                + esc(k)
                + "</td>"
                + "".join(
                    f"<td>{m[x]:.5g}</td>"
                    for x in [
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                        "latency_ms",
                        "train_seconds",
                        "memory_bytes",
                        "parameter_count",
                        "dense_macs",
                        "energy_estimate_pj",
                    ]
                )
                + "</tr>"
            )
        table = (
            "<table><tr><th>Model</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>Latency ms</th><th>Train s</th><th>Memory B</th><th>Params</th><th>Dense MACs</th><th>Arithmetic-only pJ</th></tr>"
            + "".join(rows)
            + "</table>"
        )
        method = f"Same held-out dataset ({esc(r['dataset'])}), {r['train_samples']} training and {r.get('evaluation_samples',r['test_samples'])} {esc(r.get('evaluation_split','legacy test'))} samples. Device: {esc(r['device'])}, {esc(r['hardware'])}. Single-sample median forward latency after warmup; macro-averaged classification metrics."
        limits = "Single-seed results are exploratory; legacy records did not use a validation split. Energy is arithmetic-only theoretical estimation (4.6 pJ/MAC and 0.9 pJ/AC), not measured power. CPU memory is sampled process RSS; CUDA memory is peak allocated. Dense GPU/CPU matmul does not realize neuromorphic hardware sparsity benefits. Test-set noise, when configured, is fixed. Training timing includes checkpoint writes."
        if any(m.get("energy_scenarios") for m in r["models"].values()):
            names = list(r["models"])
            table += (
                "<h3>Energy sensitivity (assumed word accesses and extra scalar operations)</h3><table><tr><th>Scenario</th>"
                + "".join(f"<th>{n} modeled pJ</th>" for n in names)
                + "</tr>"
            )
            for i, s in enumerate(r["models"][names[0]]["energy_scenarios"]):
                table += (
                    "<tr><td>"
                    + esc(s["scenario"])
                    + "</td>"
                    + "".join(
                        f"<td>{r['models'][n]['energy_scenarios'][i]['estimated_total_pj']:.5g}</td>"
                        for n in names
                    )
                    + "</tr>"
                )
            table += "</table>"
            limits += " Additional scenario costs are illustrative, not validated device estimates; memory access and neuron state may reverse the apparent advantage."
        abstract = "Completed ANN/SNN classification experiment with measured held-out accuracy and runtime, plus analytically estimated operations and energy."
        if set(r["models"]) == {"ANN", "SNN"}:
            ann, snn = r["models"]["ANN"], r["models"]["SNN"]
            delta = (snn["accuracy"] - ann["accuracy"]) * 100
            ratio = snn["latency_ms"] / max(ann["latency_ms"], 1e-12)
            analysis = f"<p>SNN minus ANN held-out accuracy: {delta:+.2f} percentage points. SNN / ANN median single-sample forward latency ratio: {ratio:.2f}×. These observations apply to the recorded configuration and device. The arithmetic-energy values are theoretical, not measured energy.</p>"
    elif "plasticity_rows" in r:
        table = "<table><tr><th>STDP learning rate</th><th>Metric</th><th>Mean</th><th>95% CI</th><th>Runs</th></tr>"
        for row in r["plasticity_rows"]:
            for metric, a in row["summary"].items():
                table += f"<tr><td>{esc(row['value'])}</td><td>{esc(metric)}</td><td>{a['mean']:.5g}</td><td>{esc(a['ci95'])}</td><td>{a['n']}</td></tr>"
        table += "</table>"
        method = "Repeated seeded simulations with identical configuration except STDP learning rate; pair-based pre/post traces."
        abstract = (
            "Investigation of STDP learning-rate effects on weight evolution and output firing."
        )
        limits = (
            "Dimensionless model dynamics; intervals describe variation across configured seeds."
        )
    elif "rows" in r:
        table = "<table><tr><th>Value</th><th>Model</th><th>Mean accuracy</th><th>95% CI</th><th>Runs</th></tr>"
        for row in r["rows"]:
            for model, s in row["summary"].items():
                a = s["accuracy"]
                table += f"<tr><td>{esc(row['value'])}</td><td>{esc(model)}</td><td>{a['mean']:.4f}</td><td>{esc(a['ci95'])}</td><td>{a['n']}</td></tr>"
        table += "</table>"
        method = (
            "Independent seeded training runs with one changed experimental parameter per condition. Student t intervals calculated across seeds. Evaluation partition: "
            + esc(r.get("evaluation_split", "legacy test (do not tune on this result)"))
            + "."
        )
        abstract = (
            f"Parameter sweep of {esc(r['parameter'])} on the configured classification task."
        )
        limits = "Exploratory only. Overlapping intervals do not establish a winner; no multiple-comparison-controlled significance test is asserted. Legacy sweeps used the test set and must not guide selection. New sweeps use only validation data. Energy remains a theoretical arithmetic estimate."
    else:
        table = (
            "<table><tr><th>Layer</th><th>Spike count</th><th>Mean firing fraction / step</th></tr>"
            + "".join(
                f"<tr><td>{i}</td><td>{n}</td><td>{r['rates'][i]:.5g}</td></tr>"
                for i, n in enumerate(r["spike_counts"])
            )
            + "</table>"
        )
        method = "Discrete-time forward simulation with actual spike and potential traces, optional pair-based STDP, deterministic seed. V2 uses normalized afferent budget and optional bounded homeostatic firing-rate feedback; legacy records are not corrected simulations."
        abstract = "Recorded neural dynamics in the configured feed-forward network."
        limits = (
            "Dimensionless reference network; no hardware energy or classification conclusions."
        )
    return f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>NeuroSpike | {esc(job['id'])}</title><style>body{{font:15px/1.65 system-ui;max-width:1000px;margin:45px auto;padding:0 24px;color:#17243c}}h1,h2{{color:#12375a}}table{{border-collapse:collapse;width:100%;font-size:12px}}td,th{{padding:9px;border:1px solid #ddd;text-align:left}}img{{max-width:100%}}pre{{white-space:pre-wrap;background:#f1f4f8;padding:16px}}@media print{{body{{margin:0}}}}</style><header><small>NEUROSPIKE · RESEARCH REPORT · {esc(job['id'])}</small><h1>{esc(kind.title())} experiment</h1></header><h2>Abstract</h2><p>{abstract}</p><h2>Methodology</h2><p>{method}</p><h2>Model architecture & hyperparameters</h2><pre>{esc(json.dumps(cfg,indent=2))}</pre><h2>Results and comparative analysis</h2>{table}{analysis}{charts(r)}<h2>Limitations</h2><p>{limits}</p><h2>References</h2><ol><li>Izhikevich, E. M. (2003). Simple model of spiking neurons. IEEE Transactions on Neural Networks, 14(6), 1569–1572.</li><li>Neftci, Mostafa &amp; Zenke (2019). Surrogate gradient learning in spiking neural networks. IEEE Signal Processing Magazine.</li><li>Bi &amp; Poo (1998). Synaptic modifications in cultured hippocampal neurons. J. Neuroscience.</li><li>Horowitz (2014). Computing's energy problem (and what we can do about it). ISSCC.</li></ol></html>"""


def csv_export(job):
    r = job["result"]
    f = io.StringIO()
    w = csv.writer(f)
    if "paired_differences" in r:
        w.writerow(
            ["seed", "model", "evaluation_split", "accuracy", "f1", "latency_ms", "train_seconds"]
        )
        for run in r["runs"]:
            for kind, m in run["models"].items():
                w.writerow(
                    [
                        run["config"]["seed"],
                        kind,
                        run["evaluation_split"],
                        m["accuracy"],
                        m["f1"],
                        m["latency_ms"],
                        m["train_seconds"],
                    ]
                )
    elif "models" in r:
        keys = [
            k
            for k, v in next(iter(r["models"].values())).items()
            if isinstance(v, (float, int, str)) or v is None
        ]
        w.writerow(["model", *keys])
        [w.writerow([model, *[m.get(k) for k in keys]]) for model, m in r["models"].items()]
    elif "plasticity_rows" in r:
        w.writerow(
            [
                "stdp_lr",
                "seed",
                "mean_weight_change",
                "mean_absolute_weight_change",
                "output_firing_rate",
            ]
        )
        for row in r["plasticity_rows"]:
            for run in row["runs"]:
                w.writerow(
                    [
                        row["value"],
                        run["seed"],
                        run["mean_weight_change"],
                        run["mean_absolute_weight_change"],
                        run["output_firing_rate"],
                    ]
                )
    elif "rows" in r:
        w.writerow(["parameter", "value", "seed", "model", "metric", "value_measured_or_estimated"])
        for row in r["rows"]:
            for run in row["runs"]:
                for model, m in run["models"].items():
                    for metric, v in m.items():
                        if isinstance(v, (int, float)):
                            w.writerow(
                                [
                                    r["parameter"],
                                    row["value"],
                                    run["config"]["seed"],
                                    model,
                                    metric,
                                    v,
                                ]
                            )
    else:
        w.writerow(["t", "layer", "neuron", "spike", "potential"])
        for frame in r["frames"]:
            for layer, spikes in enumerate(frame["spikes"]):
                for n, s in enumerate(spikes):
                    w.writerow([frame["t"], layer, n, s, frame["potentials"][layer][n]])
    return f.getvalue()
