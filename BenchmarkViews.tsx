import { AlertTriangle, Download } from "lucide-react";
import Plot from "./Plot";
import { Job } from "./api";
import { format, pct } from "./config";
import { Empty, Export, Panel } from "./ui";
export function BenchmarkView({ job }: any) {
  const r = job?.result;
  const models = r?.models;
  if (!models)
    return (
      <Empty text="Select a completed training run to view measured benchmarks." />
    );
  const names = Object.keys(models);
  const metricList = [
    ["accuracy", "Accuracy", pct],
    ["precision", "Precision (macro)", pct],
    ["recall", "Recall (macro)", pct],
    ["f1", "F1-score (macro)", pct],
    ["latency_ms", "Median inference latency (ms)", (x: any) => format(x, 4)],
    ["latency_p95_ms", "P95 inference latency (ms)", (x: any) => format(x, 4)],
    ["train_seconds", "Training duration (s)", format],
    ["memory_bytes", "Peak memory (MiB)", (x: any) => format(x / 1048576)],
    ["parameter_count", "Parameter count", format],
    ["dense_macs", "Dense MACs / sample (analytic)", format],
    ["synaptic_events", "Observed synaptic events / sample", format],
    ["hidden_spike_rate", "Hidden neuron firing fraction", pct],
    ["neuron_update_sites", "Neuron update sites / sample", format],
    ["approx_extra_scalar_ops", "Approx. extra scalar operations", format],
    ["energy_estimate_pj", "Arithmetic-only subtotal (pJ)", format],
  ];
  return (
    <>
      {!r.evaluation_split && (
        <div className="error">
          <AlertTriangle size={17} />
          Legacy single-seed result using the test set. Not a
          validation-controlled or confirmatory comparison.
        </div>
      )}
      {models.SNN && models.ANN && (
        <div className="panel">
          <h3>Measured runtime trade-off</h3>
          <p className="note">
            SNN median forward latency is{" "}
            {format(models.SNN.latency_ms / models.ANN.latency_ms, 1)}× ANN
            latency on this device. Arithmetic-energy values are not hardware
            energy savings.
          </p>
        </div>
      )}
      <div className="summary-line">
        <div>
          <span className="subtle">DATASET</span>
          <b>{r.dataset}</b>
        </div>
        <div>
          <span className="subtle">
            TRAIN / {r.evaluation_split?.toUpperCase() ?? "TEST (LEGACY)"}
          </span>
          <b>
            {format(r.train_samples)} /{" "}
            {format(r.evaluation_samples ?? r.test_samples)}
          </b>
        </div>
        <div>
          <span className="subtle">DEVICE</span>
          <b>
            {r.device.toUpperCase()} · {r.hardware}
          </b>
        </div>
        <div>
          <span className="subtle">SEED</span>
          <b>{r.config.seed}</b>
        </div>
      </div>
      <div className="chart-grid">
        <Panel
          title="Held-out classification performance"
          sub="Measured · macro-averaged scores"
        >
          <Plot
            data={names.map((n, i) => ({
              type: "bar",
              name: n,
              x: ["Accuracy", "Precision", "Recall", "F1"],
              y: ["accuracy", "precision", "recall", "f1"].map(
                (k) => models[n][k] * 100,
              ),
              marker: { color: i ? "#a78bfa" : "#55dce6" },
            }))}
            layout={{
              barmode: "group",
              yaxis: { title: "Score (%)", range: [0, 100] },
            }}
          />
        </Panel>
        <Panel title="Training loss" sub="Epoch-level mean cross-entropy">
          <Plot
            data={names.map((n) => ({
              type: "scatter",
              mode: "lines+markers",
              name: n,
              x: models[n].curve.map((e: any) => e.epoch),
              y: models[n].curve.map((e: any) => e.loss),
            }))}
            layout={{
              xaxis: { title: "Epoch" },
              yaxis: { title: "Cross-entropy" },
            }}
          />
        </Panel>
        {names.map((n) => (
          <Panel
            key={n}
            title={n + " confusion matrix"}
            sub="Measured held-out predictions"
          >
            <Plot
              data={[
                {
                  z: models[n].confusion_matrix,
                  type: "heatmap",
                  colorscale: [
                    [0, "#111e33"],
                    [1, n === "SNN" ? "#b89af8" : "#59d9e5"],
                  ],
                  hovertemplate:
                    "True %{y}<br>Predicted %{x}<br>Count %{z}<extra></extra>",
                },
              ]}
              layout={{
                xaxis: { title: "Predicted class", dtick: 1 },
                yaxis: { title: "True class", autorange: "reversed", dtick: 1 },
              }}
              height={280}
            />
          </Panel>
        ))}
      </div>
      <Panel
        title="Benchmark results"
        sub="Measured values and analytical operation counts"
        action={<Export job={job} />}
      >
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Metric</th>
                {names.map((n) => (
                  <th key={n}>{n}</th>
                ))}
                <th>Evidence</th>
              </tr>
            </thead>
            <tbody>
              {metricList.map(([k, label, fmt]: any) => (
                <tr key={k}>
                  <td>{label}</td>
                  {names.map((n) => (
                    <td className="mono" key={n}>
                      {models[n][k] === null || models[n][k] === undefined
                        ? "—"
                        : fmt(models[n][k])}
                    </td>
                  ))}
                  <td>
                    <span
                      className={
                        "method " +
                        (k === "energy_estimate_pj" ? "estimated" : "")
                      }
                    >
                      {k === "energy_estimate_pj"
                        ? "Theoretical"
                        : [
                              "dense_macs",
                              "parameter_count",
                              "neuron_update_sites",
                              "approx_extra_scalar_ops",
                            ].includes(k)
                          ? "Analytical"
                          : "Measured"}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="note">
          <AlertTriangle size={15} />
          {r.energy_assumptions.note} Memory: {models[names[0]].memory_kind}.
          Dense execution does not realize event-driven hardware energy savings.
        </p>
        <div className="actions">
          {job.kind === "training" &&
            names.map((n) => (
              <a
                key={n}
                className="btn secondary"
                href={"/api/jobs/" + job.id + "/checkpoint/" + n}
              >
                <Download size={14} />
                {n} checkpoint
              </a>
            ))}
        </div>
      </Panel>
      {names.some((n) => models[n].energy_scenarios) && (
        <Panel
          title="Energy sensitivity — assumptions, not measured power"
          sub="Includes illustrative extra operations, neuron state and weight-word access. Actual memory traffic is unmeasured."
        >
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Scenario</th>
                  {names.map((n) => (
                    <th key={n}>{n} estimated pJ</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {models[names[0]].energy_scenarios?.map((s: any, i: number) => (
                  <tr key={s.scenario}>
                    <td>
                      {s.scenario} ({s.assumed_word_access_pj} pJ/word)
                    </td>
                    {names.map((n) => (
                      <td key={n}>
                        {format(
                          models[n].energy_scenarios?.[i]?.estimated_total_pj,
                          1,
                        )}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">
            Sensitivity scenarios are illustrative, not bounds or calibrated
            device estimates. Encoding, memory hierarchy, routing, leakage and
            kernel overhead can change or reverse any comparison.
          </p>
        </Panel>
      )}
    </>
  );
}
export function SweepView({ job }: any) {
  let r = job?.result;
  if (!r?.rows)
    return (
      <Empty text="Complete a repeated experiment to see statistical summaries." />
    );
  let names = Object.keys(r.rows[0].summary);
  return (
    <>
      {!r.evaluation_split && (
        <div className="error">
          <AlertTriangle size={16} />
          Legacy test-set sweep: do not select hyperparameters from these
          results.
        </div>
      )}
      <Panel
        title={"Effect of " + r.parameter}
        sub="Exploratory validation accuracy with 95% Student t intervals (when n ≥ 2); no winner inferred"
        action={<Export job={job} />}
      >
        <Plot
          height={320}
          data={names.map((n) => ({
            name: n,
            type: "scatter",
            mode: "lines+markers",
            x: r.rows.map((a: any) => String(a.value)),
            y: r.rows.map((a: any) => a.summary[n].accuracy.mean * 100),
            error_y: {
              type: "data",
              array: r.rows.map((a: any) =>
                a.summary[n].accuracy.ci95
                  ? (a.summary[n].accuracy.ci95[1] -
                      a.summary[n].accuracy.mean) *
                    100
                  : 0,
              ),
              visible: true,
            },
          }))}
          layout={{
            xaxis: { title: r.parameter, type: "category" },
            yaxis: { title: "Accuracy (%)" },
          }}
        />
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Condition</th>
                <th>Model</th>
                <th>Mean accuracy</th>
                <th>95% CI</th>
                <th>Repeats</th>
              </tr>
            </thead>
            <tbody>
              {r.rows.flatMap((row: any) =>
                Object.entries(row.summary).map(([n, s]: any) => (
                  <tr key={row.value + n}>
                    <td>{String(row.value)}</td>
                    <td>{n}</td>
                    <td>{pct(s.accuracy.mean)}</td>
                    <td>
                      {s.accuracy.ci95
                        ? s.accuracy.ci95.map(pct).join(" – ")
                        : "Not defined"}
                    </td>
                    <td>{s.accuracy.n}</td>
                  </tr>
                )),
              )}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel
        title="Accuracy versus computational efficiency"
        sub="Arithmetic-only subtotal, not hardware energy or total efficiency"
      >
        <Plot
          data={names.map((n) => ({
            name: n,
            type: "scatter",
            mode: "markers+text",
            text: r.rows.map((a: any) => String(a.value)),
            textposition: "top center",
            x: r.rows.map((a: any) => a.summary[n].energy_estimate_pj.mean),
            y: r.rows.map((a: any) => a.summary[n].accuracy.mean * 100),
            marker: { size: 11 },
          }))}
          layout={{
            xaxis: { title: "Estimated arithmetic energy (pJ)" },
            yaxis: { title: "Accuracy (%)" },
          }}
        />
      </Panel>
    </>
  );
}
export function PlasticityView({ job }: any) {
  const r = job?.result;
  if (!r?.plasticity_rows) return null;
  const rows = r.plasticity_rows;
  return (
    <Panel
      title="Repeated STDP dynamics"
      sub="Mean absolute weight change across seeds, with 95% t confidence intervals"
      action={<Export job={job} />}
    >
      <Plot
        data={[
          {
            type: "scatter",
            mode: "lines+markers",
            name: "Weight change",
            x: rows.map((x: any) => x.value),
            y: rows.map((x: any) => x.summary.mean_absolute_weight_change.mean),
            error_y: {
              type: "data",
              array: rows.map((x: any) =>
                x.summary.mean_absolute_weight_change.ci95
                  ? x.summary.mean_absolute_weight_change.ci95[1] -
                    x.summary.mean_absolute_weight_change.mean
                  : 0,
              ),
              visible: true,
            },
          },
        ]}
        layout={{
          xaxis: { title: "STDP learning rate" },
          yaxis: { title: "Mean absolute weight change" },
        }}
      />
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th>Learning rate</th>
              <th>Mean absolute weight change</th>
              <th>Output firing fraction</th>
              <th>Runs</th>
            </tr>
          </thead>
          <tbody>
            {rows.map((x: any) => (
              <tr key={x.value}>
                <td>{x.value}</td>
                <td>{format(x.summary.mean_absolute_weight_change.mean, 6)}</td>
                <td>{pct(x.summary.output_firing_rate.mean)}</td>
                <td>{x.summary.output_firing_rate.n}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Panel>
  );
}

/** Explicit paired-seed comparison; the same fixed test partition is used for every seed. */
export function ReplicationView({ job }: { job: Job | null }) {
  const r = job?.result;
  if (!r?.paired_differences)
    return (
      <Empty text="Complete a paired replication to see the final statistical comparison." />
    );
  const p = r.paired_differences.accuracy;
  const ratio = r.paired_differences.latency_ratio_snn_over_ann;
  const sample = r.runs[0];
  return (
    <>
      <Panel
        title="Paired held-out replication"
        sub={
          r.runs.length +
          " independent training seeds · fixed " +
          sample.dataset +
          " split"
        }
        action={<Export job={job!} />}
      >
        <div className="summary-line">
          <div>
            <span className="subtle">FIT</span>
            <b>{format(sample.train_samples)}</b>
          </div>
          <div>
            <span className="subtle">RESERVED VALIDATION</span>
            <b>{format(sample.validation_samples)}</b>
          </div>
          <div>
            <span className="subtle">TEST</span>
            <b>{format(sample.evaluation_samples)}</b>
          </div>
        </div>
        <div className="mini-metrics">
          {["ANN", "SNN"].map((n) => (
            <div key={n}>
              <span>{n} test accuracy (mean)</span>
              <strong>{pct(r.summary[n].accuracy.mean)}</strong>
              <small>{r.summary[n].accuracy.ci95.map(pct).join(" – ")}</small>
            </div>
          ))}
        </div>
        <p>
          Paired SNN − ANN accuracy: {format(p.mean * 100, 3)} percentage points
          (95% interval{" "}
          {p.ci95.map((x: number) => format(x * 100, 3)).join(" to ")}).
        </p>
        <p className="note">
          {r.interpretation} The interval reflects variation across seeds on one
          test set, not independent datasets or population uncertainty.
        </p>
        <p className="note">
          <AlertTriangle size={16} />
          SNN/ANN median CPU inference latency ratio: {format(ratio.mean, 1)}×
          on average. No physical energy measurement.
        </p>
        <Plot
          data={["ANN", "SNN"].map((n) => ({
            name: n,
            type: "scatter",
            mode: "lines+markers",
            x: r.runs.map((run: any) => String(run.config.seed)),
            y: r.runs.map((run: any) => 100 * run.models[n].accuracy),
          }))}
          layout={{
            xaxis: { title: "Training seed", type: "category" },
            yaxis: { title: "Official test accuracy (%)" },
          }}
        />
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Seed</th>
                <th>ANN accuracy</th>
                <th>SNN accuracy</th>
                <th>Difference (pp)</th>
                <th>SNN / ANN latency</th>
              </tr>
            </thead>
            <tbody>
              {r.runs.map((run: any) => (
                <tr key={run.config.seed}>
                  <td>{run.config.seed}</td>
                  <td>{pct(run.models.ANN.accuracy)}</td>
                  <td>{pct(run.models.SNN.accuracy)}</td>
                  <td>
                    {format(
                      (run.models.SNN.accuracy - run.models.ANN.accuracy) * 100,
                      3,
                    )}
                  </td>
                  <td>
                    {format(
                      run.models.SNN.latency_ms / run.models.ANN.latency_ms,
                      1,
                    )}
                    ×
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Panel>
      <Panel
        title="Energy sensitivity by scenario"
        sub="Mean modeled subtotal across seeds; no device energy measurements"
      >
        <Plot
          data={["ANN", "SNN"].map((n) => ({
            type: "bar",
            name: n,
            x: sample.models[n].energy_scenarios.map((s: any) => s.scenario),
            y: sample.models[n].energy_scenarios.map(
              (_: any, i: number) =>
                r.runs.reduce(
                  (sum: number, run: any) =>
                    sum + run.models[n].energy_scenarios[i].estimated_total_pj,
                  0,
                ) / r.runs.length,
            ),
          }))}
          layout={{
            barmode: "group",
            yaxis: { title: "Illustrative modeled subtotal (pJ)" },
          }}
        />
        <p className="note">
          These scenario costs are not calibrated to the CPU or any neuromorphic
          chip; memory and neuron state assumptions may change the comparison.
        </p>
      </Panel>
    </>
  );
}
