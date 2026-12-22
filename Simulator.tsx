import { AlertTriangle, Pause, Play } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import Plot from "./Plot";
import { terminal } from "./api";
import { encodings, format, neurons } from "./config";
import {
  Button,
  Choice,
  Empty,
  Export,
  Field,
  JobProgress,
  NumberField,
  Panel,
} from "./ui";
export function NetDiagram({ result, frame, selected, onSelect }: any) {
  const widths = result.widths as number[];
  const f = result.frames[frame];
  const W = 720,
    H = 330;
  const propagation = f.propagation?.map((v: string) => atob(v));
  const points = widths.map((n, l) =>
    Array.from({ length: n }, (_, i) => ({
      x: 65 + (l * (W - 130)) / (widths.length - 1),
      y: 44 + ((H - 88) * (i + 0.5)) / n,
    })),
  );
  const palette = ["#53e2ed", "#b19afa", "#ef96ff", "#65ddcb", "#83a9ff"];
  return (
    <svg
      className="network-svg"
      viewBox={`0 0 ${W} ${H}`}
      aria-label="Actual simulated neural network activity"
    >
      {points.slice(0, -1).flatMap((layer, l) =>
        layer.flatMap((p, i) =>
          points[l + 1].map((q, j) => {
            const idx = i * widths[l + 1] + j;
            const active = propagation
              ? !!(propagation[l].charCodeAt(idx >> 3) & (128 >> idx % 8))
              : !!f.spikes[l][i] && result.initial_weights[l][i][j] > 0;
            return (
              <path
                key={l + "-" + i + "-" + j}
                d={`M${p.x} ${p.y} C${p.x + (q.x - p.x) * 0.46} ${p.y} ${q.x - (q.x - p.x) * 0.46} ${q.y} ${q.x} ${q.y}`}
                fill="none"
                stroke={palette[l % palette.length]}
                strokeOpacity={active ? 0.35 : 0.085}
                strokeWidth={active ? 1.25 : 0.75}
              />
            );
          }),
        ),
      )}
      {points.map((layer, l) => (
        <g key={l}>
          <text
            x={layer[0].x}
            y="16"
            textAnchor="middle"
            fill="#c6cad3"
            fontSize="14"
            letterSpacing="1"
          >
            {l === 0
              ? "INPUT"
              : l === points.length - 1
                ? "OUTPUT"
                : "HIDDEN " + l}
          </text>
          {layer.map((p, i) => {
            let active = !!f.spikes[l][i];
            let r = Math.max(2.1, Math.min(4.6, 110 / layer.length));
            return (
              <g
                key={i}
                onClick={() => onSelect([l, i])}
                style={{ cursor: "pointer" }}
              >
                {active && (
                  <circle
                    cx={p.x}
                    cy={p.y}
                    r={r + 2.5}
                    fill={palette[l % palette.length]}
                    opacity=".12"
                  />
                )}
                <circle
                  cx={p.x}
                  cy={p.y}
                  r={r}
                  fill={palette[l % palette.length]}
                  fillOpacity={active ? 1 : 0.24}
                  stroke={
                    selected[0] === l && selected[1] === i
                      ? "white"
                      : palette[l % palette.length]
                  }
                  strokeWidth={
                    active || (selected[0] === l && selected[1] === i)
                      ? 1.6
                      : 0.8
                  }
                />
                <title>
                  Layer {l} neuron {i} · potential{" "}
                  {format(f.potentials[l][i], 3)} · spike {f.spikes[l][i]}
                </title>
              </g>
            );
          })}
          <text
            x={layer[0].x}
            y={H - 8}
            textAnchor="middle"
            fill="#aeb4c0"
            fontSize="14"
          >
            {widths[l]} neurons
          </text>
        </g>
      ))}
    </svg>
  );
}
export function Simulator({ config, setConfig, job, submit, cancel }: any) {
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [selected, setSelected] = useState([1, 0]);
  const [speed, setSpeed] = useState(8);
  const r = job?.kind === "simulation" ? job.result : null;
  useEffect(() => {
    setFrame(0);
    setSelected([1, 0]);
    setPlaying(!!r);
  }, [job?.id, r?.frames?.length]);
  useEffect(() => {
    if (!playing || !r) return;
    const t = setInterval(
      () => setFrame((f) => (f + 1) % r.frames.length),
      1000 / speed,
    );
    return () => clearInterval(t);
  }, [playing, r, speed]);
  const update = (k: string, v: any) => setConfig({ ...config, [k]: v });
  const f = r?.frames[Math.min(frame, r.frames.length - 1)];
  const raster = useMemo(
    () =>
      r
        ? r.widths.map((_: any, l: number) => {
            let x: number[] = [],
              y: number[] = [];
            for (const f of r.frames)
              f.spikes[l].forEach((s: number, i: number) => {
                if (s) {
                  x.push(f.t);
                  y.push(
                    r.widths
                      .slice(0, l)
                      .reduce((a: number, b: number) => a + b, 0) + i,
                  );
                }
              });
            return {
              x,
              y,
              mode: "markers",
              type: "scattergl",
              name: "Layer " + l,
              marker: { size: 3 },
            };
          })
        : [],
    [r],
  );
  return (
    <>
      <div className="page-heading">
        <div>
          <div className="eyebrow">SIMULATION LAB</div>
          <h1>Neural simulator</h1>
          <p>
            Inspect state, spikes and synaptic plasticity from a reproducible
            simulation.
          </p>
        </div>
        <Button
          disabled={job && !terminal(job.status)}
          onClick={() => submit("simulations", config)}
        >
          <Play size={16} />
          Run simulation
        </Button>
      </div>
      <div className="sim-layout">
        <Panel
          title="Simulation parameters"
          sub="Discrete-time reference engine"
        >
          <div className="form-grid one">
            <Choice
              label="Neuron model"
              value={config.neuron}
              onChange={(v: any) => update("neuron", v)}
              options={neurons}
            />
            <Choice
              label="Spike encoding"
              value={config.encoding}
              onChange={(v: any) => update("encoding", v)}
              options={encodings}
            />
            <Field label="Layer widths (comma-separated)">
              <input
                value={config.layersText ?? config.layers.join(", ")}
                onChange={(e) =>
                  setConfig({
                    ...config,
                    layersText: e.target.value,
                    layers: e.target.value.split(",").map(Number),
                  })
                }
              />
            </Field>
            <NumberField
              label="Time steps"
              value={config.steps}
              min={2}
              max={400}
              onChange={(v: any) => update("steps", v)}
            />
            <div className="form-grid">
              <NumberField
                label="Threshold"
                value={config.threshold}
                min={0.01}
                max={5}
                step={0.1}
                onChange={(v: any) => update("threshold", v)}
              />
              <NumberField
                label="Membrane decay"
                value={config.decay}
                min={0}
                max={1}
                step={0.05}
                onChange={(v: any) => update("decay", v)}
              />
            </div>
            <NumberField
              label="Input intensity"
              value={config.input_rate}
              min={0}
              max={1}
              step={0.05}
              onChange={(v: any) => update("input_rate", v)}
            />
            <NumberField
              label="Adaptation strength"
              value={config.adaptation}
              min={0}
              max={2}
              step={0.05}
              onChange={(v: any) => update("adaptation", v)}
            />
            <label className="toggle">
              <input
                type="checkbox"
                checked={config.stdp}
                onChange={(e) => update("stdp", e.target.checked)}
              />
              <span>Enable STDP</span>
            </label>
            <label className="toggle">
              <input
                type="checkbox"
                checked={config.homeostasis}
                onChange={(e) => update("homeostasis", e.target.checked)}
              />
              <span>Homeostatic threshold control</span>
            </label>
            <NumberField
              label="Target firing fraction"
              value={config.target_rate}
              min={0.01}
              max={0.99}
              step={0.01}
              onChange={(v: any) => update("target_rate", v)}
            />
            <NumberField
              label="Homeostasis rate"
              value={config.homeostasis_lr}
              min={0.001}
              max={0.2}
              step={0.005}
              onChange={(v: any) => update("homeostasis_lr", v)}
            />
            <label className="toggle">
              <input
                type="checkbox"
                checked={config.weight_normalization}
                onChange={(e) =>
                  update("weight_normalization", e.target.checked)
                }
              />
              <span>Normalize incoming weight budget</span>
            </label>
            <NumberField
              label="Incoming synaptic budget"
              value={config.synaptic_budget}
              min={0.11}
              max={5}
              step={0.1}
              onChange={(v: any) => update("synaptic_budget", v)}
            />
            <NumberField
              label="STDP depression ratio"
              value={config.stdp_depression_ratio}
              min={0.5}
              max={2}
              step={0.05}
              onChange={(v: any) => update("stdp_depression_ratio", v)}
            />
            <NumberField
              label="STDP learning rate"
              value={config.stdp_lr}
              min={0}
              max={0.1}
              step={0.005}
              onChange={(v: any) => update("stdp_lr", v)}
            />
            <NumberField
              label="Random seed"
              value={config.seed}
              min={0}
              onChange={(v: any) => update("seed", v)}
            />
          </div>
        </Panel>
        <div className="stack">
          <Panel
            title="Neural activity"
            sub="Live playback of recorded simulation frames"
            action={
              r && (
                <span className="live">
                  <i />
                  SIMULATION DATA
                </span>
              )
            }
          >
            {r && f ? (
              <>
                <NetDiagram
                  result={r}
                  frame={frame}
                  selected={selected}
                  onSelect={setSelected}
                />
                <div className="playbar">
                  <button
                    className="icon-button"
                    onClick={() => setPlaying(!playing)}
                    aria-label={playing ? "Pause" : "Play"}
                  >
                    {playing ? <Pause size={18} /> : <Play size={18} />}
                  </button>
                  <input
                    aria-label="Simulation time"
                    type="range"
                    min="0"
                    max={r.frames.length - 1}
                    value={frame}
                    onChange={(e) => {
                      setFrame(+e.target.value);
                      setPlaying(false);
                    }}
                  />
                  <span className="mono">
                    {frame + 1}/{r.frames.length}
                  </span>
                  <select
                    aria-label="Playback speed"
                    value={speed}
                    onChange={(e) => setSpeed(+e.target.value)}
                  >
                    {[2, 8, 16, 30].map((s) => (
                      <option value={s} key={s}>
                        {s} fps
                      </option>
                    ))}
                  </select>
                </div>
                {!r.protocol && (
                  <p className="note">
                    <AlertTriangle size={15} />
                    Legacy simulation; v1 did not use bounded homeostasis.
                  </p>
                )}
                <div className="mini-metrics">
                  <div>
                    <span>Active neurons</span>
                    <strong>
                      {f.spikes
                        .flat()
                        .reduce((a: number, b: number) => a + b, 0)}
                    </strong>
                  </div>
                  <div>
                    <span>Total recorded spikes</span>
                    <strong>
                      {format(
                        r.spike_counts.reduce(
                          (a: number, b: number) => a + b,
                          0,
                        ),
                      )}
                    </strong>
                  </div>
                  <div>
                    <span>Step synaptic events</span>
                    <strong>
                      {format(
                        f.synaptic_events.reduce(
                          (a: number, b: number) => a + b,
                          0,
                        ),
                      )}
                    </strong>
                  </div>
                </div>
              </>
            ) : (
              <Empty text="Run a simulation to inspect recorded spike activity." />
            )}
            <JobProgress job={job} onCancel={cancel} />
          </Panel>
          {r && (
            <>
              <div className="chart-grid">
                <Panel
                  title="Spike raster"
                  sub="Individual firing events across time"
                >
                  <Plot
                    data={raster}
                    height={245}
                    layout={{
                      xaxis: { title: "Time step" },
                      yaxis: { title: "Neuron index" },
                      showlegend: false,
                      shapes: [
                        {
                          type: "line",
                          x0: frame,
                          x1: frame,
                          y0: 0,
                          y1: 1,
                          yref: "paper",
                          line: { color: "#e1efff", width: 1 },
                        },
                      ],
                    }}
                  />
                </Panel>
                <Panel
                  title="Membrane potential"
                  sub={
                    "Selected neuron: layer " +
                    selected[0] +
                    " / " +
                    selected[1]
                  }
                >
                  <Plot
                    data={[
                      {
                        x: r.frames.map((f: any) => f.t),
                        y: r.frames.map(
                          (f: any) =>
                            f.potentials[selected[0]]?.[selected[1]] ?? 0,
                        ),
                        type: "scatter",
                        mode: "lines",
                        line: { color: "#56e2ec", width: 2 },
                      },
                    ]}
                    height={245}
                    layout={{
                      xaxis: { title: "Time step" },
                      yaxis: {
                        title:
                          r.config.neuron === "Izhikevich"
                            ? "Potential (mV)"
                            : "Potential (a.u.)",
                      },
                    }}
                  />
                </Panel>
                <Panel
                  title="Synaptic weight evolution"
                  sub={
                    r.protocol
                      ? "Mean absolute change from initial weights (fixed incoming budget)"
                      : "Legacy mean weights by layer"
                  }
                >
                  <Plot
                    data={r.initial_weights.map((_: any, l: number) => ({
                      x: r.frames.map((f: any) => f.t),
                      y: r.frames.map(
                        (f: any) =>
                          f.weight_delta_means?.[l] ?? f.weight_means[l],
                      ),
                      type: "scatter",
                      mode: "lines",
                      name: "Layer " + l + " → " + (l + 1),
                    }))}
                  />
                </Panel>
                {r.protocol && (
                  <Panel
                    title="Homeostatic threshold evolution"
                    sub="Actual mean threshold per layer"
                  >
                    <Plot
                      data={r.widths.slice(1).map((_: any, l: number) => ({
                        x: r.frames.map((f: any) => f.t),
                        y: r.frames.map((f: any) => f.threshold_means[l]),
                        type: "scatter",
                        mode: "lines",
                        name: "Layer " + (l + 1),
                      }))}
                    />
                  </Panel>
                )}
                <Panel
                  title="Layer firing frequency"
                  sub="Whole run vs final quarter"
                >
                  <Plot
                    data={[
                      {
                        type: "bar",
                        x: r.widths.map((_: any, i: number) => "Layer " + i),
                        y: r.rates.map((x: number) => 100 * x),
                        marker: { color: "#56e2ec" },
                        name: "Whole run",
                      },
                      ...(r.tail_rates
                        ? [
                            {
                              type: "bar",
                              x: r.widths.map(
                                (_: any, i: number) => "Layer " + i,
                              ),
                              y: r.tail_rates.map((x: number) => 100 * x),
                              marker: { color: "#a78bfa" },
                              name: "Final quarter",
                            },
                          ]
                        : []),
                    ]}
                    layout={{ yaxis: { title: "Firing fraction (%)" } }}
                  />
                </Panel>
              </div>
              <Export job={job} />
            </>
          )}
        </div>
      </div>
    </>
  );
}
