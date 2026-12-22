import {
  Pause,
  Play,
  Plus,
  Activity,
  ChartColumnIncreasing,
} from "lucide-react";
import { useState, useEffect } from "react";
import { Button, JobTable, Empty } from "./ui";
import { NetDiagram } from "./Simulator";
import Plot from "./Plot";

function Replay({ job }: { job: any }) {
  // Open on the first frame with activity across every layer, if available.
  const [step, setStep] = useState(() =>
    Math.max(
      0,
      job.result.frames.findIndex((f: any) =>
        f.spikes.every((layer: number[]) => layer.some(Boolean)),
      ),
    ),
  );
  const [play, setPlay] = useState(false);
  const [selected, select] = useState([1, 0]);
  const result = job.result;
  const count = result.frames.length;
  useEffect(() => {
    if (!play) return;
    const timer = setInterval(() => setStep((s) => (s + 1) % count), 180);
    return () => clearInterval(timer);
  }, [play, count]);
  const [layer, index] = selected;
  return (
    <>
      <div className="scope">
        <NetDiagram
          result={result}
          frame={step}
          selected={selected}
          onSelect={select}
        />
      </div>
      <div className="transport">
        <button
          aria-label={play ? "Pause replay" : "Play replay"}
          onClick={() => setPlay(!play)}
        >
          {play ? <Pause size={15} /> : <Play fill="currentColor" size={15} />}
        </button>
        <input
          aria-label="Simulation step"
          type="range"
          min={1}
          max={count}
          value={step + 1}
          onChange={(e) => {
            setPlay(false);
            setStep(+e.target.value - 1);
          }}
        />
        <code>
          {step + 1} / {count}
        </code>
      </div>
      <div className="scope-summary">
        Layer {layer} · Neuron {index}{" "}
        <span>
          Potential{" "}
          <b>{result.frames[step].potentials[layer][index].toFixed(3)}</b>
        </span>
      </div>
    </>
  );
}
function Comparison({ result }: { result: any }) {
  const { runs, summary } = result;
  const colors = ["#53e2ed", "#b299ff"];
  return (
    <>
      <div className="means">
        {["ANN", "SNN"].map((name, i) => (
          <div key={name}>
            <span>
              <i style={{ background: colors[i] }} />
              {name}
            </span>
            <strong>
              {(summary[name].accuracy.mean * 100).toFixed(3)}
              <small>%</small>
            </strong>
          </div>
        ))}
      </div>
      <Plot
        height={222}
        data={["ANN", "SNN"].map((name, i) => ({
          name,
          type: "scatter",
          mode: "markers",
          x: runs.map((r: any) => "Seed " + r.config.seed),
          y: runs.map((r: any) => 100 * r.models[name].accuracy),
          marker: {
            color: colors[i],
            size: i ? 9 : 14,
            symbol: i ? "diamond" : "circle-open",
            line: { width: 2, color: colors[i] },
          },
          hovertemplate: "%{x} · %{y:.2f}%",
        }))}
        layout={{
          margin: { l: 54, r: 18, b: 32, t: 8 },
          showlegend: false,
          hovermode: "x unified",
          hoverlabel: { bgcolor: "#181e30" },
          xaxis: { type: "category", showgrid: false, automargin: true },
          yaxis: { ticksuffix: "%", nticks: 5 },
        }}
      />
      <div className="scope-summary">
        {runs.length} paired seeds
        <span>{runs[0].evaluation_samples.toLocaleString()} test images</span>
      </div>
    </>
  );
}
export default function OverviewPage({
  latestReplication,
  simJob,
  completed,
  all,
  navigate,
  open,
}: any) {
  const paired = latestReplication?.result;
  const replay =
    simJob?.status === "completed" && simJob.result?.frames?.length;
  return (
    <>
      <div className="page-heading">
        <div>
          <h1>Research overview</h1>
          <p>
            {completed.length} completed experiments ·{" "}
            {all.filter((j: any) => j.status === "running").length} running
          </p>
        </div>
        <Button onClick={() => navigate("Training laboratory")}>
          <Plus size={17} />
          New experiment
        </Button>
      </div>
      <div className="instruments">
        <section className="instrument">
          <button
            className="instrumentTitle"
            onClick={() => navigate("Neural simulator")}
          >
            <Activity size={19} />
            Network activity
          </button>
          <p>
            {replay
              ? simJob.config.neuron +
                " · " +
                simJob.config.encoding +
                " encoding · Simulation replay"
              : "No saved simulation"}
          </p>
          {replay ? (
            <Replay key={simJob.id} job={simJob} />
          ) : (
            <Button secondary onClick={() => navigate("Neural simulator")}>
              Open simulator
            </Button>
          )}
        </section>
        <section className="instrument comparison">
          <button
            className="instrumentTitle"
            onClick={() => navigate("Benchmark center")}
          >
            <ChartColumnIncreasing size={19} />
            Test accuracy
          </button>
          <p>
            {paired
              ? paired.runs[0].dataset.toUpperCase() +
                " · Latest paired benchmark"
              : "Run a paired benchmark to compare models"}
          </p>
          {paired ? <Comparison result={paired} /> : <Empty />}
        </section>
      </div>
      <section className="panel recent">
        <div className="panel-head">
          <h3>Recent experiments</h3><button className="text-button" onClick={() => document.querySelector<HTMLDialogElement>("#study")?.showModal()}>Early exit study</button>
          <button
            className="text-button"
            onClick={() => navigate("Experiment history")}
          >
            View history
          </button>
        </div>
        <JobTable jobs={all.slice(0, 5)} onSelect={open} />
      </section>
    </>
  );
}
