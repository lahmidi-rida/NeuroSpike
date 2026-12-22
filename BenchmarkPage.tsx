import { Play, Plus } from "lucide-react";
import {
  BenchmarkView,
  PlasticityView,
  ReplicationView,
  SweepView,
} from "./BenchmarkViews";
import Plot from "./Plot";
import { Job } from "./api";
import { date, encodings, neurons, short } from "./config";
import {
  Button,
  Choice,
  Field,
  heading,
  JobProgress,
  NumberField,
  Panel,
} from "./ui";
export default function BenchmarkPage({
  latestReplication,
  detail,
  latest,
  all,
  parameter,
  setParameter,
  values,
  setValues,
  repeats,
  setRepeats,
  train,
  active,
  submit,
  cancel,
  busy,
  open,
  navigate,
  stdp,
  sim,
  plasticityRates,
  setPlasticityRates,
}: any) {
  return (
    <>
      {heading(
        "COMPARATIVE ANALYSIS",
        "Benchmark center",
        "Measured ANN/SNN performance and reproducible parameter sweeps.",
        <Button secondary onClick={() => navigate("Training laboratory")}>
          <Plus size={16} />
          New benchmark
        </Button>,
      )}
      <Panel
        title="Predeclared paired protocol"
        sub="At least five distinct seeds and fixed data split. Test results are reserved for locked runs; historic v1 used an official-test subset."
      >
        <div className="readout">
          Full MNIST: 54,000 fit · 6,000 reserved validation · 10,000 test ·
          seeds 42–46 · 12 epochs
        </div>
        <Button
          disabled={busy}
          onClick={() =>
            submit("replications", {
              base: {
                ...train,
                dataset: "mnist",
                model: "both",
                neuron: "LIF",
                encoding: "rate",
                hidden: [128, 64],
                steps: 12,
                epochs: 12,
                batch_size: 512,
                lr: 0.002,
                limit: 60000,
                split_seed: 2026,
                validation_fraction: 0.1,
                evaluation_split: "test",
                device: train.device,
                noise: 0,
                sparsity: 0,
                threshold: 1,
                adaptation: 0.15,
                decay: 0.9,
              },
              seeds: [42, 43, 44, 45, 46],
            })
          }
        >
          <Play size={16} />
          Run full paired benchmark
        </Button>
        {active?.kind === "replication" && (
          <JobProgress job={active} onCancel={() => cancel()} />
        )}
      </Panel>
      {active?.kind === "replication" && active.status === "completed" ? (
        <ReplicationView job={active} />
      ) : (
        latestReplication && <ReplicationView job={latestReplication} />
      )}
      <Panel
        title="Single-run records"
        sub="Choose an exploratory or legacy experiment; do not infer general superiority"
      >
        <Choice
          label="Experiment"
          value={
            detail?.kind === "training" && detail.status === "completed"
              ? detail.id
              : latest?.id || ""
          }
          onChange={(id: any) => open(id, "Benchmark center")}
          options={[
            ...all
              .filter(
                (j: Job) => j.kind === "training" && j.status === "completed",
              )
              .map((j: Job) => ({
                id: j.id,
                name:
                  short(j.id) +
                  " · " +
                  j.config.dataset +
                  " · " +
                  date(j.created),
              })),
          ]}
        />
      </Panel>
      <BenchmarkView
        job={
          detail?.kind === "training" && detail.status === "completed"
            ? detail
            : latest
        }
      />
      <Panel
        title="Research experiment laboratory"
        sub="Exploratory validation-only runs; the test partition is not evaluated. Configure the base model in Training laboratory."
      >
        <div className="form-grid">
          <Choice
            label="Variable"
            value={parameter}
            options={[
              "threshold",
              "steps",
              "noise",
              "neuron",
              "encoding",
              "sparsity",
            ]}
            onChange={(v: any) => {
              setParameter(v);
              setValues(
                (
                  {
                    threshold: "0.7, 1.0, 1.3",
                    steps: "6, 12, 24",
                    noise: "0, 0.1, 0.3",
                    neuron: neurons.join(", "),
                    encoding: encodings.join(", "),
                    sparsity: "0, 0.3, 0.6",
                  } as any
                )[v],
              );
            }}
          />
          <Field label="Comma-separated values">
            <input value={values} onChange={(e) => setValues(e.target.value)} />
          </Field>
          <NumberField
            label="Independent repeats"
            value={repeats}
            min={1}
            max={10}
            onChange={setRepeats}
          />
          <Field label="Base configuration">
            <div className="readout">
              {train.dataset} · {train.model} · {train.epochs} epochs
            </div>
          </Field>
        </div>
        <Button
          disabled={busy}
          onClick={() =>
            submit("experiments", {
              base: train,
              parameter,
              values: values
                .split(",")
                .map((x: string) =>
                  ["neuron", "encoding"].includes(parameter)
                    ? x.trim()
                    : Number(x.trim()),
                ),
              repeats,
            })
          }
        >
          <Play size={16} />
          Run parameter sweep
        </Button>
        {active?.kind === "sweep" && (
          <JobProgress job={active} onCancel={() => cancel()} />
        )}
      </Panel>
      {active?.kind === "sweep" && active.status === "completed" && (
        <SweepView job={active} />
      )}
      <Panel
        title="STDP learning window"
        sub="Analytical pair-based update rule; compare learning rates with independent seeded simulations."
      >
        <div className="form-grid">
          <Field label="STDP learning rates">
            <input
              value={plasticityRates}
              onChange={(e) => setPlasticityRates(e.target.value)}
            />
          </Field>
          <Field label="Base simulation">
            <div className="readout">
              {sim.neuron} · {sim.steps} steps · {repeats} repeats
            </div>
          </Field>
        </div>
        <Button
          disabled={busy}
          onClick={() =>
            submit("plasticity", {
              base: sim,
              rates: plasticityRates
                .split(",")
                .map((x: string) => Number(x.trim())),
              repeats,
            })
          }
        >
          <Play size={16} />
          Run STDP sweep
        </Button>
        {active?.kind === "plasticity" && (
          <JobProgress job={active} onCancel={() => cancel()} />
        )}
        {stdp && (
          <Plot
            data={[
              {
                type: "scatter",
                mode: "lines",
                x: stdp.delta_ms,
                y: stdp.weight_update,
                line: { color: "#a78bfa" },
              },
            ]}
            layout={{
              xaxis: { title: "Post − pre spike time (ms)" },
              yaxis: { title: "Weight change" },
            }}
          />
        )}
      </Panel>
      {active?.kind === "plasticity" && active.status === "completed" && (
        <PlasticityView job={active} />
      )}
    </>
  );
}
