import { ChevronRight, Play } from "lucide-react";
import { BenchmarkView } from "./BenchmarkViews";
import { TrainFields } from "./TrainFields";
import { pct, short } from "./config";
import { Button, Empty, heading, JobProgress, Panel } from "./ui";
export default function TrainingPage({
  train,
  updateTrain,
  ds,
  active,
  latest,
  submit,
  cancel,
  open,
  busy,
}: any) {
  return (
    <>
      {heading(
        "SUPERVISED LEARNING",
        "Training laboratory",
        "Configure and execute real supervised ANN and SNN runs.",
        <Button disabled={busy} onClick={() => submit("training", train)}>
          <Play size={16} />
          Start training
        </Button>,
      )}
      <div className="training-layout">
        <Panel
          title="Hyperparameters"
          sub="Optimized starting defaults for a 4 GB laptop GPU"
        >
          <TrainFields c={train} set={updateTrain} ds={ds} />
        </Panel>
        <div className="stack">
          <Panel
            title="Run monitor"
            sub="Real-time backend progress via WebSocket"
          >
            {active?.kind === "training" ? (
              <JobProgress job={active} onCancel={() => cancel()} />
            ) : (
              <Empty text="Start training to see live epoch progress." />
            )}
          </Panel>
          {latest && (
            <Panel
              title="Most recent completed training"
              sub={latest.result.dataset + " · " + short(latest.id)}
            >
              <div className="mini-metrics">
                {Object.entries(latest.result.models).map(([k, m]: any) => (
                  <div key={k}>
                    <span>{k} accuracy</span>
                    <strong>{pct(m.accuracy)}</strong>
                  </div>
                ))}
              </div>
              <Button
                secondary
                onClick={() => open(latest.id, "Benchmark center")}
              >
                Inspect benchmarks <ChevronRight size={16} />
              </Button>
            </Panel>
          )}
        </div>
      </div>
      {active?.kind === "training" && active.status === "completed" && (
        <BenchmarkView job={active} />
      )}
    </>
  );
}
