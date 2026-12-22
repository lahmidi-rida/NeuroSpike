import { ChevronRight, RefreshCw } from "lucide-react";
import {
  BenchmarkView,
  PlasticityView,
  ReplicationView,
  SweepView,
} from "./BenchmarkViews";
import { Job } from "./api";
import { date, short } from "./config";
import {
  Button,
  Choice,
  Export,
  heading,
  JobProgress,
  JobTable,
  Panel,
} from "./ui";
export default function HistoryPage({
  all,
  filter,
  setFilter,
  detail,
  refresh,
  open,
  cancel,
}: any) {
  return (
    <>
      {heading(
        "EXPERIMENT RECORDS",
        "Experiment history",
        "Inspect, recover and export completed or interrupted runs.",
        <Button secondary onClick={refresh}>
          <RefreshCw size={16} />
          Refresh
        </Button>,
      )}
      <Panel
        title="All experiments"
        action={
          <Choice
            label="Status"
            value={filter}
            options={[
              "all",
              "completed",
              "running",
              "queued",
              "failed",
              "cancelled",
            ]}
            onChange={setFilter}
          />
        }
      >
        <JobTable
          jobs={all.filter((x: Job) => filter === "all" || x.status === filter)}
          onSelect={open}
        />
      </Panel>
      {detail && (
        <>
          <Panel
            title={"Experiment #" + short(detail.id)}
            sub={detail.kind + " · " + date(detail.created)}
            action={detail.status === "completed" && <Export job={detail} />}
          >
            <JobProgress job={detail} onCancel={() => cancel(detail)} />
            <details>
              <summary>Configuration</summary>
              <pre>{JSON.stringify(detail.config, null, 2)}</pre>
            </details>
            {detail.kind === "simulation" && detail.status === "completed" && (
              <Button onClick={() => open(detail.id, "Neural simulator")}>
                Open neural trace <ChevronRight size={16} />
              </Button>
            )}
          </Panel>
          {detail.status === "completed" && detail.kind === "training" && (
            <BenchmarkView job={detail} />
          )}
          {detail.status === "completed" && detail.kind === "sweep" && (
            <SweepView job={detail} />
          )}
          {detail.status === "completed" && detail.kind === "plasticity" && (
            <PlasticityView job={detail} />
          )}
          {detail.status === "completed" && detail.kind === "replication" && (
            <ReplicationView job={detail} />
          )}
        </>
      )}
    </>
  );
}
