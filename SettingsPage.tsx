import { ArrowUpRight, RefreshCw } from "lucide-react";
import { simDefault, trainDefault } from "./config";
import { Button, Choice, Empty, heading, Panel } from "./ui";
export default function SettingsPage({ sys, train, setTrain, setSim }: any) {
  return (
    <>
      {heading(
        "LOCAL CONFIGURATION",
        "System settings",
        "Inspect the execution environment and configure the default training device.",
      )}
      <div className="chart-grid">
        <Panel title="Runtime environment" sub="Detected from backend">
          {sys ? (
            Object.entries(sys).map(([k, v]) => (
              <div className="kv" key={k}>
                <span>{k}</span>
                <b>{String(v ?? "Not available")}</b>
              </div>
            ))
          ) : (
            <Empty text="Connecting…" />
          )}
        </Panel>
        <Panel
          title="Compute preferences"
          sub="Applies to subsequent training runs"
        >
          <Choice
            label="Default device"
            value={train.device}
            options={["auto", "cpu", "cuda"]}
            onChange={(v: any) => setTrain({ ...train, device: v })}
          />
          <p className="note">
            Training uses one worker to avoid competing jobs on the GPU. For RTX
            3050, start with depth 2, batch size 64 and 12 simulation steps;
            decrease if CUDA runs out of memory.
          </p>
          <Button
            secondary
            onClick={() => {
              setTrain({ ...trainDefault });
              setSim({ ...simDefault });
            }}
          >
            <RefreshCw size={15} />
            Restore configuration defaults
          </Button>
        </Panel>
      </div>
      <Panel
        title="Developer resources"
        sub="OpenAPI reference and environment tooling"
      >
        <a
          className="btn secondary"
          href="/docs"
          target="_blank"
          rel="noreferrer"
        >
          REST API documentation <ArrowUpRight size={15} />
        </a>
        <p className="note">
          Local single-user service; bind to localhost. No account,
          authentication or remote multi-tenant serving is provided.
        </p>
      </Panel>
    </>
  );
}
