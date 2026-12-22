import { FileText } from "lucide-react";
import { Job } from "./api";
import { date, short } from "./config";
import { Empty, Export, heading, Panel } from "./ui";
export default function ReportsPage({ completed }: any) {
  return (
    <>
      {heading(
        "SCIENTIFIC OUTPUT",
        "Research reports",
        "Download self-contained research documents backed only by completed experimental results.",
      )}
      <Panel
        title="Available reports"
        sub="HTML research report, raw JSON or CSV. Print HTML to PDF in your browser."
      >
        {completed.length ? (
          completed.map((j: Job) => (
            <div key={j.id} className="report-row">
              <div className="module-icon">
                <FileText size={20} />
              </div>
              <div>
                <b>
                  {j.kind === "simulation"
                    ? "Neural dynamics"
                    : j.kind === "sweep"
                      ? "Parameter sweep: " + j.config.parameter
                      : j.kind === "plasticity"
                        ? "STDP plasticity sweep"
                        : j.kind === "replication"
                          ? "Paired seed replication"
                          : "Model benchmark: " + j.config.dataset}
                </b>
                <span>
                  #{short(j.id)} · {date(j.created)}
                </span>
              </div>
              <Export job={j} />
            </div>
          ))
        ) : (
          <Empty />
        )}
      </Panel>
    </>
  );
}
