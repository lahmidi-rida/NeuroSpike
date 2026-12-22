import {
  BrainCircuit,
  ChevronRight,
  Download,
  FileText,
  Square,
} from "lucide-react";
import type { Job } from "./api";
import { terminal } from "./api";
import { date, format, pct, short } from "./config";
export function Button({
  children,
  onClick,
  secondary = false,
  disabled = false,
}: any) {
  return (
    <button
      type="button"
      onClick={onClick}
      disabled={disabled}
      className={"btn " + (secondary ? "secondary" : "primary")}
    >
      {children}
    </button>
  );
}
export function Panel({ title, sub, action, children, className = "" }: any) {
  return (
    <section className={"panel " + className}>
      <div className="panel-head">
        <div>
          <h3>{title}</h3>
          {sub && <p>{sub}</p>}
        </div>
        {action}
      </div>
      {children}
    </section>
  );
}
export function Field({ label, children, help }: any) {
  return (
    <label className="field">
      <span>{label}</span>
      {children}
      {help && <small>{help}</small>}
    </label>
  );
}
export function NumberField({
  label,
  value,
  onChange,
  min,
  max,
  step = 1,
  help,
}: any) {
  return (
    <Field label={label} help={help}>
      <input
        type="number"
        value={value}
        min={min}
        max={max}
        step={step}
        onChange={(e) =>
          onChange(e.target.value === "" ? "" : Number(e.target.value))
        }
      />
    </Field>
  );
}
export function Choice({ label, value, onChange, options }: any) {
  return (
    <Field label={label}>
      <select value={value} onChange={(e) => onChange(e.target.value)}>
        {options.map((x: any) => (
          <option
            key={typeof x === "string" ? x : x.id}
            value={typeof x === "string" ? x : x.id}
          >
            {typeof x === "string" ? x : x.name}
          </option>
        ))}
      </select>
    </Field>
  );
}
export function Status({ status }: any) {
  return (
    <span className={"status " + status}>
      <i />
      {status}
    </span>
  );
}
export function Export({ job }: { job: Job }) {
  return (
    <div className="actions">
      <a
        className="btn secondary"
        href={"/api/jobs/" + job.id + "/export/json"}
      >
        <Download size={15} />
        JSON
      </a>
      <a className="btn secondary" href={"/api/jobs/" + job.id + "/export/csv"}>
        <Download size={15} />
        CSV
      </a>
      <a
        className="btn secondary"
        href={"/api/jobs/" + job.id + "/export/report"}
      >
        <FileText size={15} />
        Report
      </a>
    </div>
  );
}
export function Stat({ name, value, sub, icon: Icon, color = "cyan" }: any) {
  return (
    <div className="stat">
      <div className="stat-top">
        <span>{name}</span>
        <div className={"stat-icon " + color}>
          <Icon size={19} />
        </div>
      </div>
      <strong>{value}</strong>
      <small>{sub}</small>
    </div>
  );
}
export function Empty({ text = "No completed experiment yet.", action }: any) {
  return (
    <div className="empty">
      <BrainCircuit size={30} />
      <p>{text}</p>
      {action}
    </div>
  );
}
export function JobTable({ jobs, onSelect }: any) {
  return jobs.length ? (
    <div className="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Experiment</th>
            <th>Type</th>
            <th>Configuration</th>
            <th>Status</th>
            <th>Created</th>
            <th />
          </tr>
        </thead>
        <tbody>
          {jobs.map((j: Job) => (
            <tr
              key={j.id}
              onClick={() => onSelect(j.id)}
              tabIndex={0}
              onKeyDown={(e) => {
                if (e.key === "Enter") onSelect(j.id);
              }}
            >
              <td className="mono">#{short(j.id)}</td>
              <td className="capitalize">{j.kind}</td>
              <td>
                {j.config.base?.dataset ||
                  j.config.dataset ||
                  j.config.parameter ||
                  j.config.neuron ||
                  "—"}
              </td>
              <td>
                <Status status={j.status} />
              </td>
              <td>{date(j.created)}</td>
              <td>
                <ChevronRight size={16} />
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  ) : (
    <Empty />
  );
}
export function JobProgress({ job, onCancel }: any) {
  if (!job) return null;
  let e = job.event || {};
  return (
    <div className="job-progress">
      <div className="split">
        <div>
          <span className="mono subtle">RUN #{short(job.id)}</span>
          <Status status={job.status} />
        </div>
        {!terminal(job.status) && (
          <Button secondary onClick={onCancel}>
            <Square size={14} />
            Cancel
          </Button>
        )}
      </div>
      {!terminal(job.status) && (
        <>
          <div className="progress">
            <i
              style={{ width: Math.min(100, 100 * (e.progress || 0)) + "%" }}
            />
          </div>
          <div className="split subtle">
            <span>
              {e.message || e.phase || "Waiting in queue"} {e.model || ""}{" "}
              {e.epoch
                ? "· Epoch " + e.epoch + "/" + (e.epochs || job.config.epochs)
                : ""}
            </span>
            <span>{pct(e.progress || 0)}</span>
          </div>
        </>
      )}
      {e.loss !== undefined && (
        <div className="subtle">
          Loss {format(e.loss, 4)} · Training accuracy {pct(e.accuracy)}
        </div>
      )}
      {job.error && <div className="error">{job.error}</div>}
    </div>
  );
}
export function heading(
  eyebrow: string,
  title: string,
  sub: string,
  action?: any,
) {
  return (
    <div className="page-heading">
      <div>
        <div className="eyebrow">{eyebrow}</div>
        <h1>{title}</h1>
        <p>{sub}</p>
      </div>
      {action}
    </div>
  );
}
