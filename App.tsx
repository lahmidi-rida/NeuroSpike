import {
  AlertTriangle,
  Settings2,
  ChevronRight,
  Cpu,
  Menu,
  RefreshCw,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Simulator } from "./Simulator";
import { api, Job, terminal, watch } from "./api";
import { nav, simDefault, trainDefault } from "./config";
import ArchitecturePage from "./ArchitecturePage";
import BenchmarkPage from "./BenchmarkPage";
import DatasetPage from "./DatasetPage";
import HistoryPage from "./HistoryPage";
import OverviewPage from "./OverviewPage";
import ReportsPage from "./ReportsPage";
import SettingsPage from "./SettingsPage";
import TrainingPage from "./TrainingPage";
export default function App() {
  const [page, setPage] = useState("Overview");
  const [menu, setMenu] = useState(false);
  const [all, setAll] = useState<Job[]>([]);
  const [active, setActive] = useState<Job | null>(null);
  const [simJob, setSimJob] = useState<Job | null>(null);
  const [detail, setDetail] = useState<Job | null>(null);
  const [latest, setLatest] = useState<Job | null>(null);
  const [latestReplication, setLatestReplication] = useState<Job | null>(null);
  const [sys, setSys] = useState<any>(null);
  const [ds, setDs] = useState<any[]>([]);
  const [err, setErr] = useState("");
  const [train, setTrain] = useState<any>(trainDefault);
  const [sim, setSim] = useState<any>(simDefault);
  const [parameter, setParameter] = useState("threshold");
  const [values, setValues] = useState("0.7, 1.0, 1.3");
  const [repeats, setRepeats] = useState(3);
  const [filter, setFilter] = useState("all");
  const [uploadName, setUploadName] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [stdp, setStdp] = useState<any>(null);
  const [plasticityRates, setPlasticityRates] = useState(
    "0, 0.005, 0.015, 0.03",
  );
  const [submitting, setSubmitting] = useState(false);
  const watchRef = useRef<null | (() => void)>(null);
  const navigate = (p: string) => {
    setPage(p);
    setMenu(false);
    setErr("");
    window.scrollTo(0, 0);
  };
  const refresh = async () => {
    try {
      const rows = await api<Job[]>("/jobs");
      setAll(rows);
      const recent = rows.find(
        (j) => j.kind === "training" && j.status === "completed",
      );
      if (recent) setLatest(await api("/jobs/" + recent.id));
      const rep = rows.find(
        (j) => j.kind === "replication" && j.status === "completed",
      );
      if (rep) setLatestReplication(await api("/jobs/" + rep.id));
      return rows;
    } catch (e) {
      setErr(String(e));
      return [];
    }
  };
  useEffect(() => {
    refresh();
    api("/system")
      .then(setSys)
      .catch((e) => setErr(String(e)));
    api<any[]>("/datasets")
      .then(setDs)
      .catch((e) => setErr(String(e)));
    api("/stdp")
      .then(setStdp)
      .catch(() => {});
    const t = setInterval(
      () =>
        api<Job[]>("/jobs")
          .then(setAll)
          .catch(() => {}),
      3500,
    );
    return () => {
      clearInterval(t);
      watchRef.current?.();
    };
  }, []);
  useEffect(() => {
    if ((page === "Overview" || page === "Neural simulator") && !simJob) {
      const j = all.find(
        (j) =>
          j.kind === "simulation" &&
          j.status === "completed" &&
          j.config.homeostasis !== undefined,
      );
      if (j)
        api<Job>("/jobs/" + j.id)
          .then(setSimJob)
          .catch((e) => setErr(String(e)));
    }
  }, [page, all, simJob]);
  const attach = (j: Job) => {
    watchRef.current?.();
    setActive(j);
    setDetail(j);
    if (j.kind === "simulation") setSimJob(j);
    watchRef.current = watch(
      j.id,
      (next) => {
        setActive(next);
        setDetail((d) => (d?.id === next.id ? next : d));
        if (next.kind === "simulation") setSimJob(next);
        if (terminal(next.status)) {
          refresh();
          if (next.status === "completed" && next.kind === "training")
            setLatest(next);
        }
      },
      setErr,
    );
  };
  const submit = async (path: string, cfg: any) => {
    if (submitting) return;
    setErr("");
    setSubmitting(true);
    try {
      const j = await api<Job>("/" + path, cfg);
      attach(j);
      refresh();
    } catch (e) {
      setErr(String(e));
    } finally {
      setSubmitting(false);
    }
  };
  const open = async (id: string, p = "Experiment history") => {
    try {
      const j = await api<Job>("/jobs/" + id);
      setDetail(j);
      if (!terminal(j.status)) attach(j);
      if (j.kind === "simulation" && p === "Neural simulator") setSimJob(j);
      navigate(p);
    } catch (e) {
      setErr(String(e));
    }
  };
  const cancel = async (j: Job | null = active) => {
    if (j)
      try {
        await api("/jobs/" + j.id + "/cancel", {});
        refresh();
      } catch (e) {
        setErr(String(e));
      }
  };
  const completed = all.filter((j) => j.status === "completed");
  const busy = submitting || !!(active && !terminal(active.status));
  const latestModels = latest?.result?.models;
  const updateTrain = (c: any) => setTrain(c);
  return (
    <div className="shell">
      <aside className={"sidebar " + (menu ? "open" : "")}>
        <div className="brand">
          <div className="brandmark">
            <img src="./neurospike.svg" alt="" width="34" height="31" />
          </div>
          <div>
            <b>
              Neuro<span>Spike</span>
            </b>
          </div>
        </div>
        <div className="nav-label">LABORATORY</div>
        <nav>
          {nav.map(([name, Icon], i) => (
            <div key={name}>
              {i === 6 && (
                <div className="nav-label section-label">RESOURCES</div>
              )}
              <button
                className={"nav-item " + (page === name ? "selected" : "")}
                onClick={() => navigate(name)}
              >
                <Icon size={18} />
                <span>{name}</span>
                {page === name && <i />}
              </button>
            </div>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="sys-card">
            <div className="split">
              <span>
                <i className={"dot " + (sys ? "on" : "")} />
                {sys ? "Recorded runtime" : "Connecting"}
              </span>
              <Cpu size={17} />
            </div>
            <b>{sys?.cuda ? sys.gpu : "CPU · saved runs"}</b>
            <small>{sys ? "PyTorch " + sys.torch : "Waiting for engine"}</small>
          </div>
          <div className="version">
            NEUROSPIKE <span>v2.2.0</span>
          </div>
        </div>
      </aside>
      <main>
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="mobile-menu icon-button"
              onClick={() => setMenu(!menu)}
            >
              <Menu size={22} />
            </button>
            <span>NeuroSpike</span>
            <ChevronRight size={15} />
            <b>{page}</b>
          </div>
          <div className="header-right">
            <span className="connection">
              <i className={"dot " + (sys ? "on" : "")} />
              {sys ? "Preview mode" : "Connecting"}
            </span>
            <span className="divider-v" />
            <button
              className="icon-button"
              title="Refresh research history"
              onClick={refresh}
            >
              <RefreshCw size={17} />
            </button>
            <button
              className="icon-button"
              aria-label="System settings"
              onClick={() => navigate("System settings")}
            >
              <Settings2 size={18} />
            </button>
          </div>
        </header>
        <div className="content">
          {err && (
            <div role="alert" className="error">
              <AlertTriangle size={17} />
              <span>{err}</span>
              <button onClick={() => setErr("")} className="icon-button">
                <X size={17} />
              </button>
            </div>
          )}
          {page === "Overview" && (
            <OverviewPage
              simJob={simJob}
              latestReplication={latestReplication}
              latest={latest}
              latestModels={latestModels}
              completed={completed}
              all={all}
              sys={sys}
              navigate={navigate}
              open={open}
            />
          )}
          {page === "Neural simulator" && (
            <Simulator
              config={sim}
              setConfig={setSim}
              job={simJob}
              submit={submit}
              cancel={() => cancel(simJob)}
            />
          )}
          {page === "Architecture builder" && (
            <ArchitecturePage
              train={train}
              setTrain={setTrain}
              ds={ds}
              navigate={navigate}
              updateTrain={updateTrain}
            />
          )}
          {page === "Training laboratory" && (
            <TrainingPage
              train={train}
              updateTrain={updateTrain}
              ds={ds}
              active={active}
              latest={latest}
              submit={submit}
              cancel={cancel}
              open={open}
              busy={busy}
            />
          )}
          {page === "Benchmark center" && (
            <BenchmarkPage
              latestReplication={latestReplication}
              detail={detail}
              latest={latest}
              all={all}
              parameter={parameter}
              setParameter={setParameter}
              values={values}
              setValues={setValues}
              repeats={repeats}
              setRepeats={setRepeats}
              train={train}
              active={active}
              submit={submit}
              cancel={cancel}
              busy={busy}
              open={open}
              navigate={navigate}
              stdp={stdp}
              sim={sim}
              plasticityRates={plasticityRates}
              setPlasticityRates={setPlasticityRates}
            />
          )}
          {page === "Experiment history" && (
            <HistoryPage
              all={all}
              filter={filter}
              setFilter={setFilter}
              detail={detail}
              refresh={refresh}
              open={open}
              cancel={cancel}
            />
          )}
          {page === "Dataset manager" && (
            <DatasetPage
              ds={ds}
              setDs={setDs}
              train={train}
              setTrain={setTrain}
              navigate={navigate}
              uploadName={uploadName}
              setUploadName={setUploadName}
              uploadFile={uploadFile}
              setUploadFile={setUploadFile}
              submitting={submitting}
              setSubmitting={setSubmitting}
              setErr={setErr}
            />
          )}
          {page === "Research reports" && <ReportsPage completed={completed} />}
          {page === "System settings" && (
            <SettingsPage
              sys={sys}
              train={train}
              setTrain={setTrain}
              setSim={setSim}
            />
          )}
          <footer>
            <span>NeuroSpike research platform</span>
            <span>Local workspace</span>
          </footer>
        </div>
      </main>
    </div>
  );
}
