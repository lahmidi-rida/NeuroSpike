import { ChevronRight, Database, Plus } from "lucide-react";
import { api } from "./api";
import { Button, Field, heading, Panel } from "./ui";
export default function DatasetPage({
  ds,
  setDs,
  train,
  setTrain,
  navigate,
  uploadName,
  setUploadName,
  uploadFile,
  setUploadFile,
  submitting,
  setSubmitting,
  setErr,
}: any) {
  return (
    <>
      {heading(
        "DATA MANAGEMENT",
        "Dataset manager",
        "Use bundled datasets or validated local user datasets.",
      )}
      <div className="dataset-grid">
        {ds.map((d: any) => (
          <Panel
            key={d.id}
            title={d.name}
            sub={d.shape}
            action={<Database size={20} className="accent" />}
          >
            <p>{d.description}</p>
            <small className="subtle">Source: {d.source}</small>
            <div className="actions">
              <Button
                secondary
                onClick={() => {
                  setTrain({ ...train, dataset: d.id });
                  navigate("Training laboratory");
                }}
              >
                Use dataset <ChevronRight size={14} />
              </Button>
            </div>
          </Panel>
        ))}
      </div>
      <Panel
        title="Upload custom dataset"
        sub="NPZ format: X (nonnegative samples × features), y (1D integer labels). 30 MB upload cap."
      >
        <div className="form-grid">
          <Field label="Dataset identifier">
            <input
              value={uploadName}
              onChange={(e) => setUploadName(e.target.value)}
              placeholder="my_dataset"
            />
          </Field>
          <Field label="NPZ file">
            <input
              type="file"
              accept=".npz"
              onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
            />
          </Field>
        </div>
        <Button
          disabled={!uploadFile || !uploadName || submitting}
          onClick={async () => {
            if (!uploadFile) return;
            setSubmitting(true);
            try {
              const body = new FormData();
              body.append("file", uploadFile);
              await api("/datasets/" + encodeURIComponent(uploadName), body);
              setDs(await api("/datasets"));
              setUploadName("");
              setUploadFile(null);
              setErr("");
            } catch (e) {
              setErr(String(e));
            } finally {
              setSubmitting(false);
            }
          }}
        >
          <Plus size={16} />
          Upload dataset
        </Button>
      </Panel>
    </>
  );
}
