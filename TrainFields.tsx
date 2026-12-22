import { encodings, neurons } from "./config";
import { Choice, Field, NumberField } from "./ui";
export function TrainFields({ c, set, ds }: any) {
  const update = (k: string, v: any) => set({ ...c, [k]: v });
  return (
    <div className="form-grid">
      <Choice
        label="Dataset"
        value={c.dataset}
        onChange={(v: any) => update("dataset", v)}
        options={ds}
      />
      <Choice
        label="Model comparison"
        value={c.model}
        onChange={(v: any) => update("model", v)}
        options={["both", "ANN", "SNN"]}
      />
      <Choice
        label="Neuron model"
        value={c.neuron}
        onChange={(v: any) => update("neuron", v)}
        options={neurons}
      />
      <Choice
        label="Spike encoding"
        value={c.encoding}
        onChange={(v: any) => update("encoding", v)}
        options={encodings}
      />
      <Field label="Hidden layers (comma-separated)">
        <input
          value={c.hiddenText ?? c.hidden.join(", ")}
          onChange={(e) =>
            set({
              ...c,
              hiddenText: e.target.value,
              hidden: e.target.value.split(",").map(Number),
            })
          }
        />
      </Field>
      <Choice
        label="Evaluation partition"
        value={c.evaluation_split}
        onChange={(v: any) => update("evaluation_split", v)}
        options={[
          { id: "validation", name: "Validation (development)" },
          { id: "test", name: "Test (locked final run only)" },
        ]}
      />
      <Choice
        label="Device"
        value={c.device}
        onChange={(v: any) => update("device", v)}
        options={["auto", "cpu", "cuda"]}
      />
      {[
        ["epochs", "Epochs", 1, 100, 1],
        ["batch_size", "Batch size", 1, 512, 1],
        ["steps", "Simulation steps", 2, 128, 1],
        ["limit", "Train-pool cap (before validation)", 100, 60000, 100],
        ["lr", "Learning rate", 0.00001, 0.1, 0.0001],
        ["threshold", "Firing threshold", 0.01, 5, 0.1],
        ["decay", "Membrane decay", 0, 1, 0.01],
        ["adaptation", "Adaptation strength", 0, 2, 0.05],
        ["noise", "Evaluation noise σ", 0, 1, 0.05],
        ["sparsity", "Weight sparsity", 0, 0.99, 0.05],
        ["seed", "Training seed", 0, 4294967295, 1],
        ["split_seed", "Fixed data split seed", 0, 4294967295, 1],
        ["validation_fraction", "Validation fraction", 0.05, 0.3, 0.05],
      ].map(([k, label, min, max, step]: any) => (
        <NumberField
          key={k}
          label={label}
          value={c[k]}
          min={min}
          max={max}
          step={step}
          onChange={(v: any) => update(k, v)}
        />
      ))}
    </div>
  );
}
