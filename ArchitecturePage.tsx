import { Activity, ChevronRight, Database, Layers, Plus } from "lucide-react";
import { TrainFields } from "./TrainFields";
import { Button, heading, Panel } from "./ui";
export default function ArchitecturePage({
  train,
  setTrain,
  ds,
  navigate,
  updateTrain,
}: any) {
  return (
    <>
      {heading(
        "MODEL DESIGN",
        "Architecture builder",
        "Define equivalent feed-forward architectures before training.",
        <Button onClick={() => navigate("Training laboratory")}>
          Use in training <ChevronRight size={16} />
        </Button>,
      )}
      <Panel
        title="Network topology"
        sub="Hidden widths are shared by ANN and SNN; dataset determines input and class count."
      >
        <div className="architecture">
          <div className="layer-box input-layer">
            <Database />
            <b>Input</b>
            <small>
              {ds.find((x: any) => x.id === train.dataset)?.shape ||
                "Dataset features"}
            </small>
          </div>
          {train.hidden.map((n: number, i: number) => (
            <div className="layer-segment" key={i}>
              <ChevronRight size={22} />
              <div className="layer-box">
                <Layers />
                <b>Hidden {i + 1}</b>
                <input
                  aria-label={"Width " + (i + 1)}
                  type="number"
                  min={2}
                  max={1024}
                  value={n}
                  onChange={(e) =>
                    setTrain({
                      ...train,
                      hiddenText: undefined,
                      hidden: train.hidden.map((v: number, j: number) =>
                        i === j ? +e.target.value : v,
                      ),
                    })
                  }
                />
                <small>{train.neuron} / ReLU</small>
                {train.hidden.length > 1 && (
                  <button
                    className="text-button"
                    onClick={() =>
                      setTrain({
                        ...train,
                        hiddenText: undefined,
                        hidden: train.hidden.filter(
                          (_: any, j: number) => i !== j,
                        ),
                      })
                    }
                  >
                    Remove
                  </button>
                )}
              </div>
            </div>
          ))}
          <ChevronRight size={22} />
          <div className="layer-box output-layer">
            <Activity />
            <b>Output</b>
            <small>Class logits</small>
          </div>
          <Button
            secondary
            disabled={train.hidden.length >= 5}
            onClick={() =>
              setTrain({
                ...train,
                hiddenText: undefined,
                hidden: [...train.hidden, 64],
              })
            }
          >
            <Plus size={16} />
            Add layer
          </Button>
        </div>
      </Panel>
      <Panel title="Model configuration" sub="Applies to future runs">
        <TrainFields c={train} set={updateTrain} ds={ds} />
      </Panel>
    </>
  );
}
