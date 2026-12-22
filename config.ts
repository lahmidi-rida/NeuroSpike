import {
  Layers,
  ChartColumnIncreasing,
  Database,
  FileText,
  FlaskConical,
  History,
  LayoutGrid,
  Network,
  Settings,
} from "lucide-react";
export const nav = [
  ["Overview", LayoutGrid],
  ["Neural simulator", Network],
  ["Architecture builder", Layers],
  ["Training laboratory", FlaskConical],
  ["Benchmark center", ChartColumnIncreasing],
  ["Experiment history", History],
  ["Dataset manager", Database],
  ["Research reports", FileText],
  ["System settings", Settings],
] as const;
export const trainDefault = {
  dataset: "digits",
  model: "both",
  neuron: "LIF",
  encoding: "rate",
  hidden: [128, 64],
  steps: 12,
  threshold: 1,
  decay: 0.9,
  adaptation: 0.15,
  epochs: 3,
  split_seed: 2026,
  validation_fraction: 0.1,
  evaluation_split: "validation",
  batch_size: 64,
  lr: 0.001,
  seed: 42,
  limit: 2500,
  noise: 0,
  sparsity: 0,
  device: "auto",
};
export const simDefault = {
  neuron: "LIF",
  encoding: "rate",
  layers: [12, 16, 8],
  steps: 100,
  threshold: 1,
  decay: 0.9,
  input_rate: 0.7,
  adaptation: 0.15,
  stdp: true,
  stdp_lr: 0.015,
  stdp_depression_ratio: 1,
  weight_normalization: true,
  homeostasis: true,
  target_rate: 0.22,
  homeostasis_lr: 0.035,
  synaptic_budget: 1.5,
  seed: 42,
};
export const neurons = ["LIF", "IF", "Izhikevich", "Adaptive LIF"];
export const encodings = ["rate", "temporal", "population"];
export const format = (n: any, d = 2) =>
  typeof n === "number"
    ? n.toLocaleString(undefined, { maximumFractionDigits: d })
    : "—";
export const pct = (n: any) =>
  typeof n === "number" ? (n * 100).toFixed(1) + "%" : "—";
export const short = (s: string) => s.slice(0, 8);
export const date = (n: number) => new Date(n * 1000).toLocaleString();
