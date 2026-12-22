"""Reproducible training, held-out evaluation and explicitly labeled energy estimates."""

import time, random, platform, threading, os
from pathlib import Path
import numpy as np
import torch
from torch import nn
from sklearn.metrics import precision_recall_fscore_support, confusion_matrix, accuracy_score
from datasets import load_data
from models import Network
from config import TrainConfig
import psutil


class Cancelled(Exception):
    pass


def check(cancel):
    if cancel():
        raise Cancelled("Cancelled by user")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def device_for(name):
    if name == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable.")
    return torch.device(
        "cuda" if name == "cuda" or (name == "auto" and torch.cuda.is_available()) else "cpu"
    )


def sync(d):
    if d.type == "cuda":
        torch.cuda.synchronize(d)


class PeakRSS:
    def __enter__(self):
        self.peak = psutil.Process().memory_info().rss
        self.stop = threading.Event()

        def sample():
            proc = psutil.Process()
            while not self.stop.wait(0.02):
                self.peak = max(self.peak, proc.memory_info().rss)

        self.worker = threading.Thread(target=sample, daemon=True)
        self.worker.start()
        return self

    def __exit__(self, *args):
        self.peak = max(self.peak, psutil.Process().memory_info().rss)
        self.stop.set()
        self.worker.join()


def train(c: TrainConfig, root, job_id, emit=lambda _: None, cancel=lambda: False):
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    d = device_for(c.device)
    seed_all(c.seed)
    check(cancel)
    emit({"phase": "data", "message": "Loading dataset"})
    xtr, ytr, xte, yte, classes, split_info = load_data(
        c.dataset, root, c.limit, c.split_seed, c.validation_fraction, c.evaluation_split
    )
    # Fixed noise on the selected evaluation partition; identical for each architecture.
    rng = np.random.default_rng(c.split_seed + 2)
    if c.noise:
        xte = np.clip(xte + rng.normal(0, c.noise, xte.shape).astype(np.float32), 0, 1)
    xtr = torch.from_numpy(xtr)
    ytr = torch.from_numpy(ytr)
    xte = torch.from_numpy(xte)
    yte = torch.from_numpy(yte)
    result = {
        "config": c.model_dump(),
        "dataset": c.dataset,
        "train_samples": len(ytr),
        "evaluation_samples": len(yte),
        "test_samples": len(yte) if c.evaluation_split == "test" else None,
        "validation_samples": split_info["validation_samples"],
        "evaluation_split": c.evaluation_split,
        "split": split_info,
        "input_features": xtr.shape[1],
        "classes": classes,
        "device": str(d),
        "hardware": (
            torch.cuda.get_device_name(d)
            if d.type == "cuda"
            else platform.processor() or platform.machine()
        ),
        "torch": torch.__version__,
        "models": {},
        "energy_assumptions": {
            "mac_pj": 4.6,
            "synaptic_ac_pj": 0.9,
            "note": "Illustrative operation-cost sensitivity only; no measured energy. Arithmetic subtotal is not total energy: neuron state, memory traffic, encoding, routing and leakage may reverse the comparison.",
            "model": "v2_sensitivity",
        },
    }
    kinds = ["ANN", "SNN"] if c.model == "both" else [c.model]
    checkpoint_dir = Path(root) / "checkpoints" / job_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    for k, kind in enumerate(kinds):
        check(cancel)
        seed_all(c.seed)
        model = Network(xtr.shape[1], classes, c, kind).to(d)
        optim = torch.optim.Adam(model.parameters(), lr=c.lr)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(c.seed)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(xtr, ytr),
            batch_size=c.batch_size,
            shuffle=True,
            generator=gen,
            num_workers=0,
        )
        curve = []
        if d.type == "cuda":
            torch.cuda.reset_peak_memory_stats(d)
        sync(d)
        started = time.perf_counter()
        with PeakRSS() as rss:
            for epoch in range(c.epochs):
                model.train()
                losses = 0.0
                correct = 0
                seen = 0
                for n, (x, y) in enumerate(loader):
                    check(cancel)
                    x = x.to(d)
                    y = y.to(d)
                    optim.zero_grad(set_to_none=True)
                    out = model(x)
                    loss = loss_fn(out, y)
                    if not torch.isfinite(loss):
                        raise ValueError(
                            "Training diverged (non-finite loss). Try a smaller learning rate."
                        )
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optim.step()
                    losses += loss.item() * len(y)
                    correct += int((out.argmax(1) == y).sum())
                    seen += len(y)
                    if n % max(1, len(loader) // 10) == 0:
                        emit(
                            {
                                "phase": "training",
                                "model": kind,
                                "epoch": epoch + 1,
                                "epochs": c.epochs,
                                "loss": losses / seen,
                                "accuracy": correct / seen,
                                "progress": (k + (epoch + (n + 1) / len(loader)) / c.epochs)
                                / len(kinds),
                            }
                        )
                row = {"epoch": epoch + 1, "loss": losses / seen, "accuracy": correct / seen}
                curve.append(row)
                emit(
                    {
                        "phase": "epoch",
                        "model": kind,
                        **row,
                        "progress": (k + (epoch + 1) / c.epochs) / len(kinds),
                    }
                )
                # checkpoint after each full epoch, overwrite atomically.
                tmp = checkpoint_dir / f"{kind}.tmp"
                torch.save(
                    {
                        "epoch": epoch + 1,
                        "config": c.model_dump(),
                        "kind": kind,
                        "model": model.state_dict(),
                        "optimizer": optim.state_dict(),
                        "n_in": xtr.shape[1],
                        "n_out": classes,
                    },
                    tmp,
                )
                tmp.replace(checkpoint_dir / f"{kind}.pt")
            sync(d)
            duration = time.perf_counter() - started
            model.eval()
            preds = []
            event_total = 0.0
            spike_total = 0.0
            seed_all(c.seed + 2)
            with torch.inference_mode():
                for x in xte.split(c.batch_size):
                    check(cancel)
                    z = model(x.to(d), collect=True)
                    preds.extend(z.argmax(1).cpu().tolist())
                    if kind == "SNN":
                        event_total += model.last_events
                        spike_total += model.last_spikes
                # warm-up + repeated single-input forward, includes encoding but excludes device transfer
                one = xte[:1].to(d)
                for _ in range(5):
                    model(one)
                times = []
                for i in range(32):
                    check(cancel)
                    sample = xte[i % len(xte) : i % len(xte) + 1].to(d)
                    sync(d)
                    start = time.perf_counter()
                    model(sample)
                    sync(d)
                    times.append((time.perf_counter() - start) * 1e3)
            cuda_peak = torch.cuda.max_memory_allocated(d) if d.type == "cuda" else None
        p, r, f, _ = precision_recall_fscore_support(yte, preds, average="macro", zero_division=0)
        params = sum(p.numel() for p in model.parameters())
        dense = model.dense_macs() * (c.steps if kind == "SNN" else 1)
        event = event_total / len(yte) if kind == "SNN" else None
        metrics = {
            "accuracy": float(accuracy_score(yte, preds)),
            "precision": float(p),
            "recall": float(r),
            "f1": float(f),
            "latency_ms": float(np.median(times)),
            "latency_p95_ms": float(np.percentile(times, 95)),
            "train_seconds": duration,
            "memory_bytes": int(cuda_peak if cuda_peak is not None else rss.peak),
            "memory_kind": (
                "CUDA peak allocated"
                if cuda_peak is not None
                else "Sampled process RSS (includes runtime and other allocations)"
            ),
            "parameter_count": params,
            "parameter_bytes": sum(p.numel() * p.element_size() for p in model.parameters()),
            "dense_macs": dense,
            "logical_nonzero_weights": model.logical_macs(),
            "synaptic_events": event,
            "hidden_spike_rate": (
                spike_total / (len(yte) * c.steps * sum(c.hidden)) if kind == "SNN" else None
            ),
            "energy_estimate_pj": event * 0.9 if kind == "SNN" else model.logical_macs() * 4.6,
            "confusion_matrix": confusion_matrix(yte, preds, labels=list(range(classes))).tolist(),
            "curve": curve,
            "checkpoint": f"{kind}.pt",
        }
        # Account for neuron state and memory using declared scenarios, not claimed physical traffic.
        from energy import energy_sensitivity

        metrics.update(energy_sensitivity(model, c, kind, event))
        result["models"][kind] = metrics
        emit(
            {
                "phase": "evaluated",
                "model": kind,
                "metrics": {
                    a: b for a, b in metrics.items() if a not in ("confusion_matrix", "curve")
                },
            }
        )
    return result
