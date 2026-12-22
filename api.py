import asyncio, os, re, platform
from pathlib import Path
import torch
from fastapi import FastAPI, HTTPException, UploadFile, WebSocket, WebSocketDisconnect, File
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from config import SimulationConfig, TrainConfig, SweepConfig, PlasticityConfig, ReplicationConfig
from simulation import simulate, stdp_pair
from store import Store
from datasets import list_datasets, upload_npz
from reports import report, csv_export

ROOT = Path(os.environ.get("NEUROSPIKE_DATA", Path(__file__).resolve().parent / "data"))
store = Store(ROOT)
app = FastAPI(
    title="NeuroSpike",
    version="2.0.0",
    description="Local neuromorphic research service. OpenAPI documentation at /docs.",
)


@app.get("/api/system")
def system():
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "storage": str(ROOT),
        "workers": 1,
    }


@app.get("/api/datasets")
def datasets():
    return list_datasets(ROOT)


@app.post("/api/datasets/{name}")
async def upload(name: str, file: UploadFile = File(...)):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,60}", name) or name in [
        "digits",
        "mnist",
        "fashion",
        "nmnist",
    ]:
        raise HTTPException(400, "Invalid or reserved dataset name")
    path = ROOT / "datasets" / f"{name}.npz"
    if path.exists():
        raise HTTPException(409, "Dataset already exists. Choose another name.")
    payload = await file.read(30 * 1024**2 + 1)
    if len(payload) > 30 * 1024**2:
        raise HTTPException(413, "Maximum upload is 30 MB.")
    try:
        upload_npz(path, payload)
    except Exception as e:
        raise HTTPException(422, str(e))
    return {"id": name, "status": "uploaded"}


@app.post("/api/simulations")
def simulations(c: SimulationConfig):
    return store.submit("simulation", c)


@app.post("/api/training")
def training(c: TrainConfig):
    if c.dataset not in [d["id"] for d in list_datasets(ROOT)]:
        raise HTTPException(422, "Dataset not found")
    return store.submit("training", c)


@app.post("/api/experiments")
def experiments(c: SweepConfig):
    try:
        for v in c.values:
            TrainConfig.model_validate({**c.base.model_dump(), c.parameter: v})
    except Exception as e:
        raise HTTPException(422, str(e))
    return store.submit("sweep", c)


@app.post("/api/replications")
def replications(c: ReplicationConfig):
    return store.submit("replication", c)


@app.post("/api/plasticity")
def plasticity(c: PlasticityConfig):
    return store.submit("plasticity", c)


@app.get("/api/stdp")
def stdp():
    delta = list(range(-60, 61))
    return {
        "delta_ms": delta,
        "weight_update": stdp_pair(delta).tolist(),
        "tau_ms": 20,
        "learning_rate": 0.015,
    }


@app.get("/api/jobs")
def jobs():
    return store.list()


def get_job(id):
    job = store.get(id)
    if not job:
        raise HTTPException(404, "Experiment not found")
    return job


@app.get("/api/jobs/{id}")
def job(id: str):
    return get_job(id)


@app.post("/api/jobs/{id}/cancel")
def cancel(id: str):
    get_job(id)
    if not store.cancel(id):
        raise HTTPException(409, "Experiment is no longer active")
    return {"status": "cancelling"}


@app.websocket("/ws/jobs/{id}")
async def stream(ws: WebSocket, id: str):
    await ws.accept()
    try:
        last = None
        while True:
            j = store.get(id)
            if not j:
                await ws.send_json({"error": "Unknown experiment"})
                break
            if j["updated"] != last:
                await ws.send_json(j)
                last = j["updated"]
            if j["status"] in ["completed", "failed", "cancelled"]:
                break
            await asyncio.sleep(0.25)
        await ws.close()
    except WebSocketDisconnect:
        pass


@app.get("/api/jobs/{id}/export/{format}")
def export(id: str, format: str):
    import json

    j = get_job(id)
    if j["status"] != "completed":
        raise HTTPException(409, "Only completed experiments can be exported")
    if format == "json":
        body = json.dumps(j, indent=2)
        media = "application/json"
        ext = "json"
    elif format == "csv":
        body = csv_export(j)
        media = "text/csv"
        ext = "csv"
    elif format == "report":
        body = report(j)
        media = "text/html"
        ext = "html"
    else:
        raise HTTPException(404, "Unsupported export")
    return Response(
        body,
        media_type=media,
        headers={"Content-Disposition": f'attachment; filename="neurospike-{id}.{ext}"'},
    )


@app.get("/api/jobs/{id}/checkpoint/{model}")
def checkpoint(id: str, model: str):
    j = get_job(id)
    if j["kind"] != "training" or model not in ("ANN", "SNN"):
        raise HTTPException(404, "Checkpoint not found")
    path = ROOT / "checkpoints" / id / f"{model}.pt"
    if not path.exists():
        raise HTTPException(404, "Checkpoint not found")
    return FileResponse(path, filename=f"{id}-{model}.pt")


@app.get("/api/jobs/{id}/replication-checkpoint/{seed}/{model}")
def replication_checkpoint(id: str, seed: int, model: str):
    j = get_job(id)
    if (
        j["kind"] != "replication"
        or model not in ("ANN", "SNN")
        or seed not in j["config"]["seeds"]
    ):
        raise HTTPException(404, "Replication checkpoint not found")
    index = j["config"]["seeds"].index(seed)
    path = ROOT / "checkpoints" / id / str(index) / f"{model}.pt"
    if not path.is_file():
        raise HTTPException(404, "Replication checkpoint not found")
    return FileResponse(path, filename=f"{id}-seed{seed}-{model}.pt")


