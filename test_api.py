import os, tempfile, time, unittest
from fastapi.testclient import TestClient

# Isolate from user research history.
_tmp = tempfile.TemporaryDirectory()
os.environ["NEUROSPIKE_DATA"] = _tmp.name
from api import app


class API(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_simulation_stream_and_export(self):
        r = self.client.post("/api/simulations", json={"steps": 10})
        self.assertEqual(r.status_code, 200)
        id = r.json()["id"]
        with self.client.websocket_connect("/ws/jobs/" + id) as ws:
            while True:
                data = ws.receive_json()
                if data["status"] == "completed":
                    break
                self.assertNotEqual(data["status"], "failed")
        self.assertEqual(len(data["result"]["frames"]), 10)
        for fmt in ["csv", "json", "report"]:
            self.assertEqual(self.client.get(f"/api/jobs/{id}/export/{fmt}").status_code, 200)

    def test_validation(self):
        self.assertEqual(self.client.post("/api/training", json={"steps": 0}).status_code, 422)
        self.assertEqual(self.client.get("/api/jobs/not-found").status_code, 404)
        self.assertEqual(
            self.client.post(
                "/api/experiments", json={"base": {}, "parameter": "steps", "values": [0, 5]}
            ).status_code,
            422,
        )

    def test_train_and_cancel(self):
        r = self.client.post(
            "/api/training", json={"epochs": 1, "limit": 100, "steps": 3, "hidden": [8]}
        )
        id = r.json()["id"]
        for _ in range(120):
            j = self.client.get("/api/jobs/" + id).json()
            if j["status"] in ["completed", "failed"]:
                break
            time.sleep(0.1)
        self.assertEqual(j["status"], "completed", j.get("error"))
        self.assertEqual(self.client.get(f"/api/jobs/{id}/checkpoint/SNN").status_code, 200)

    def test_dataset_upload(self):
        import numpy as np, io

        f = io.BytesIO()
        np.savez(f, X=np.random.default_rng(1).random((100, 4)), y=np.arange(100) % 2)
        r = self.client.post(
            "/api/datasets/custom",
            files={"file": ("custom.npz", f.getvalue(), "application/octet-stream")},
        )
        self.assertEqual(r.status_code, 200, r.text)
        self.assertIn("custom", [d["id"] for d in self.client.get("/api/datasets").json()])
        self.assertEqual(
            self.client.post(
                "/api/datasets/custom", files={"file": ("custom.npz", f.getvalue())}
            ).status_code,
            409,
        )

    def test_plasticity(self):
        r = self.client.post(
            "/api/plasticity", json={"base": {"steps": 20}, "rates": [0, 0.02], "repeats": 2}
        )
        self.assertEqual(r.status_code, 200)
        with self.client.websocket_connect("/ws/jobs/" + r.json()["id"]) as ws:
            while True:
                j = ws.receive_json()
                if j["status"] == "completed":
                    break
                self.assertNotEqual(j["status"], "failed")
        self.assertEqual(
            j["result"]["plasticity_rows"][0]["summary"]["mean_absolute_weight_change"]["mean"], 0
        )
        for fmt in ["csv", "json", "report"]:
            self.assertEqual(self.client.get(f"/api/jobs/{j['id']}/export/{fmt}").status_code, 200)

    def test_cancel_job(self):
        r = self.client.post(
            "/api/training", json={"epochs": 50, "limit": 500, "steps": 30, "hidden": [32]}
        )
        id = r.json()["id"]
        self.assertEqual(self.client.post(f"/api/jobs/{id}/cancel").status_code, 200)
        for _ in range(100):
            j = self.client.get("/api/jobs/" + id).json()
            if j["status"] == "cancelled":
                break
            time.sleep(0.05)
        self.assertEqual(j["status"], "cancelled")

    def test_sweep_forces_validation(self):
        r = self.client.post(
            "/api/experiments",
            json={
                "base": {
                    "steps": 3,
                    "hidden": [8],
                    "epochs": 1,
                    "limit": 100,
                    "model": "SNN",
                    "evaluation_split": "test",
                },
                "parameter": "threshold",
                "values": [0.7, 1.0],
                "repeats": 1,
            },
        )
        self.assertEqual(r.status_code, 200)
        with self.client.websocket_connect("/ws/jobs/" + r.json()["id"]) as ws:
            while True:
                j = ws.receive_json()
                if j["status"] == "completed":
                    break
                self.assertNotEqual(j["status"], "failed", j.get("error"))
        self.assertEqual(j["result"]["evaluation_split"], "validation")
        self.assertTrue(
            all(run["test_samples"] is None for row in j["result"]["rows"] for run in row["runs"])
        )

    def test_replication_seed_validation(self):
        r = self.client.post("/api/replications", json={"base": {}, "seeds": [42, 42, 42, 42, 42]})
        self.assertEqual(r.status_code, 422)
