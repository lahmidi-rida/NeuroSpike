# NeuroSpike

Explore how spiking neural networks process handwritten digits. Inspect individual neurons during a recorded simulation, compare paired ANN and SNN runs, and test how early decisions change under noisy input.

**Open the web app** by cloning or extracting the repository and opening [index.html](index.html) in a browser. The preview reads 11 saved experiments locally. No Python or Node installation is needed for replay.

- **Overview** — play the 100-step recording, drag the timeline and select a neuron to inspect its membrane potential.
- **Early exit study** — open the study next to Recent experiments. Switch cell type, noise level and inference policy to inspect the confusion matrix.
- **Experiment history** — inspect run settings and export the saved measurements. Training, uploads and checkpoint downloads require the local engine.

## Results

| MNIST model | Mean accuracy | Mean training time |
| --- | ---: | ---: |
| ANN | 97.632% | 9.98 s |
| SNN | 97.582% | 101.22 s |

Each model used seeds 42–46 with the same split and 10,000 test images. The paired SNN minus ANN accuracy difference was −0.050 percentage points (95% CI −0.304 to +0.204). These CPU runs show similar accuracy with higher computational cost for the SNN.

### Can a spiking classifier decide earlier?

A separate experiment on scikit-learn Digits uses a 192-neuron random projection and a fitted ridge readout. From step four the classifier can exit after two confident, matching decisions. The confidence threshold is selected on clean validation data for each seed, then held fixed.

| LIF input | Full accuracy | Early accuracy | Simulated steps saved |
| --- | ---: | ---: | ---: |
| Clean | 95.83% | 95.61% | 73.10% |
| 10% noise | 95.33% | 94.06% | 67.48% |
| 25% noise | 90.67% | 87.72% | 54.17% |

The replay computes all 24 steps. Step counts estimate how much activity a stopping policy could avoid. Hardware power and latency savings remain unmeasured. Intervals reflect variation over five seeds on one split.

[Seed results](results.csv) · [21,600 individual predictions](predictions.csv) · [Experiment code](benchmark.py)

## Local training

Use Python 3.10 in a clean virtual environment. On Windows run the following from the repository root.

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements-engine.txt
.venv\Scripts\python serve.py
```

Open http://127.0.0.1:8000. Choose Digits for a first offline run. The engine stores new jobs in data/ separately from the preview. The web client and engine derive from NeuroSpike 2.2. The bundled measurements come from the 2.3 runs archive. Model weights and the original SQLite file are excluded.

## Reproduction and development

Run the Digits study in a separate Python 3.13 environment. The benchmark regenerates the CSV files, split indices and Report.html. The embedded study view is a fixed snapshot.

```sh
python -m pip install -r requirements.txt
python benchmark.py
python test_lab.py
```

Use Node 22 or later for frontend development. Run npm test for archive integrity checks. Run npm ci followed by npm run build to compile the React and TypeScript sources and replace the bundled JS and CSS. Run python -m unittest test_api test_datasets test_simulation test_training in the engine environment to test the backend.

MIT licensed. See [LICENSE](LICENSE).
