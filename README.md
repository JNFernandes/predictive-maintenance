<p align="center">
  <img src="docs/images/banner.svg" alt="Predictive maintenance: which machine fails in the next 24 hours?" width="100%">
</p>

<p align="center">
  <a href="https://github.com/JNFernandes/predictive-maintenance/actions/workflows/ci.yml"><img src="https://github.com/JNFernandes/predictive-maintenance/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?logo=pytorch&logoColor=white" alt="PyTorch CUDA">
  <img src="https://img.shields.io/badge/LightGBM-9ACD32" alt="LightGBM">
  <img src="https://img.shields.io/badge/MOMENT-foundation_model-7B61D9" alt="MOMENT">
  <img src="https://img.shields.io/badge/MLflow-3-0194E2?logo=mlflow&logoColor=white" alt="MLflow 3">
  <img src="https://img.shields.io/badge/Prefect-3-024DFD?logo=prefect&logoColor=white" alt="Prefect 3">
  <img src="https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/uv-managed-DE5FE9?logo=uv&logoColor=white" alt="uv">
</p>

<p align="center">
  <b>Failure prediction for a fleet of 100 machines, from raw logs to a live, monitored API.</b><br>
  Leakage-safe features, three model families including a pretrained time-series transformer,<br>
  gated promotion, a skew-free feature store, and drift checks that trigger retraining.
</p>

---

## Overview

Every 3 hours, for every machine, the system answers one question: **will this machine fail within the next 24 hours?** An alarm gives the maintenance team a day to act before the breakdown.

The project is **Phase 1** of an ML engineering series and is built on my [MLOps platform](https://github.com/JNFernandes/mlops-platform). It implements the platform's two contracts, `BaseDataset` and `ModelAdapter`. From the platform it gets experiment tracking, the model registry, the champion/challenger gate, the Prefect pipelines, the serving building blocks and drift detection.

<table>
<tr>
<td width="33%" valign="top">

**🎯 Accurate**<br>
The champion catches **97.9 %** of failures, and **96.4 %** of its alarms are right, on two months it never saw in training.

</td>
<td width="33%" valign="top">

**🔒 Leakage-safe**<br>
Every feature looks only backwards, the splits have 48 h gaps, and a test **fails if any feature can see the future**.

</td>
<td width="33%" valign="top">

**📡 Watched**<br>
Every answer is logged. A monthly check measures drift and the **real** recall once labels arrive, then retrains through the gate.

</td>
</tr>
</table>

---

## The data

**Microsoft Azure Predictive Maintenance:** 100 machines over one year (2015). It has hourly sensor telemetry, error logs, maintenance records, failures and machine metadata.

<p align="center">
  <img src="docs/images/data.svg" alt="From raw logs to prediction rows" width="100%">
</p>

What the exploration found (`notebooks/01_explore.ipynb`):

| Finding | Consequence |
|---|---|
| Each component has its own sensor signature: comp1 → voltage ↑, comp2 → rotation ↓, comp3 → pressure ↑, comp4 → vibration ↑ | 3 h and 24 h sensor means and std devs |
| The anomaly starts ~48 h before a failure | look-back of 48 h |
| Errors arrive 24–48 h before a failure (1.63 per 48 h window vs 0.21 at random) | error counts over 48 h, the strongest features |
| Failures are rare: 1.96 % of rows | PR-AUC as the gate metric, threshold chosen on validation by best F1 |
| A failure is followed by a replacement at the same moment | "days since replaced" uses replacements **strictly before** now |

---

## Models

<p align="center">
  <img src="docs/images/models.svg" alt="Five candidates, one gate" width="100%">
</p>

| Model | Input | PR-AUC | F1 | Precision | Recall |
|---|---|---|---|---|---|
| **MOMENT hybrid** (champion) | 30 features + MOMENT embeddings of 7 days × 4 sensors | **0.994** | **0.971** | **0.964** | **0.979** |
| LightGBM | 30 features | 0.989 | 0.933 | 0.919 | 0.947 |
| LightGBM balanced | 30 features, class weights | 0.989 | 0.933 | 0.901 | 0.968 |
| LSTM | raw last 48 h × 9 signals + static | 0.976 | 0.940 | 0.953 | 0.927 |
| MOMENT fine-tuned | 7 days × 4 sensors | 0.249 | 0.322 | 0.222 | 0.588 |
| MOMENT frozen | 7 days × 4 sensors | 0.220 | 0.284 | 0.197 | 0.503 |

*Test period Nov–Dec 2015 (48,300 rows). Every run is logged in MLflow with its data fingerprint and git commit.*

**What the comparison shows**

- **Engineered features are hard to beat.** LightGBM on 30 features reaches 0.989 and trains in seconds.
- **A foundation model alone is weak here.** [MOMENT](https://huggingface.co/AutonLab/MOMENT-1-small) only sees the sensors. It never sees the error logs, which carry the strongest signal. It also normalizes each window, so it can't see the absolute level.
- **As an extra feature source, it wins.** MOMENT describes how each sensor behaved over a whole week, and the features cover the last hours. Combined in LightGBM, they make 2.5× fewer misses and half the false alarms of the best single model.

<details>
<summary><b>MOMENT engineering notes</b></summary>

- `momentfm` pins 2023 versions of numpy and transformers. A uv `override-dependencies` lets it run on current versions.
- Feeding only the real 168 hours, instead of padding to 512, gives identical embeddings (max difference 1e-6) and runs **15× faster**.
- Seven days of context instead of 48 h: MOMENT rescales each window by its own mean, so a window that is entirely "running high" looks normal. In a test, a 3σ level shift was invisible with 48 h and clearly separated with 168 h.
- The frozen and hybrid candidates share one set of embeddings per split. Everything runs on CUDA when available, and models are saved on the CPU so they load anywhere.

</details>

---

## Serving and monitoring

<p align="center">
  <img src="docs/images/production.svg" alt="Serving and the retraining loop" width="100%">
</p>

### Serve

The client sends only a machine and an hour. The **feature store** builds every model's inputs with the **same functions as training**. A test checks that the served features equal the training data value for value, so there is no training/serving skew. The champion loads from the registry and is hot-swapped when a new one is promoted.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant A as FastAPI
    participant F as Feature store
    participant M as @champion

    C->>A: POST /predict {machineID: 1, datetime: 2015-12-16T00:00}
    A->>F: build inputs for (1, 2015-12-16 00:00)
    F-->>A: 30 features + 7 days of sensors + 48 h of signals
    A->>M: only the columns its signature declares
    M-->>A: probability 0.9998 → alarm
    A-->>C: alarm: true (6 h before the real failure)
    A-->>A: append to inference.csv · update /metrics
```

| Endpoint | Purpose |
|---|---|
| `POST /predict` | `{"requests": [{"machineID": 17, "datetime": "2015-11-05T06:00:00"}]}` → probability + alarm + model version |
| `GET /health` | liveness, feature store ready, model loaded |
| `GET /model` | which version is served, and since when |
| `POST /reload` | force a champion refresh |
| `GET /metrics` | Prometheus metrics |

Unknown machines, times off the hour, or times without 7 days of history return a clear `422`.

### Monitor

`pdm-monitoring` checks one month of production:

1. **Replay:** every machine every 3 h, through the feature store and the champion.
2. **Data drift:** Evidently compares the 21 sensor and error features with the champion's training period. Calendar features (`days_since_*`, age) are left out on purpose. They change every month without anything being wrong.
3. **Performance:** labels arrive 24 h late, so by the end of the month the real recall, precision and PR-AUC are known.
4. **Retrain** if more than 10 % of the features drifted or PR-AUC < 0.9. The sliding window is train ≤ M-2, validation M-1, test M. The gate re-scores the champion **on the same test month**, so the comparison is fair.

**A simulated incident.** Pressure sensors on half the machines read 15 % high from October:

| | Real December | December with the simulated recalibration |
|---|---|---|
| Drifted features | 0 % | **19 %**: exactly the 4 pressure features |
| Champion PR-AUC | 0.992 | 0.992 |
| Decision | no action | retrain → gate compares on the drifted month |

The lesson: **drift isn't the same as a worse model.** The champion relies mostly on error logs and weekly sensor shapes, so it was unaffected. Retraining is triggered, and the gate makes sure nothing worse replaces it. A rollback is one alias move in the registry.

---

## Getting started

### Prerequisites

- [uv](https://docs.astral.sh/uv/), Git, and the [MLOps platform](https://github.com/JNFernandes/mlops-platform) cloned next to this repo:

```
ml-engineering/
├── platform/mlops-platform/
└── projects/predictive-maintenance/   ← this repo
```

- Optional: an NVIDIA GPU (PyTorch with CUDA is installed on Windows; Linux and Docker use the CPU build).
- Optional: [Docker Desktop](https://www.docker.com/products/docker-desktop/).

### Train, serve, monitor

```powershell
uv sync
uv run dvc pull                                                      # raw data
uv run prefect server start                                          # second terminal
uv run python -m predictive_maintenance.pipeline                     # LightGBM + LSTM + gate
uv run python -m predictive_maintenance.pipeline --moment            # + 3 MOMENT candidates
uv run uvicorn predictive_maintenance.api:app --port 8000            # http://127.0.0.1:8000/docs
uv run python -m predictive_maintenance.monitoring --month 2015-12
uv run python -m predictive_maintenance.monitoring --month 2015-12 --simulate recalibration
```

| | URL |
|---|---|
| 🧪 MLflow (`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`) | http://127.0.0.1:5000 |
| 🔄 Prefect | http://127.0.0.1:4200 |
| ⚡ API docs | http://127.0.0.1:8000/docs |
| 📊 Drift reports | `data/monitoring/predictive_maintenance/drift_*.html` |

### Docker

The local registry stores Windows paths, so the champion is first exported to a plain folder:

```powershell
uv run python -m predictive_maintenance.export     # → models/champion
docker compose up --build                          # → http://127.0.0.1:8000/docs
```

---

## Tests & CI

```powershell
uv run pytest
```

| Suite | Covers |
|---|---|
| `test_dataset.py` | validation fails fast, labels, time split with gaps |
| `test_features.py` | every feature group, and **no feature sees the future** |
| `test_models.py` · `test_lstm.py` · `test_moment.py` | thresholds, metrics, every model trains and its saved version predicts |
| `test_feature_store.py` | **served inputs equal training inputs**, bad requests refused |
| `test_api.py` | predictions, `422`s, inference log, `/metrics` |
| `test_monitoring.py` | no false drift alarm, the recalibration is detected, delayed-label performance |

MOMENT tests use a tiny stand-in model, so the suite needs no download and runs on a CPU.

```mermaid
flowchart LR
    A([git push]) --> B[clone platform]
    B --> C[uv sync --frozen]
    C --> D[ruff check]
    D --> E[ruff format --check]
    E --> F[pytest]
    F --> G[docker build]
    G --> H([✅ green commit])

    style A fill:#534AB7,color:#fff,stroke:none
    style H fill:#1D9E75,color:#fff,stroke:none
    style F fill:#D85A30,color:#fff,stroke:none
    style G fill:#2F6FD6,color:#fff,stroke:none
```

---

## Project structure

```
predictive-maintenance/
├── src/predictive_maintenance/
│   ├── config.py              windows, time split, sliding retraining window
│   ├── dataset.py             AzurePdMDataset: ingest · validate · grid · labels · split
│   ├── features.py            the 30 features + raw hourly signals
│   ├── models/
│   │   ├── common.py          threshold on validation · metrics
│   │   ├── lightgbm_model.py  LightGBM adapter + saved model
│   │   ├── lstm_model.py      LSTM on the last 48 h (PyTorch)
│   │   └── moment_model.py    MOMENT: frozen · fine-tuned · hybrid (CUDA)
│   ├── pipeline.py            training flow: candidates → gate
│   ├── feature_store.py       (machineID, datetime) → every model's inputs
│   ├── api.py                 prediction API · metrics · inference log
│   ├── monitoring.py          drift + performance check, retraining, simulation
│   └── export.py              champion → folder, for Docker
├── tests/                     pytest suite, synthetic data with known answers
├── notebooks/01_explore.ipynb exploration and findings
├── docs/images/               diagrams used in this README
├── Dockerfile · docker-compose.yml
├── .github/workflows/ci.yml   lint · format · tests · image build
├── pyproject.toml / uv.lock   dependencies, locked (CUDA on Windows, CPU on Linux)
└── data/                      DVC-tracked raw data (+ local outputs)
```

---

## Design decisions

| Decision | Why |
|---|---|
| **One row every 3 h, 24 h horizon** | Enough notice to act, and an honest question with a label known 24 h later. |
| **Time split with 48 h gaps** | No look-back window or label crosses from one period into the next. |
| **PR-AUC as the gate metric** | With 2 % positives, accuracy and ROC-AUC look great for useless models. |
| **Threshold chosen on validation** | The test set is only for the final number, never for tuning. |
| **Feature store reuses training code** | The most common silent production bug is features computed differently at serving time. |
| **Each model declares its inputs** | The store builds every model's columns, and the champion's MLflow signature picks its own, so any champion can be swapped in. |
| **Drift on sensors and errors only** | Calendar features drift every month by design and would hide the real signal. |
| **Gate re-scores the champion** | After new data arrives, old and new models must be compared on the same test month. |
| **MOMENT as a feature source** | The foundation model adds the long view; the engineered features keep the strongest signals. |

---

## Roadmap

| Phase | Project | Status |
|---|---|---|
| 0 | [MLOps platform](https://github.com/JNFernandes/mlops-platform) | ✅ |
| **1** | **Predictive maintenance** *(this repo)* | ✅ |
| 2 | Fraud detection: heavy imbalance, cost-based thresholds, SHAP | next |
| 3 | Multimodal visual search: CLIP, vector DB, ONNX/TensorRT + Triton | |
| 4 | Synthetic data factory: diffusion LoRA, MVTec AD | |
| 5 | 3D generative *(optional)*: Gaussian splatting | |

---

## License

MIT
