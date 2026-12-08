# DepthForge

![FastAPI](https://img.shields.io/badge/FastAPI-176B6D?style=flat-square) ![3D reconstruction](https://img.shields.io/badge/3D%20reconstruction-67518A?style=flat-square)

A reconstruction API that accepts drone video and produces a downloadable model, a processing report, and frame-level artifacts.

```mermaid
flowchart LR
    A[Video] --> B[Preflight]
    B --> C[Reconstruction job]
    C --> D[3D model]
    C --> E[Report and frames]
```

## Start the server

From the repository root with Python and Bash:

```sh
cd server
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh
```

Open `http://localhost:8000/docs` for the interactive API. Check readiness with `GET /api/health`.

| Step | Endpoint |
| --- | --- |
| Check an input video | `POST /api/preflight` |
| Create a job | `POST /api/jobs` |
| Follow its progress | `GET /api/jobs/{id}` |
| Retrieve outputs | `GET /api/jobs/{id}/model` or `GET /api/jobs/{id}/report` |

DA3 and ABot-Recon require separate installation and model setup. [Engine and storage options](server/README.md) · [API contract](docs/CONTRACT.md)
