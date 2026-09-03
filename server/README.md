# DepthForge Server

FastAPI backend for the DepthForge drone-video reconstruction prototype.

## Run

```bash
cd server
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
./run.sh
```

For DA3, install the official Depth Anything 3 package separately and set `DF_DA3_MODEL` if desired. The server automatically falls back to the existing ONNX depth chain when DA3 is unavailable unless `engine=da3` is explicitly selected.

For long videos, install ABot-Recon separately and use `engine=abot-recon` or `auto`.

## API

- `GET /api/health`
- `POST /api/preflight`
- `POST /api/jobs`
- `GET /api/jobs/{id}`
- `GET /api/jobs/{id}/model`
- `GET /api/jobs/{id}/report`
- `GET /api/jobs/{id}/frames/{frame_id}?kind=jpg|depth|mask|json`
- `GET /api/jobs/{id}/artifact/{path}`

## Environment

- `DF_DATA_DIR` - persistent data directory
- `DF_DEPTH_ENGINE` - `auto`, `da3`, or `onnx`
- `DF_DA3_MODEL` - default `depth-anything/DA3-LARGE-1.1`
- `DF_DA3_DEVICE` - `cuda` or `cpu`
- `DF_ABOT_CHECKPOINT` - default `acvlab/ABot-Recon`
- `DF_ABOT_DEVICE` - `cuda` or `cpu`
