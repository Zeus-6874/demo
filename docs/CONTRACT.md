# DepthForge Build Contract (backend <-> frontend)

Authoritative for both `server/` and `web/` agents. Design spec:
`docs/superpowers/specs/2026-09-03-depthforge-sih-design.md`.

## 1. Repo layout (do not cross boundaries)

- `server/`  - Python FastAPI backend (owned by Agent A). MUST NOT create files under `web/`.
- `web/`     - Vite + React + TypeScript SPA (owned by Agent B). MUST NOT create files under `server/`.
- `data/`    - runtime storage, gitignored, created by the server at startup.
- Ports: backend `http://127.0.0.1:8001`, frontend dev `5173`.
- Frontend Vite dev server MUST proxy `/api` -> `http://127.0.0.1:8001` (see vite config) and include `*.monkeycode-ai.live` in `server.allowedHosts`.

## 2. Backend API (v1)

All JSON. Errors: `{"detail": "..."}` with proper HTTP codes.

### GET /api/health
```json
{ "ffmpeg": true, "depth_model": true, "yolo_model": true, "seg_model": true,
  "gps_parser": true, "status": "ready" }
```
`*_model` = false until that model is downloaded/loaded successfully (models lazy-load on first job; health may report them false but job still triggers load+fallback).

### POST /api/jobs
Multipart form. Fields:
- `video` (file, required) - MP4/MOV/WebM. Cap 300MB.
- `gps` (file, optional) - CSV (`.csv`) or SRT (`.srt`).
- `mode` = `scan` | `volume` | `hero` (required; default `volume` if omitted)
- `frames` (int, 4..120, default 24) - requested selected frames.
- `quality` (str, default `balanced`)
- `enable_gps`, `enable_ai`, `enable_mask`, `enable_confidence` ("true"/"false", default "true")

Response `200`:
```json
{ "job_id": "a1b2..." }
```

### GET /api/jobs/{job_id}
```json
{
  "id": "a1b2...",
  "status": "queued | running | done | error",
  "progress": 0,
  "stage": "decode | preflight | quality | select | depth | ai | mask | reconstruct | align | confidence | done",
  "error": null,
  "result": null
}
```
`result` is set when status == `done` and is the full manifest (shape below).

### Manifest (GET /api/jobs/{id}/manifest when done, or embedded as `result`)
```json
{
  "job_id": "...", "mode": "volume",
  "video": { "file": "uploads/source.mp4", "duration_s": 12.4, "width": 1920, "height": 1080,
             "fps": 30.0, "codec": "h264" },
  "preflight": {
    "mission_quality": 82.4,
    "recommendation": "scan",          // "scan" | "volume" | "hero"
    "warnings": ["gps missing"],
    "checks": { "video_ok": true, "duration_s": 12.4, "resolution": "1920x1080", "fps": 30.0,
                "gps_available": false, "gps_continuity": 0, "motion_blur_ratio": 0.08,
                "viewpoint_variation": 0.62, "frame_coverage": 0.9 }
  },
  "frames": [
    {
      "id": 0, "t": 0.4, "src": "frames/frame_000.jpg",
      "width": 768, "height": 432,
      "quality": 92.3, "keep": true,
      "depth": "depth/frame_000.bin", "depth_w": 768, "depth_h": 432,
      "mask": "masks/frame_000.png",            // null when no masks computed
      "ai": "ai/frame_000.json",                // null when no AI run
      "gps": { "lat": 19.0760, "lon": 72.8777, "alt": 84.2 }
    }
  ],
  "gps": null | {
    "available": true, "source": "exif|csv|srt",
    "anchor": { "lat": ..., "lon": ..., "alt": ... },
    "enu_scale_m": 1.0,               // meters per ENU unit == 1.0 (ENU is metric)
    "points": [ { "t": 0.0, "lat": ..., "lon": ..., "alt": ..., "e": 0.0, "n": 0.0, "u": 0.0 } ],
    "per_frame": true                  // true when frames got per-frame gps above
  },
  "scene": null | { "counts": { "buildings": 14, "vehicles": 17, "people": 6,
                                "vegetation": 43, "roads": 4 },
                    "per_frame": [ { "id":0, "counts": {...} } ] },
  "confidence": { "mission": 87.4, "coverage": 87.4, "frames_captured": 248,
                  "frames_selected": 173, "frames_registered": 161,
                  "gps_consistency": 94.7, "model": 91.2,
                  "spatial": null },
  "exports": { "scan_points_ply": null }
}
```

### Artifact access
`GET /api/jobs/{job_id}/artifact?path=frames/frame_000.jpg`
Resolves `data/jobs/{job_id}/{path}`. Restrict to the job dir and allowlisted subfolders
(`frames`, `depth`, `masks`, `ai`, `gps`, `uploads`, `exports`). Return file bytes with
content-type by extension (jpg/png/bin/json/ply/csv/obj/mtl).

### GET /api/jobs/{job_id}/report
JSON mission summary + a small textual "markdown" version:
```json
{ "job_id": "...", "mode": "...", "summary_md": "# Mission AERO-...\n...", "data": { ...manifest } }
```

## 3. Backend behavior notes (Agent A)

### Frame extraction & depth artifacts
- ffmpeg probe (`ffprobe -print_format json`) for duration/resolution/fps/codec.
- Sample timestamps evenly across the clip: start ~1% in, end ~99% of duration, count = 4x
  the requested `frames` (cap 240). Extract at max width 768 preserving aspect (`scale=768:-2`),
  JPEG quality 90. Also keep the full-resolution probe info in video metadata.
- `frames` list after quality filtering = the requested count (keep best-scoring, temporal spread).
- Per-frame **depth**: Depth Anything V2 Small. Run model on RGB at model input size; then
  `cv2.resize` predicted map to the frame size (768x432 etc). Save as raw float32 binary
  `.bin`, row-major, shape `depth_h x depth_w`, bytes in native little-endian float32.
  Values = raw model output (do NOT normalize server-side; clients normalize).
  Give every kept frame a `.bin`. Frames dropped by quality still may keep a jpg in `frames/`
  but are flagged `keep:false` (no depth needed) so the client can show thumbnails/contact sheet.
- frame `id` is the index into the `frames` manifest array (0-based). `src/depth/mask/ai`
  filenames are zero-padded from the ORIGINAL sampling index to keep it simple; always use
  the manifest-provided relative paths.

### Model manager (`server/` internal)
Auto-download + cache under `data/models/`:
- Depth Anything V2 Small int8: https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_int8.onnx
  Fallback chain: fp32 https://huggingface.co/SamrawitD/depth_anything_v2_vits.onnx then error.
  DAv2 preprocessing: RGB, uint8 -> float32 /255, mean [0.485,0.456,0.406], std [0.229,0.224,0.225],
  NCHW. Resize to model input (inspect ONNX metadata at load for exact HxW; typical 518x518).
  Output: 1x1xHxW float32.
- YOLOv8n-seg (dynamic objects): https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-seg.onnx
  Input 1x3x640x640; output tensor [1,116,8400]: 4 box + 1 class-conf + 80 class scores + 31 mask
  coeffs. COCO classes (80). Decode with 0.25 conf / 0.45 NMS. Instances of dynamic classes
  (person, bicycle, car, motorcycle, bus, truck) produce a per-frame mask PNG (uint8, 0 or 255)
  by projecting the 32x32 proto masks with coefficients to image space and thresholding 0.5.
  Detection JSON per frame: `{ "objects": [ { "label": "car", "conf": 0.82,
  "bbox": [x1,y1,x2,y2] } ] }` in frame pixel coords. Run at most every kept frame but at a
  throttled rate if too slow (e.g., cap 24 frames for AI work: AI runs on selected/kept frames).
  Only compute AI on the frames that will be kept (keep:true).
- SegFormer-b0 ADE20K (scene understanding): https://huggingface.co/lquint/segformer-b0-finetuned-ade-512-512-onnx/resolve/main/onnx/model.onnx
  Input 1x3x512x512, output logits 1xCx512x512 (C=150). Fetch id2label config from
  https://huggingface.co/lquint/segformer-b0-finetuned-ade-512-512-onnx/resolve/main/config.json
  and cache it (do not hardcode label lists). Argmax over C. Map to groups:
  building = labels containing "building"; road = "road"; tree/veg = "tree","grass","plant",
  "field","forest"; person = "person"; vehicle = "car","truck","bus"; etc. Count components per
  group (8-connectivity, min area ~1/4000 of frame) per frame; aggregate: buildings/veg/roads =
  max across frames; people/vehicles = sum over YOLO instances (label "people"/"vehicles" counts
  per class from detection JSON, dedupe adjacent by IoU>0.5 drop duplicates).
  Per-frame seg counts stored in the ai JSON too as `seg_counts`.

### Frame quality + preflight (server-side, CPU cheap)
- Per sampled frame: score 0-100 = weighted: sharpness (Laplacian variance on grayscale, normalized),
  blur (variance of Laplacian < threshold), brightness/exposure (mean within [40,215]),
  contrast (std of luminance), redundancy (vs previous kept frame histogram correlation +
  perceptual hash hamming).
- Preflight `mission_quality`: blend of video_ok, duration>=2s, gps_continuity, motion_blur_ratio,
  viewpoint_variation (mean optical-flow magnitude across sampled frames, normalized; use
  cv2.calcOpticalFlowFarneback between consecutive sampled frames downsized to 160px),
  frame_coverage. Compute `recommendation`: >=65 -> "scan", else "volume". If mode==hero keep hero.
  Thresholds tuned so a slow orbiting/panning clip scores high and a static scene scores low.

### GPS parsing (server-side)
Priority: metadata EXIF probe (`ffmpeg` metadata for location or EXIF via ffprobe side data) ->
supplied GPS file (CSV with header containing lat/lon/lat/lon + optional alt, time; or DJI SRT lines
like `[timestamp]` blocks with `GPS (lat,lon,alt)` or `(ISO6709)` forms -> best effort) -> none.
Interpolate GPS to sampled frame timestamps (linear on t). Build ENU anchor at first point,
project lat/lon/alt -> e,n,u (meters) using equirectangular approximation at anchor lat:
e = (lon-anchor_lon)*111320*cos(anchor_lat_rad); n=(lat-anchor_lat)*110540; u=alt-anchor_alt.
gps_continuity = fraction of sampled frames within 2s of a valid fix.
`enu_scale_m` = 1.0. If no usable GPS: `gps` = null, per-frame `gps` = null, warning added.

### Job manager
- `POST /api/jobs`: copy upload(s) to `data/jobs/{id}/uploads/`, create manifest, run worker in a
  daemon thread; return id immediately. Job state kept in memory dict {id: JobState}. Progress and
  stage updated by worker. Sequential queue is fine (one worker thread at a time; use a lock).
- Stages order: decode(5) -> preflight(10) -> quality(20) -> select(25) -> depth(10-70 inc)
  -> ai(75) -> mask(80) -> reconstruct(85) -> align(90) -> confidence(95) -> done(100).
  AI/mask stages report ~1% each; depth loop reports per-frame.
- On failure: status error, error {"message","stage"}, keep partial artifacts.

### Confidence metrics
- mission = preflight mission_quality blended with avg frame quality.
- frames_captured = sampled count; frames_selected = kept count; frames_registered = kept frames
  that produced depth and passed gps continuity OR pose assumption; coverage = registered/captured*100
  blended; gps_consistency = preflight gps_continuity*100; model = mean of mission & coverage adjusted
  by per-frame quality; spatial = null.

### Exports (server) 
- If mode == scan: write `exports/scan_points.ply` = naive colored point cloud (X=enu_e scaled,
  Z=enu_n scaled, Y = alt-derived height) OR if no gps, straight-line corridor along X at frame
  spacing = duration/kept. Points = kept frames sampled every 2nd pixel using nearness for height
  with assumed nadir look; vertex colors from RGB jpg. Implementation detail up to Agent A but keep
  deterministic and honest (naive fusion). Also always export nothing else server-side; other export
  formats (GLB/OBJ) are generated client-side in the browser.

## 4. Frontend behavior notes (Agent B)

### Stack
Vite + React + TypeScript. three (npm `three`, plus types) with vanilla threejs scene graph
(no react-three-fiber needed - fewer deps/risk; plain three in a useEffect is fine).
MapLibre GL (`maplibre-gl`) for the map. No heavy state lib - React context/useReducer suffices.

### Screens / flow
1. **Upload/landing**: dark professional hero "DEPTHFORGE", mission code shown after run.
   Dropzone (drag & drop + browse) for the MP4; secondary file input for optional GPS/CSV/SRT.
   Video preview thumbnail once selected. Continue button.
2. **Preflight card** (auto after upload completes, before processing): shows checks list
   (duration, resolution/fps, gps availability, motion/blur, viewpoint, coverage), big
   `Mission Quality: NN/100` with recommendation pill: "Suitable for Scan Mode" or
   "Volume Mode recommended". Mode is still user-selectable.
3. **Configure**: mode segmented control Scan | Volume | Hero; Frames slider 4..120 (default 24);
   toggles: GPS alignment, AI detection, Dynamic-object masking, Confidence analysis (default on);
   Process button (POST /api/jobs then poll GET /api/jobs/{id} every 1s).
4. **Processing console**: stage checklist with spinner/check as stages pass; progress bar; live
   thumbnails of frames as they complete (poll artifacts). Cancel button (client-side abort poll;
   server has no cancel - fine, mark "cancel" locally optional; prefer keep).
5. **Mission dashboard**: header (DEPTHFORGE | MISSION #AERO-XXX). Left column mission stats &
   coverage; center 3D viewport; right AI analysis card. Bottom measurement bar. Drawer for map.
   Top-right export menu + "New mission".

### 3D viewport (center)
- three.js WebGLRenderer, PerspectiveCamera + OrbitControls, HemisphereLight + DirectionalLight,
  ground grid helper, auto-fit bounding box.
- Load manifest; for each kept frame fetch jpg (to canvas/ImageBitmap) + depth .bin (Float32Array).
- Build **relief slab** per frame: plane subdivided by a grid `res` (default 128x72 max, adaptive to
  memory: rows*cols <= ~64k for slabs, <= ~8k per slab when many frames). Vertex for pixel (u,v):
  x = (u/cols - 0.5) * widthWorld, y = -(v/rows - 0.5) * heightWorld, z = nearness * popScale;
  widthWorld/heightWorld from aspect so slabs share units; nearness = normalized depth
  (invert toggle supported); popScale slider (0..1). Colors from jpg at that pixel (nearest).
  Triangles skip edges where depth discontinuity (neighbor nearness diff > 0.35) to avoid sky
  bridges. Set material to use vertex colors (MeshStandardMaterial vertexColors). Backside render off.
- **Volume mode layout**: slabs laid along the +X "time" axis: baseX = i * gap (gap slider 0.1..3,
  default 0.9 * widthWorld), camera looks at the middle. Text labels optional under each slab.
- **Hero mode**: single slab of selected frame (click a frame thumbnail or picker) larger popScale.
- **Scan mode layout**: if per-frame enu data available, place slabs at their ENU positions (X=e,
  Z=n) rotated to face upward-free (top-down corridor) with nearness lifting geometry toward -Y up;
  else equal spacing straight corridor. Show a fly-path line. Keep same slab renderer but with
  per-slab world transform from enu (scale all enu by 1m, so model in meters).
- View modes: Solid / Wireframe / Points (switch material or draw mode), + optional Confidence
  overlay (map per-slab average quality -> vertex tint red..green) and AI overlay (draw detection
  boxes as 3D LineSegments at the slab plane). Depth-invert + toggles in a controls panel.
- Clicking a detection row or map marker focuses camera on the region.

### Measurement bar (bottom)
- Raycaster pick on the current geometry; modes: none/distance/area/height. Click adds markers.
  Distance = straight-line between last two picks. Area = polygon (>=3 points) via Newell or
  earclip sum projected on plane of normal. Height = needs a "ground" point then a "top" point
  (difference of Y). All in model units; scale factor from gps `enu_scale_m` when scan/volume? Show
  meters when GPS scale present (scan mode + volume when gps gives spacing? volume: no metric =>
  label "units" and offer calibration: set a known distance between two points then Calibrate which
  computes model->m factor).
- Keep numbers visible in bottom bar (Distance 42.7m | Area 1284 m2 | Confidence 87.4%).

### Dashboard panels
- Left "MISSION": Frames 173, GPS ok/missing, Model ok, Coverage 87.4%, Mission Quality.
- Right "AI ANALYSIS": counts (Buildings/Vehicles/People/Vegetation/Roads from scene.counts)
  with a note "(estimated)". If AI disabled/missing: show "AI analysis unavailable".
- Confidence & coverage mini bars.

### Map drawer (right side, toggleable)
- maplibre map centered at gps.anchor when available; draw flight path (points), frame markers,
  model footprint circle approx. Click path point -> set selected frame & focus 3D camera.
  OSM raster source url https://tile.openstreetmap.org/{z}/{x}/{y}.png attribution required.
  If no gps: show message card (no map data) instead of the map.
- In hero mode still allow map if gps available (focus handled to nearest frame).

### Export (menu top-right)
- Client-side exporters under `web/src/lib/exporters.ts` (write files, trigger download):
  - PLY (binary little endian or ASCII) with vertex colors - works for all current meshes.
  - OBJ + MTL + texture PNG for the hero slab: bake jpg+depth pop as displacement with uv;
    write .mtl referencing base color texture png; or if no pop chosen export planar textured quad.
    (Simplest acceptable: OBJ mesh with UVs + MTL + separate PNG texture of the original frame jpg.)
  - GLB via GLTFExporter from `three/examples/jsm/exporters/GLTFExporter.js` (binary true).
  - Mission report: build markdown from manifest/report endpoint and download as .md.
- Buttons grouped: Full reconstruction (Scan/Volume): PLY, GLB, OBJ; Hero: OBJ+MTL+PNG; Report.

### Error states
- Backend unreachable -> prominent banner "Engine offline" with retry (health poll).
- Job error -> show error.message and stage; allow changing settings and reprocessing.
- Depth model unavailable -> job error path shows warning + app enables a "Frame gallery / 2.5D
  preview" mode: render all frame jpgs as flat posters in 3D (no depth) so app remains usable.
- Warnings surfaced from manifest.preflight.warnings as amber chips.

### Visual
Professional dark geospatial/drone UI: dark slate background, cyan/teal accent, orange warnings,
monospace numerals, thin panel borders, 12-13px UI font. All plain CSS (no UI framework) is fine,
or Tailwind if Agent B prefers; keep consistent & self-contained (no network fonts). Must look
polished - this is the demo. Include small app icon inline.

## 5. Shared conventions
- Depth nearness in clients: normalized so bigger = closer to camera by DEFAULT: near =
  (max - v) / (max - min) clamped 0..1 (with global per-frame min/max). Add UI invert toggle.
- All per-frame relative artifact paths must be resolved by client against the base URL
  `/api/jobs/{job_id}/artifact?path=` + encodeURIComponent(relpath).
- Colors: vertex colors straight from jpg pixels (no gamma management for v1).
- Numbers in UI are metric only when scale known; otherwise show "units" and offer calibration.

## 6. Verification before handoff (mandatory)
- Agent A: `python -m compileall server` passes; start uvicorn on 8001 in a background terminal;
  `curl /api/health`; generate fixture(s) with ffmpeg under `scripts/fixtures/`:
  (1) turntable-ish panning synthetic scene, (2) a simple static-ish clip; run `POST /api/jobs`
  for mode scan and volume with `frames=16`, poll to `done`, `curl` manifest + one artifact head
  bytes + report. Keep model caching; a first run downloads models (~150MB total) - expected slow.
- Agent B: `npm run build` passes (tsc + vite). `npm run dev` boots; curl the dev server root gets
  index.html. Provide a dev "sample payload" story if needed (mock manifest util for local UI dev,
  e.g. `web/src/lib/mockManifest.ts`).
- Both: report exact commands used, evidence outputs (HTTP codes, key JSON), and any contract
  deviations.
