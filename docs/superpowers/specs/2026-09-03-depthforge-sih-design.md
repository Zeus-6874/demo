# DepthForge — Single-Pass Drone Video -> Metric 3D Reconstruction (SIH26158 Prototype)

Date: 2026-09-03
Status: Approved design (v3, consolidated + reviewed corrections)

## 1. Product Positioning

DepthForge is an AI-assisted single-pass drone-video-to-3D reconstruction platform. It
accepts a drone MP4 together with optional GPS/flight metadata and produces an
interactive, measurable and georeferenced 3D representation.

Metric accuracy depends on available GPS/telemetry and scene/camera conditions; the MVP
does not claim survey-grade accuracy.

> DepthForge transforms a single-pass drone video into an AI-assisted, georeferenced and
> measurable 3D digital representation - reducing the need for repeated flight passes
> while providing visualization, scene understanding and actionable spatial analysis.

The prototype has three primary output modes and a full mission dashboard. The original
DepthForge concept (general MP4 -> depth-based 3D) is preserved: Volume Mode and Hero
Frame Mode remain the universal reconstruction fallbacks (guaranteed provided the depth
model is available), while Scan Mode becomes the SIH-focused reconstruction mode. The core
is always built first so the demo always has a working path.

## 2. Output Modes

### A. Scan Mode - Primary Reconstruction Mode

Designed for a single continuous drone pass over, around or through a scene.

Pipeline:
0. Run Mission Preflight (see Mission Preflight & Validation).
1. Sample frames from the video.
2. Evaluate frame quality (see Frame Intelligence Engine).
3. Remove/reduce redundant and unusable frames.
4. Estimate monocular depth for selected frames.
5. Detect dynamic objects using AI (YOLO-seg).
6. Generate depth-aware geometry.
7. Fuse the reconstructed frames.
8. Align the reconstruction using GPS/metadata where available.
9. Generate the final 3D model (point cloud + mesh + vertex colors).
10. Calculate reconstruction confidence and coverage.

Objective: continuous 3D representation from a single drone flight/pass, rather than
requiring conventional repeated flight paths.

Scan Mode is a **depth-fusion reconstruction** - each frame's estimated depth extrudes the
geometry that is then fused. It is NOT a classical visual hull (no silhouette carving),
and the implementation must not drift into a visual-hull approach; depth-fusion is better
suited to the broader drone-scene requirement.

- Prototype reconstruction engine (this build): depth-based fusion.
- Production upgrade (documented roadmap, NOT built here): SfM/SLAM, camera-pose
  estimation, bundle adjustment, RTK/PPK and GCP optimization replace/augment the MVP
  reconstruction engine.

Reconstruction engine MVP flow:

```
Frames -> Depth Maps -> Depth-aware geometry -> Frame fusion -> Point Cloud -> Mesh
```

Advanced pipeline (roadmap, shown in UI/spec only):

```
Frames -> Feature Detection -> Feature Matching -> Camera Pose Estimation ->
SfM / SLAM -> Depth Fusion -> Bundle Adjustment -> Dense Point Cloud ->
Mesh / Gaussian Splat
```

### B. Volume Mode - Universal Video Mode

Works on essentially any video, even when there is insufficient viewpoint information for
reliable scene fusion.

- Sample N frames evenly across the clip.
- Each frame becomes a depth-extruded relief mesh (`Frame i -> Depth -> Relief`).
- Reliefs are combined into one continuous 3D model laid out along the video-time axis,
  producing a stacked "slice" representation that can be freely orbited.
- Serves as: universal fallback, visualization of video depth, way to process difficult
  footage, and a guaranteed reconstruction fallback **provided that the depth model is
  available** (Volume Mode still depends on depth estimation for extrusion).

### C. Hero Frame Mode

- Any processed frame can be selected as a hero frame.
- The system creates a high-quality depth-extruded bas-relief.
- Exportable as OBJ + MTL + texture PNG.
- Suitable for individual buildings, terrain, infrastructure, objects, and
  presentation-quality outputs.

## 3. Mission Preflight & Validation

Before any reconstruction, DepthForge validates whether the mission is suitable for
reconstruction. This demonstrates that DepthForge evaluates its input instead of blindly
processing it.

```
MP4 + GPS
   |
   v
MISSION PREFLIGHT
   |
   +------------------------------------+
   | Video duration                     |
   | Resolution / FPS                   |
   | GPS availability                   |
   | GPS continuity                     |
   | Motion / blur                      |
   | Viewpoint variation                |
   | Frame coverage                     |
   +------------------------------------+
   |
   v
Reconstruction
```

Checks and their MVP signals:
- Video duration, resolution, FPS, codec: via ffprobe.
- GPS availability + continuity: parsed telemetry; ratio of frames covered by valid fixes
  and max gap between consecutive fixes.
- Motion / blur: sampled-frame blur statistics (feeds per-frame quality too).
- Viewpoint variation: heuristic estimate from sampled frames (mean inter-frame
  optical-flow/feature displacement and spatial coverage spread). Labeled a heuristic
  estimate in the UI.
- Frame coverage: fraction of sampled frames passing quality + usability thresholds.

Output: a **Mission Quality score (0-100)** plus a mode recommendation:

```
MISSION QUALITY: 82/100 - Suitable for Scan Mode
```
```
MISSION QUALITY: 41/100 - Volume Mode recommended
```

The Mission Quality score also seeds the reconstruction confidence calculation.

## 4. Frame Intelligence Engine

Each candidate frame receives a quality score 0-100 based on:
- Sharpness (Laplacian variance).
- Motion blur estimate.
- Brightness / exposure.
- Contrast.
- Duplicate/redundant content + cross-frame image similarity (histogram + perceptual hash).

Decision: poor-quality frames are excluded or given lower reconstruction weight. This
reduces unnecessary depth inference and improves reconstruction quality.

Example behavior:

```
FRAME QUALITY
Frame 001   92%  keep
Frame 002   88%  keep
Frame 003   31%  skip - motion blur
Frame 004   94%  keep
Frame 005   42%  skip - exposure
Frame 006   90%  keep
```

Frame selection policy (MVP): sample at ~2-4x the requested frame count, score each, keep
the highest-scoring diverse subset up to the requested count (respecting temporal spread).

## 5. AI Scene Understanding

DepthForge runs an AI model on selected frames to build scene analytics.

Detectable classes (per model support):
- SegFormer-b0 (ADE20K): buildings, trees/vegetation, roads, sky, vehicles, people, etc.
- YOLOv8n-seg (COCO): people, vehicles (car/truck/bus/bicycle/motorcycle), animals.

Example AI card:

```
AI SCENE ANALYSIS
Buildings   14
Vehicles    17
Vegetation  43
People       6
```

Counting labels are honest by construction:
- People + vehicles are reported as **detected objects** (YOLOv8n-seg instance detections
  aggregated across selected frames and deduplicated by mask IoU overlap between
  temporally adjacent frames). Temporal IoU deduplication is not true multi-object
  tracking; ByteTrack/SORT-style tracking would improve this substantially but is NOT
  mandatory for the six-hour build (roadmap).
- Buildings, vegetation, roads are reported as **estimated scene component counts**:
  connected components (8-connectivity, minimum-area threshold) computed on the SegFormer
  ADE20K class masks per frame, taking the max component count across sampled frames.
  Vegetation additionally folds in `tree` + `grass`/`plant` ADE labels. A single building
  may fragment across frames, so these numbers are estimates, not definitive object counts.

## 6. Dynamic Object Detection & Masking

Moving objects (cars, people, animals) are a challenge in aerial reconstruction.

```
Drone Frame -> YOLO Detection -> Dynamic Object Identification -> Object Mask ->
Reconstruction
```

- YOLOv8n-seg produces instance masks for dynamic classes.
- Masks down-weight or exclude those pixels from depth fusion and reconstruction weight.
- For the MVP, detection and masking are implemented and applied to depth-aware geometry
  fusion. A future production pipeline integrates masks into pose estimation and bundle
  adjustment (roadmap only).

## 7. Monocular Depth Engine

The backend uses a lightweight pretrained monocular depth model.

| Priority | Model | Asset |
|---|---|---|
| Primary | Depth Anything V2 Small (int8) | `onnx-community/depth-anything-v2-small` -> `onnx/model_int8.onnx` (~27MB) |
| Fallback 1 | Depth Anything V2 Small (fp32) | `SamrawitD/depth_anything_v2_vits.onnx` (~99MB) |
| Fallback 2 | MiDaS | Only if a reachable pre-exported ONNX is located at implementation time; otherwise report "depth fallback exhausted". |

Flow: `RGB Frame -> Depth Anything V2 -> Float32 Depth Map`. The model manager walks the
chain on download/load/init failure and continues. Models are auto-downloaded at first use
and cached under `data/models/`.

## 8. Reconstruction Engine

The reconstruction engine combines RGB + depth + frame quality + AI masks + frame
relationships + GPS to produce: depth surfaces, point clouds, meshes, textured
representations, and confidence information.

MVP depth-fused reconstruction approach (Scan Mode):
- Per kept frame: build a depth-aware triangle mesh or dense point patch from the depth
  map and RGB (back-projection under an assumed perspective camera with configurable FOV).
- Fuse frames into a single point cloud using GPS-derived baselines where available
  (translation between frames); where GPS is absent or unreliable, fuse along a best-effort
  temporal/registration path and report lower confidence. Redundant points are
  voxel-downsampled.
- Mesh surface (screen-space / grid-stitched with distance culling) with vertex colors from
  RGB; holes remain where depth disagrees between views.

This is a depth-fusion approach, not a classical visual-hull reconstruction; the
implementation must not silently fall back to silhouette carving.

Registration honesty requirement: the MVP must not claim survey-grade accuracy. Outputs that
cannot be confidently aligned are labeled accordingly and surfaced via confidence + coverage
scores. The dashboard copy uses "GPS-assisted alignment/georeferencing" wording, never
"survey-grade".

## 9. GPS & Georeferencing

Inputs accepted (parser priority order):
1. MP4 EXIF / container metadata GPS (probe via ffmpeg).
2. GPS CSV (frame/time-indexed lat, lon, altitude).
3. DJI-style SRT flight data (best-effort parse).
4. Missing GPS: warn, continue reconstruction; georeferencing unavailable; offer manual
   scale calibration.

Transform: WGS84 latitude/longitude/altitude -> local ENU tangent-plane coordinates anchored
at the first GPS fix. GPS-derived frame baselines provide an external metric reference used
to scale and align the depth-based reconstruction. GPS does not by itself make monocular
depth geometrically correct.

Orientation limitation (explicit): ENU gives geographic coordinates, not camera
orientation. For the MVP, GPS provides translation/scale alignment only; camera orientation
is estimated/approximated from frame relationships or an assumed flight direction. For the
production version, GPS + IMU provides both position and orientation constraints.

Dashboard section:

```
GEOREFERENCING
Coordinate System   WGS84
Latitude            19.0760 deg
Longitude           72.8777 deg
Altitude            84.2 m
GPS Alignment       complete
```

Production accuracy layer (roadmap only): GPS + IMU + RTK/PPK + Ground Control Points +
Bundle Adjustment -> high-accuracy georeferencing.

## 10. Metric Scale & Measurement

Interactive measurement tools on the 3D model (raycast against mesh):
- Distance: pick two points -> distance (m).
- Area: pick a polygonal region -> area (m^2).
- Height: pick a ground point and a top point -> height (m).

Scale calibration: metric scale requires a known reference. If GPS baseline is available,
auto-scale is used. Otherwise the user can calibrate:

```
Known distance: 10 m
Measured distance: 9.43 units
[ CALIBRATE SCALE ]
```

The system recalibrates all displayed measurements.

## 11. Reconstruction Confidence & Coverage

Every reconstruction receives a confidence score derived from:
- Number of contributing frames.
- Feature/observation coverage.
- Depth consistency.
- Frame quality.
- GPS consistency.
- Reconstruction density.
- Mission Quality score (from preflight).

Coverage metrics card:

```
MISSION COVERAGE    87.4%
Frames captured     248
Frames selected     173
Frames registered   161
Coverage            87.4%
Model confidence    91.2%
GPS consistency     94.7%
```

- Confidence can be visualized as a spatial confidence overlay directly on the 3D model
  (HIGH / MEDIUM / LOW regions) to communicate uncertainty instead of presenting every
  region as equally accurate.
- Coverage = registered / captured frames blended with spatial footprint estimate.

## 12. Architecture

```
UAV
  |  single-pass MP4 + GPS + metadata
  v
FFmpeg (video decoding)
  -> Mission Preflight (duration / resolution / FPS / GPS / blur / viewpoint / coverage)
  -> Frame Intelligence (blur/exposure/sharpness/redundancy)
  -> Depth AI (Depth Anything V2 int8 -> fp32 -> MiDaS)
       |-> YOLO Scene Understanding / Dynamic Object Masking
       |-> GPS / EXIF Alignment -> Geographic Coordinates (translation/scale only)
       v
Reconstruction Engine (depth fusion) -> Point Cloud / Mesh / Confidence
  -> Georeferenced 3D Model -> DEPTHFORGE WEB INTERFACE
```

Components:

- `web/` - Vite + React + TypeScript + Three.js + React Three Fiber + MapLibre GL.
  Responsible for: viewer, 3D interaction, model visualization, map, measurement,
  confidence visualization, controls, export, dashboard.
- `server/` - Python + FastAPI + ONNX Runtime + FFmpeg + OpenCV + NumPy.
  Models: Depth Anything V2, YOLO (seg), SegFormer. Responsible for: MP4 ingestion, video
  decoding, frame sampling, mission preflight validation, frame quality analysis, depth
  inference, AI detection, masking, GPS parsing, reconstruction preparation, progress
  reporting.
- `data/` storage tree (per job under `data/jobs/{job_id}/`):

```
uploads/  frames/  depth/  gps/  masks/  pointclouds/  meshes/  exports/
frame_001.jpg   frame_001.depth (float32 bin)   frame_001.mask (png)   ...
```

- RGB stored as JPEG; depth as lossless float32 binary; masks stored separately.
- Models cached under `data/models/`.

## 13. Backend API

```
GET  /api/health
  { "ffmpeg": true, "depth_model": true, "yolo_model": true,
    "seg_model": true, "gps_parser": true, "status": "ready" }

POST /api/jobs            multipart: MP4 + optional GPS/metadata + mode + frame_count + settings
  -> { "job_id": "..." }

GET  /api/jobs/{job_id}            -> { "status": "processing|done|error",
                                        "progress": 82, "stage": "reconstruction",
                                        "metrics": { "mission_quality": 82, "...": "..." },
                                        "error": null }

GET  /api/jobs/{job_id}/frames/{frame_id}    frame artifacts (jpg / .depth / .mask / json)
GET  /api/jobs/{job_id}/model                final model manifest + files
GET  /api/jobs/{job_id}/report               mission summary JSON (optional report export)
```

Progress stages: `decode` -> `preflight` -> `quality` -> `select` -> `depth` -> `ai` ->
`mask` -> `reconstruct` -> `align` -> `confidence`. Processing runs in a background worker
per job; state kept in memory with artifacts on disk (prototype scale). The preflight result
(`mission_quality`, mode recommendation) is available to the UI before reconstruction
starts so it can steer the user (e.g., suggest Volume Mode for low scores).

## 14. Frontend UX / Data Flow

Step 1 - Upload: dropzone with MP4 (primary) and optional GPS/SRT/telemetry file.
Step 2 - Mission Preflight: immediately after upload, a preflight card reports the checks
and Mission Quality with a mode recommendation (e.g., "82/100 - Suitable for Scan Mode" or
"41/100 - Volume Mode recommended"). The user can still override the mode.
Step 3 - Configure:

```
RECONSTRUCTION SETTINGS
MODE              Scan | Volume | Hero Frame
Frames            [100]
Quality           [Balanced]
GPS Alignment     [x] Enabled
AI Detection      [x] Enabled
Dynamic Object Masking [x] Enabled
Confidence Analysis    [x] Enabled
[ PROCESS ]
```

Step 4 - Live processing console: stage checklist (Mission validated, Video decoded, Frames
extracted, Quality analysis, High-quality frames selected, Depth estimation, AI scene
analysis, Dynamic objects identified, Reconstruction, GPS alignment, Confidence analysis) +
progress bar + live frame thumbnails.

Main 3D Dashboard (professional drone-analysis platform layout):

```
+-------------------------------------------------------------+
| DEPTHFORGE                                    MISSION #AERO-042 |
+----------------+---------------------------+------------------+
| MISSION         |                           | AI ANALYSIS      |
| Frames 173      |        3D MODEL           | Buildings    14  |
| GPS ok          |                           | Vehicles    17  |
| Model ok        |                           | People       6  |
| Coverage 87.4%  |                           | Trees       43  |
+----------------+---------------------------+------------------+
| Distance 42.7 m | Area 1,284 m^2 | Confidence 87.4%           |
+--------------------------------------------------------------+
```

Viewer controls:
- Camera: Orbit, Pan, Zoom, Reset.
- Model: Solid, Wireframe, Point cloud, Textured, Confidence overlay, AI overlay.
- Reconstruction: Slice Spacing, Hull Resolution, Depth Scale sliders.
- Mode tabs: [Scan] [Volume] [Hero].

Map View (MapLibre GL map with OSM-based tiles):
- Overlays: drone flight path, GPS points, reconstructed area/model footprint, model
  location, detected objects, coverage, low-confidence regions.
- Click a map location to focus the corresponding region in the 3D viewer (same ENU anchor).

## 15. Export

- Full reconstruction (Scan/Volume): GLB, PLY, OBJ (with vertex colors).
- Hero Frame: OBJ + MTL + PNG texture.
- Optional report: Mission Summary (frames processed, coverage, GPS info, AI detections,
  measurements, confidence). Downloads directly from the viewer.

## 16. Error Handling

| Condition | Behavior |
|---|---|
| Unsupported/corrupt video | Surfaced ffmpeg error; prompt to upload another video. |
| Depth model download/load failure | Log, walk fallback chain (int8 -> fp32 -> MiDaS if available), continue; status shows which model served. |
| Depth fallback chain exhausted | Job errors with a clear message; the UI offers an emergency fallback view - Frame Gallery / 2.5D preview (all sampled frames as an orbitable 3D contact sheet, no depth extrusion) - instead of failing outright. |
| Low Mission Quality / insufficient viewpoint variation | Mission Quality warning with recommendations (slower flight, more frames, Volume mode recommended). |
| Missing GPS | Warning; reconstruction continues; georeferencing unavailable; manual scale calibration offered. |
| Poor video quality (e.g., 67% blurred) | Quality warning; use highest-quality frames only. |
| YOLO/Seg model failure | Scene card degrades gracefully (empty/partial), reconstruction continues. |

## 17. Testing

Backend E2E fixture: a generated synthetic turntable/drone MP4 (ffmpeg-rendered scene) runs
the full job path: upload -> job -> preflight -> decode -> quality -> depth -> AI -> masks ->
artifacts -> reconstruction -> model + report. Test matrix: valid MP4, corrupt MP4,
unsupported codec, short video, insufficient frames, model failure + fallback, GPS present,
GPS absent, dynamic objects present, poor-quality frames, and preflight recommendation
correctness (low-variation clip recommends Volume Mode).

Frontend unit tests: depth -> geometry, mesh generation, frame selection, GPS ENU
transformation, mission quality/preflight scoring, confidence calculation, distance
measurement, area measurement, model export writers.

Full system: verify Upload -> Preflight -> Process -> 3D -> Map -> AI -> Measure -> Export
through the deployment preview URL.

## 18. Ordered Build Plan (Full Scope, Core-First)

Each phase ends in a working state; the guaranteed demo path (Volume mode, provided the
depth model is available) is intact from phase 3 onward. If all depth models fail, the
Frame Gallery / 2.5D preview fallback keeps the app usable.

1. Core (setup 0:00-1:30): repo scaffold; FastAPI server + health; ffmpeg decode + frame
   sampling; mission preflight (probe + mission quality); frame quality scoring; Vite/React
   shell; proxy wiring; synthetic fixture.
2. Depth (1:30-2:30): model manager (download + cache + fallback); depth inference; depth
   artifacts + progress reporting; live thumbnails.
3. 3D (2:30-3:15): Volume relief stack; Hero relief; Scan depth-fused reconstruction
   (point cloud + mesh); Three.js viewport; export writers (GLB/PLY/OBJ); Frame Gallery /
   2.5D preview fallback.
4. GPS/map (3:15-4:00): EXIF/CSV/SRT parsers; WGS84->ENU; auto metric scale; model
   footprint; MapLibre map drawer + click-to-focus.
5. AI (4:00-4:45): YOLO-seg dynamic objects + masks; SegFormer scene understanding; AI card.
6. Analysis/UI (4:45-5:30): measurement tools + scale calibration; confidence + coverage +
   spatial confidence overlay; dashboard polish; hero export; mission report.
7. Integration/test (5:30-6:00): E2E on fixture; fallback paths exercised; demo video + PPT
   notes + backup dataset.

## 19. Out of Scope for the MVP (YAGNI)

User accounts, cloud infrastructure, mobile app, multi-drone reconstruction, custom model
training, custom SfM implementation, real-time streaming reconstruction, full RTK/PPK
hardware integration, LiDAR fusion, full bundle adjustment, autonomous drone flight,
advanced neural rendering, multi-object tracking (ByteTrack/SORT).

## 20. Production Roadmap (documented, not built)

MVP (mission preflight, monocular depth, AI detection, GPS alignment, 3D fusion,
measurement, confidence) -> production (SfM/SLAM, IMU fusion for position + orientation,
RTK/PPK, GCPs, bundle adjustment, multi-object tracking, Gaussian splatting) ->
high-accuracy digital twin.

## 21. Key Decisions & Assumptions

- Hybrid architecture approved: backend (Python/FastAPI) does decode/preflight/quality/
  depth/AI/GPS/mask/reconstruction-prep; browser does 3D rendering, measurement, map,
  dashboard, export.
- Compute runs on sandbox CPU via onnxruntime (int8/quantized models chosen for speed).
- Models auto-downloaded from HuggingFace/GitHub and cached in `data/models/`; every one
  verified reachable (Depth Anything V2 Small int8 ~27MB, fp32 ~99MB; YOLOv8n-seg onnx
  v8.4.0; SegFormer-b0 ADE20K ~15MB). MiDaS fallback is opportunistic only (no reliable
  pre-exported ONNX found during design).
- Metric measurements are honest: auto-scale from GPS baselines when present, otherwise
  manual reference calibration; MVP never claims survey-grade accuracy.
- GPS provides translation/scale alignment only; camera orientation is approximated (ENU
  alone does not solve orientation). This is stated explicitly in the UI copy.
- Scan Mode reconstruction is depth-fusion (never visual-hull); its quality on real drone
  footage depends on camera motion. The UI always reports Mission Quality +
  confidence/coverage and recommends Volume Mode for low-suitability footage.
- Scene analytics labels are estimates ("detected objects", "estimated scene component
  counts"), never definitive counts.
