import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.environ.get("DF_DATA_DIR", os.path.join(os.path.dirname(BASE_DIR), "data"))
JOBS_DIR = os.path.join(DATA_DIR, "jobs")
MODELS_DIR = os.path.join(DATA_DIR, "models")

FRAME_WIDTH = 768
JPEG_QSCALE = 2
SAMPLE_MULT = 4
SAMPLE_CAP = 240
AI_FRAME_CAP = 24
MAX_UPLOAD_MB = 300
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".webm"}
ARTIFACT_SUBDIRS = ("frames", "depth", "masks", "ai", "gps", "uploads", "exports")

MODEL_URLS = {
    "depth_int8": "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model_int8.onnx",
    "depth_fp32": "https://huggingface.co/SamrawitD/depth_anything_v2_vits.onnx",
    "yolo": "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8n-seg.onnx",
    "seg": "https://huggingface.co/lquint/segformer-b0-finetuned-ade-512-512-onnx/resolve/main/onnx/model.onnx",
    "seg_config": "https://huggingface.co/lquint/segformer-b0-finetuned-ade-512-512-onnx/resolve/main/config.json",
}

MODEL_FILES = {
    "depth_int8": os.path.join(MODELS_DIR, "depth_anything_v2_small_int8.onnx"),
    "depth_fp32": os.path.join(MODELS_DIR, "depth_anything_v2_vits_fp32.onnx"),
    "yolo": os.path.join(MODELS_DIR, "yolov8n-seg.onnx"),
    "seg": os.path.join(MODELS_DIR, "segformer-b0-ade20k.onnx"),
    "seg_config": os.path.join(MODELS_DIR, "segformer-b0-ade20k-config.json"),
}

DEPTH_CHAIN = ["depth_int8", "depth_fp32"]

SEG_LABEL_GROUPS = {
    "buildings": ("building",),
    "roads": ("road",),
    "vegetation": ("tree", "grass", "plant", "field", "forest", "bush"),
    "people": ("person",),
    "vehicles": ("car", "truck", "bus", "bicycle", "motorcycle"),
}

YOLO_DYNAMIC_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
YOLO_CONF = 0.25
YOLO_IOU = 0.45
YOLO_INPUT = 640

STAGE_PROGRESS = {
    "decode": 5,
    "preflight": 10,
    "quality": 20,
    "select": 25,
    "depth": 70,
    "ai": 75,
    "mask": 80,
    "reconstruct": 85,
    "align": 90,
    "confidence": 95,
    "done": 100,
}

DA3_MODEL = os.environ.get("DF_DA3_MODEL", "depth-anything/DA3-LARGE-1.1")

