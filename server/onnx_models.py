import json
import os
import threading

import cv2
import httpx
import numpy as np

import config

_hub_lock = threading.Lock()
_sessions = {}
_loaded_names = set()
_model_notes = {}


class ModelError(RuntimeError):
    pass


def _download(url: str, dest: str, timeout: float = 300.0) -> str:
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return dest
    tmp = dest + ".part"
    headers = {"User-Agent": "DepthForge/1.0"}
    last_err = None
    for attempt in range(3):
        try:
            with httpx.stream("GET", url, headers=headers, follow_redirects=True, timeout=timeout) as resp:
                resp.raise_for_status()
                expected = resp.headers.get("content-length")
                expected = int(expected) if expected and expected.isdigit() else None
                size = 0
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_bytes(1 << 16):
                        fh.write(chunk)
                        size += len(chunk)
                if expected and size != expected:
                    raise ModelError(f"download size mismatch for {url}: got {size}, expected {expected}")
                if size <= 0:
                    raise ModelError(f"downloaded empty file for {url}")
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_err = exc
    raise ModelError(f"failed to download {url}: {last_err}")


def _session_for(key: str, url: str, dest: str):
    with _hub_lock:
        if key in _sessions:
            return _sessions[key]
        _download(url, dest)
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.intra_op_num_threads = max(1, (os.cpu_count() or 4) - 1)
        try:
            sess = ort.InferenceSession(dest, sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as exc:
            raise ModelError(f"onnx load failed for {key}: {exc}") from exc
        _sessions[key] = sess
        _loaded_names.add(key)
        return sess


def model_file_ready(key: str) -> bool:
    dest = config.MODEL_FILES[key]
    return os.path.exists(dest) and os.path.getsize(dest) > 0


def is_loaded(key: str) -> bool:
    return key in _loaded_names


def download_all_models(progress: callable = None):
    keys = ["depth_int8", "yolo", "seg", "seg_config"]
    for i, key in enumerate(keys):
        if key == "seg_config":
            _download(config.MODEL_URLS[key], config.MODEL_FILES[key], timeout=60.0)
        else:
            _session_for(key, config.MODEL_URLS[key], config.MODEL_FILES[key])
        if progress:
            progress(int((i + 1) / len(keys) * 100))


def get_depth_session(fallback_ok: bool = True):
    for key in config.DEPTH_CHAIN:
        try:
            sess = _session_for(key, config.MODEL_URLS[key], config.MODEL_FILES[key])
            _model_notes["depth"] = key
            return sess
        except ModelError:
            continue
    raise ModelError("depth fallback chain exhausted (int8 and fp32 both failed)")


def get_yolo_session():
    _model_notes["yolo"] = "yolo"
    return _session_for("yolo", config.MODEL_URLS["yolo"], config.MODEL_FILES["yolo"])


def get_seg_session():
    _model_notes["seg"] = "seg"
    return _session_for("seg", config.MODEL_URLS["seg"], config.MODEL_FILES["seg"])


def load_seg_labels() -> dict:
    dest = config.MODEL_FILES["seg_config"]
    _download(config.MODEL_URLS["seg_config"], dest, timeout=60.0)
    with open(dest, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    id2label = cfg.get("id2label", {})
    return {int(k): v for k, v in id2label.items()}


def _input_meta(sess):
    inp = sess.get_inputs()[0]
    name = inp.name
    dims = [int(d) if isinstance(d, int) else -1 for d in inp.shape]
    return name, dims


def input_spatial(sess, fallback):
    _, dims = _input_meta(sess)
    if len(dims) >= 4 and dims[-1] > 0 and dims[-2] > 0:
        return dims[-1], dims[-2]
    if len(dims) >= 3:
        h = dims[-2] if dims[-2] > 0 else fallback
        w = dims[-1] if dims[-1] > 0 else fallback
        return w, h
    return fallback, fallback


def prepare_imagenet(rgb: np.ndarray, w: int, h: int) -> np.ndarray:
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    resized = resized / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    resized = (resized - mean) / std
    return np.transpose(resized, (2, 0, 1))[None, ...]


def run_depth(rgb: np.ndarray, frame_h: int, frame_w: int) -> np.ndarray:
    sess = get_depth_session()
    name, dims = _input_meta(sess)
    fallback = 518
    w = dims[-1] if len(dims) >= 2 and dims[-1] > 0 else fallback
    h = dims[-2] if len(dims) >= 2 and dims[-2] > 0 else fallback
    blob = prepare_imagenet(rgb, w, h)
    out = sess.run(None, {name: blob})[0]
    arr = np.asarray(out)
    if arr.dtype.kind in "iu":
        arr = arr.astype(np.float32)
        if arr.size and arr.max() > 0 and arr.max() <= 255:
            arr = arr / 255.0
    arr = arr.astype(np.float32)
    while arr.ndim > 2 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 2:
        arr = arr[0] if arr.ndim == 3 else arr.squeeze()
    return cv2.resize(arr, (frame_w, frame_h), interpolation=cv2.INTER_LINEAR)


def run_seg(rgb: np.ndarray, frame_h: int, frame_w: int) -> np.ndarray:
    sess = get_seg_session()
    name = sess.get_inputs()[0].name
    w = input_spatial(sess, 512)[0]
    h = input_spatial(sess, 512)[1]
    blob = prepare_imagenet(rgb, w, h)
    out = np.asarray(sess.run(None, {name: blob})[0])
    if out.ndim == 4:
        out = out[0]
    if out.ndim == 3 and out.shape[0] > out.shape[-1]:
        seg = np.argmax(out, axis=0).astype(np.int32)
    else:
        seg = np.argmax(out, axis=-1).astype(np.int32)
    return cv2.resize(seg, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)
