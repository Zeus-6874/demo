import csv
import io
import math
import re
import subprocess

import numpy as np

_ISO_RE = re.compile(r"([+-]\d{1,3}(?:\.\d+)?)([+-]\d{1,3}(?:\.\d+)?)(?:[/]([+-]?\d+(?:\.\d+)?))?")
_GPS_PAREN_RE = re.compile(r"GPS\s*\(([^)]*)\)", re.IGNORECASE)
_CUE_RE = re.compile(r"(\d{1,2}):(\d{2}):(\d{2})[,.](\d{3})\s*-->")
_FIELD_RE = re.compile(
    r"(?:lat(?:itude)?|lat_y)\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)"
    r"[^\d+-]*?"
    r"(?:lon(?:gitude)?|lon_x|lng)\s*[:=]?\s*([+-]?\d+(?:\.\d+)?)"
    r"(?:[^\d+-]*?(?:alt(?:itude)?|h)\s*[:=]?\s*([+-]?\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)


def probe_exif_gps(video_path: str):
    cmd = ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", video_path]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return None
    try:
        import json

        data = json.loads(proc.stdout)
    except ValueError:
        return None
    tags = {}
    fmt = data.get("format", {})
    if isinstance(fmt.get("tags"), dict):
        tags.update(fmt["tags"])
    for st in data.get("streams", []):
        if isinstance(st.get("tags"), dict):
            tags.update(st["tags"])
    for key, val in tags.items():
        text = f"{key}={val}"
        m = _ISO_RE.search(str(val))
        if m:
            lat, lon = float(m.group(1)), float(m.group(2))
            alt = float(m.group(3)) if m.group(3) is not None else None
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                return {"lat": lat, "lon": lon, "alt": alt, "t": 0.0}
    return None


def parse_csv(data: bytes) -> list:
    text = data.decode("utf-8", errors="replace")
    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return []
    cols = {c.strip().lower(): c for c in reader.fieldnames}

    def pick(*names):
        for nm in names:
            if nm in cols:
                return cols[nm]
        return None

    tcol = pick("t", "time", "ts", "timestamp", "seconds", "sec")
    latcol = pick("lat", "latitude", "lat_y")
    loncol = pick("lon", "lng", "longitude", "lon_x", "lon", "long")
    altcol = pick("alt", "altitude", "height", "h", "alt_m", "altitude_m")
    if not latcol or not loncol:
        return []
    fixes = []
    fallback_t = 0.0
    for row in reader:
        try:
            lat = float(row[latcol].strip())
            lon = float(row[loncol].strip())
        except (KeyError, ValueError, AttributeError):
            continue
        alt = None
        if altcol and altcol in row and row[altcol] is not None and str(row[altcol]).strip():
            try:
                alt = float(row[altcol].strip())
            except ValueError:
                alt = None
        t = None
        if tcol and tcol in row and row[tcol] is not None and str(row[tcol]).strip():
            try:
                t = float(row[tcol].strip())
            except ValueError:
                t = None
        if t is None:
            t = fallback_t
            fallback_t += 1.0
        fixes.append({"t": t, "lat": lat, "lon": lon, "alt": alt})
    fixes.sort(key=lambda f: f["t"])
    return fixes


def parse_srt(data: bytes) -> list:
    text = data.decode("utf-8", errors="replace")
    fixes = []
    current_t = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        cue = _CUE_RE.search(line)
        if cue:
            h, m, s, ms = (int(cue.group(i)) for i in range(1, 5))
            current_t = h * 3600 + m * 60 + s + ms / 1000.0
            continue
        fix = None
        gpar = _GPS_PAREN_RE.search(line)
        if gpar:
            parts = [p.strip() for p in gpar.group(1).split(",")]
            try:
                lat = float(parts[0])
                lon = float(parts[1])
                alt = float(parts[2]) if len(parts) > 2 and parts[2] else None
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    fix = {"lat": lat, "lon": lon, "alt": alt}
            except (ValueError, IndexError):
                fix = None
        if fix is None:
            fm = _FIELD_RE.search(line)
            if fm:
                lat, lon = float(fm.group(1)), float(fm.group(2))
                alt = float(fm.group(3)) if fm.group(3) is not None else None
                if -90 <= lat <= 90 and -180 <= lon <= 180:
                    fix = {"lat": lat, "lon": lon, "alt": alt}
        iso = _ISO_RE.search(line)
        if fix is None and iso and "gps" not in line.lower():
            lat, lon = float(iso.group(1)), float(iso.group(2))
            if -90 <= lat <= 90 and -180 <= lon <= 180:
                fix = {"lat": lat, "lon": lon, "alt": float(iso.group(3)) if iso.group(3) else None}
        if fix is not None:
            fixes.append({"t": current_t if current_t is not None else 0.0, **fix})
    fixes.sort(key=lambda f: f["t"])
    out = []
    seen_t = set()
    for f in fixes:
        if f["t"] in seen_t:
            continue
        seen_t.add(f["t"])
        out.append(f)
    return out


def parse_gps_file(filename: str, data: bytes) -> tuple:
    lower = filename.lower()
    fixes = []
    source = None
    if lower.endswith(".csv"):
        fixes = parse_csv(data)
        source = "csv"
    elif lower.endswith(".srt"):
        fixes = parse_srt(data)
        source = "srt"
    if not fixes:
        return None
    fixes = [f for f in fixes if f["lat"] is not None and f["lon"] is not None]
    if not fixes:
        return None
    return source, fixes


def _equirect(lat, lon, alt, a_lat, a_lon, a_alt):
    lat0 = math.radians(a_lat)
    e = (lon - a_lon) * 111320.0 * math.cos(lat0)
    n = (lat - a_lat) * 110540.0
    u = (alt if alt is not None else 0.0) - a_alt
    return e, n, u


def build_gps(fixes: list, frame_times: list, source: str) -> dict:
    anchor = fixes[0]
    a_alt = anchor.get("alt") or 0.0

    if len(fixes) == 1 and frame_times:
        lo = min(frame_times) - 1.0
        hi = max(frame_times) + 1.0
        fixes = [dict(fixes[0], t=lo), dict(fixes[0], t=hi)]
    elif len(fixes) == 1:
        fixes = [dict(fixes[0], t=0.0), dict(fixes[0], t=1.0)]

    pts = []
    for f in fixes:
        e, n, u = _equirect(f["lat"], f["lon"], f.get("alt"), anchor["lat"], anchor["lon"], a_alt)
        pts.append({"t": f["t"], "lat": f["lat"], "lon": f["lon"], "alt": f.get("alt"), "e": e, "n": n, "u": u})

    times = np.array([f["t"] for f in fixes], dtype=float)
    lats = np.array([f["lat"] for f in fixes], dtype=float)
    lons = np.array([f["lon"] for f in fixes], dtype=float)
    alts = np.array([f.get("alt") if f.get("alt") is not None else a_alt for f in fixes], dtype=float)

    interp = []
    continuity_n = 0
    for ft in frame_times:
        fix_ok = bool(np.any(np.abs(times - ft) <= 2.0))
        if fix_ok:
            continuity_n += 1
        lat = float(np.interp(ft, times, lats))
        lon = float(np.interp(ft, times, lons))
        alt = float(np.interp(ft, times, alts))
        e, n, u = _equirect(lat, lon, alt, anchor["lat"], anchor["lon"], a_alt)
        interp.append({"lat": lat, "lon": lon, "alt": alt, "e": e, "n": n, "u": u})
    continuity = continuity_n / max(1, len(frame_times))
    per_frame = bool(len(frame_times) > 0 and continuity > 0)
    gps_obj = {
        "available": True,
        "source": source,
        "anchor": {"lat": anchor["lat"], "lon": anchor["lon"], "alt": anchor.get("alt")},
        "enu_scale_m": 1.0,
        "points": pts,
        "per_frame": per_frame,
    }
    return {"gps": gps_obj, "interp": interp, "continuity": continuity}
