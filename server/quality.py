import cv2
import numpy as np

SHARP_REF = 160.0
BLUR_LAP = 45.0
BRIGHT_MIN = 40.0
BRIGHT_MAX = 215.0


def _lapvar(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _dhash(gray, hash_size=8):
    small = cv2.resize(gray, (hash_size + 1, hash_size), interpolation=cv2.INTER_AREA)
    diff = small[:, 1:] > small[:, :-1]
    return diff.flatten()


def _hamming(a, b):
    return int(np.count_nonzero(a != b))


def _hist(gray, bins=32):
    hist = cv2.calcHist([gray], [0], None, [bins], [0, 256]).astype(np.float32)
    cv2.normalize(hist, hist)
    return hist


def analyze_frames(grays, requested):
    n = len(grays)
    laps = np.zeros(n)
    means = np.zeros(n)
    stds = np.zeros(n)
    hashes = []
    hists = []
    for i, g in enumerate(grays):
        if g is None:
            laps[i], means[i], stds[i] = 0.0, 0.0, 0.0
            hashes.append(_dhash(np.zeros((32, 32), dtype=np.uint8)))
            hists.append(_hist(np.zeros((32, 32), dtype=np.uint8)))
            continue
        laps[i] = _lapvar(g)
        means[i] = float(g.mean())
        stds[i] = float(g.std())
        hashes.append(_dhash(g))
        hists.append(_hist(g))

    def exposure(m):
        if m < BRIGHT_MIN:
            return max(0.0, m / BRIGHT_MIN)
        if m > BRIGHT_MAX:
            return max(0.0, (255.0 - m) / (255.0 - BRIGHT_MAX))
        return 1.0

    base = np.zeros(n)
    pass_mask = np.zeros(n, dtype=bool)
    for i in range(n):
        sharp = min(1.0, laps[i] / SHARP_REF)
        blur_ok = 1.0 if laps[i] >= BLUR_LAP else max(0.0, laps[i] / BLUR_LAP)
        expo = exposure(means[i])
        cont = min(1.2, stds[i] / 55.0)
        cont = min(1.0, cont)
        base[i] = 0.35 * sharp + 0.25 * expo + 0.20 * cont + 0.20 * blur_ok
        pass_mask[i] = laps[i] >= 18 and BRIGHT_MIN * 0.6 <= means[i] <= 240

    base = np.clip(base, 0.0, 1.0) * 100.0

    kept = _select_diverse(base, n, requested)
    keep_flags = [False] * n
    for k in kept:
        keep_flags[k] = True

    scores = base.tolist()
    last_kept = None
    for i in range(n):
        red = 0.0
        if last_kept is not None:
            hd = _hamming(hashes[i], hashes[last_kept])
            corr = float(cv2.compareHist(hists[i], hists[last_kept], cv2.HISTCMP_CORREL))
            if hd <= 2 and corr >= 0.99:
                red = 0.4
            elif hd <= 6 and corr >= 0.995:
                red = 0.25
        scores[i] = base[i] * (1.0 - red)
        if keep_flags[i]:
            last_kept = i

    blur_ratio = float(np.mean(laps < BLUR_LAP))
    coverage = float(np.mean(pass_mask))
    return scores, keep_flags, blur_ratio, coverage


def _select_diverse(base, n, requested):
    if n == 0:
        return []
    k = min(requested, n)
    bucket_of = [min(k - 1, i * k // n) for i in range(n)]
    chosen = []
    for b in range(k):
        cand = [i for i in range(n) if bucket_of[i] == b]
        if cand:
            best = max(cand, key=lambda i: base[i])
            chosen.append(best)
    chosen.sort()
    return chosen


def viewpoint_flow(grays, target_w=160):
    smalls = []
    for g in grays:
        if g is None:
            smalls.append(np.zeros((90, target_w), dtype=np.uint8))
            continue
        h, w = g.shape
        if w > target_w:
            nh = max(2, int(round(h * target_w / w)))
            smalls.append(cv2.resize(g, (target_w, nh), interpolation=cv2.INTER_AREA))
        else:
            smalls.append(g)
    mags = []
    for i in range(len(smalls) - 1):
        a, b = smalls[i], smalls[i + 1]
        if a.shape != b.shape:
            continue
        try:
            flow = cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            mag = float(np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2).mean())
        except cv2.error:
            mag = 0.0
        mags.append(mag)
    if not mags:
        return 0.0, 0.0
    mean_mag = float(np.mean(mags))
    norm = max(0.0, min(1.0, (mean_mag - 0.25) / 1.75))
    return norm, mean_mag


def mission_quality(duration_s, vp_norm, blur_ratio, coverage, gps_continuity):
    video_ok = min(1.0, duration_s / 2.0)
    mq = 100.0 * (
        0.30 * video_ok
        + 0.30 * vp_norm
        + 0.10 * (1.0 - blur_ratio)
        + 0.15 * coverage
        + 0.15 * gps_continuity
    )
    return round(max(0.0, min(100.0, mq)), 1)
