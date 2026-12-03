"""
pupil.py — pupil size from the raw eye-camera videos, on the Blackrock clock.

Data flow
---------
`<exp>/1_<exp>_<animal>_eye.mj2` is a Motion-JPEG-2000 file (640x480, ~30 fps,
no ffmpeg/OpenCV needed): each sample in the ISO-BMFF `stco`/`stsz` tables is a
`jp2c` box wrapping one JPEG 2000 codestream, which Pillow decodes (~25 ms).
No processed pupil trace exists in the dataset.

Pupil: the camera is not IR bright-pupil; the pupil is a darker disc inside a
dark iris (M150303: pupil pixels ~12-20, iris mode ~30).  Per frame, within a
fixed eye ROI: Gaussian smoothing, threshold at a fraction of the iris mode,
keep the dark component holding the darkest pixel, if it is round and off the
ROI border.  Area (px) -> equivalent diameter.  NaN otherwise (e.g. blinks).

Timing: frame k <-> k-th Timeline eye-camera strobe; Timeline -> ns5 samples by
the photodiode fit in `visual_stimuli.timeline_to_ns5`.

Results are cached per (animal, session, exp, frame range) because decoding is
the slow part (a few minutes per 10k frames).
"""
from __future__ import annotations

import io
import struct
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as ndi

import data_loader as dl
import visual_stimuli as vs

# Eye ROI (row0, row1, col0, col1) in the 480x640 frame, chosen by eye per animal.
EYE_ROI = {"M150303_ICTP2": (40, 240, 90, 360)}
SMOOTH_SIGMA_PX = 2.0
THRESH_FRAC_OF_IRIS = 0.7
MIN_AREA_PX = 20
MIN_FILL = 0.6


def _mj2_index(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(offsets, sizes) of every frame sample, reading only the `moov` box."""
    with open(path, "rb") as f:
        f.seek(0, 2)
        end = f.tell()
        pos, moov = 0, None
        while pos < end:                         # top-level boxes; skip `mdat` by seeking
            f.seek(pos)
            size, typ = struct.unpack(">I4s", f.read(8))
            if size == 1:
                size = struct.unpack(">Q", f.read(8))[0]
            if typ == b"moov":
                f.seek(pos)
                moov = f.read(size)
                break
            pos += size
    if moov is None:
        raise ValueError(f"no moov box in {path}")
    i = moov.find(b"stsz")
    n = struct.unpack(">I", moov[i + 12:i + 16])[0]
    sizes = np.frombuffer(moov[i + 16:i + 16 + 4 * n], ">u4").astype(np.int64)
    i = moov.find(b"stco")
    if i < 0:
        i = moov.find(b"co64")
        offsets = np.frombuffer(moov[i + 12:i + 12 + 8 * n], ">u8").astype(np.int64)
    else:
        offsets = np.frombuffer(moov[i + 12:i + 12 + 4 * n], ">u4").astype(np.int64)
    return offsets, sizes


def read_frame(path: Path, offset: int, size: int) -> np.ndarray:
    with open(path, "rb") as f:
        f.seek(offset + 8)                       # skip the 8-byte `jp2c` box header
        return np.asarray(Image.open(io.BytesIO(f.read(size - 8))))


def measure_pupil(frame: np.ndarray, roi) -> tuple[float, float, float]:
    """(area_px, centre_row, centre_col) of the pupil in one frame, NaN if not found."""
    r0, r1, c0, c1 = roi
    img = ndi.gaussian_filter(frame[r0:r1, c0:c1].astype(np.float32), SMOOTH_SIGMA_PX)
    hist, edges = np.histogram(img, bins=np.arange(10, 80))
    iris = edges[np.argmax(hist)]
    lab, _ = ndi.label(img < THRESH_FRAC_OF_IRIS * iris)
    # The pupil holds the darkest pixel (min ~11-12 vs >=18.7 for the eye-corner
    # shadow, which is larger, so "largest component" picks the wrong blob).
    best = lab.flat[int(np.argmin(img))]
    if best == 0:
        return np.nan, np.nan, np.nan
    m = lab == best
    ys, xs = np.nonzero(m)
    span = max(np.ptp(ys), np.ptp(xs)) + 1
    touches_border = m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()
    # Pupil fills ~0.9 of its bounding circle; shadows/blinks ~0.3.
    if m.sum() < MIN_AREA_PX or touches_border or m.sum() / (np.pi * (span / 2) ** 2) < MIN_FILL:
        return np.nan, np.nan, np.nan
    return float(m.sum()), ys.mean() + r0, xs.mean() + c0


def _measure_chunk(args):
    path, offsets, sizes, roi = args
    return [measure_pupil(read_frame(path, o, s), roi) for o, s in zip(offsets, sizes)]


def pupil_trace(session_dir: Path, exp_num: int, animal_id: str,
                n_frames: int | None = None, workers: int = 8) -> dict:
    """
    Pupil for the first `n_frames` frames of one experiment (all if None):
    `t_local_s` (experiment-local ns5 seconds), `area_px`, `diameter_px`, `centre`.
    """
    session_dir = Path(session_dir)
    path = session_dir / str(exp_num) / f"1_{exp_num}_{animal_id}_eye.mj2"
    offsets, sizes = _mj2_index(path)
    n = len(offsets) if n_frames is None else min(n_frames, len(offsets))
    session = int(session_dir.name)
    cache = dl.CACHE_DIR / f"pupil_{animal_id}_s{session}_exp{exp_num}_f0-{n}.npz"
    if cache.exists():
        res = dict(np.load(cache))
    else:
        roi = EYE_ROI[animal_id]
        chunks = np.array_split(np.arange(n), max(1, workers * 4))
        with ProcessPoolExecutor(workers) as ex:
            out = ex.map(_measure_chunk, [(path, offsets[c], sizes[c], roi) for c in chunks])
        vals = np.array([v for chunk in out for v in chunk])
        res = dict(area_px=vals[:, 0], centre=vals[:, 1:])
        np.savez(cache, **res)
    strobes = vs.eye_strobe_times(session_dir, exp_num, animal_id)
    if len(strobes) < n:
        raise ValueError(f"exp {exp_num}: {len(strobes)} strobes < {n} frames")
    slope, intercept, _ = vs.timeline_to_ns5(session_dir, exp_num, animal_id)
    res["t_local_s"] = (slope * strobes[:n] + intercept) / vs.SAMPLE_RATE_HZ
    res["diameter_px"] = 2 * np.sqrt(res["area_px"] / np.pi)
    return res
