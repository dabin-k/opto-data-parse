"""
visual_stimuli.py — visual-stimulus timing and identity, on the Blackrock clock.

Data flow
---------
The screen photodiode is recorded twice: on `.ns5` analog id 129 (Blackrock
clock, same as the spikes) and on the Timeline DAQ `photoDiode` input.  For
M150303_ICTP2 exps 1-3 the ns5 trace is AC-coupled-looking steps (up at
stimulus on, down at off), so on/offsets come from large steps in a smoothed
trace.  Timeline's mpep UDP `StimStart` messages give *which* stimulus each
photodiode period is (their order matches `Protocol.seqnums` exactly), but
their times are a separate clock with ~60-75 ms jitter, so they are only used
for labels.  Protocol parameters turn a stimulus number into a label.

The photodiode watches a sync square that the stimulus program turns on for
every trial, so a photodiode period means "a trial is running", not "something
is on screen": it is identical for exp 2's contrast-0 blanks and its gratings,
and it also fires in laser-only protocols (`stim2Pulses2Waves`,
`stimRegPulsesWave`), which have no visual parameters at all.

`timeline_to_ns5` maps any Timeline time (e.g. eye-camera strobes) onto the
experiment's ns5 samples by a linear fit between the two photodiode records.

Checked on M150303_ICTP2 exps 1-2 only (45 / 140 periods, durations 1.000 s);
`laser_timing.py` describes id 129 as a Timeline sync ramp for M150605's laser
experiments, so which signal id 129 carries is per animal/experiment.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
from scipy.ndimage import uniform_filter1d

import data_loader as dl
import laser_timing

PHOTODIODE_ID = 129
SAMPLE_RATE_HZ = laser_timing.SAMPLE_RATE_HZ


def _load(path: Path, key: str):
    return scipy.io.loadmat(path, squeeze_me=True, struct_as_record=False)[key]


def _exp_dir(session_dir: Path, exp_num: int) -> Path:
    return Path(session_dir) / str(exp_num)


def _timeline(session_dir: Path, exp_num: int, animal_id: str):
    return _load(_exp_dir(session_dir, exp_num) / f"1_{exp_num}_{animal_id}_Timeline.mat", "Timeline")


def _timeline_input(tl, name: str) -> np.ndarray:
    names = [x.name for x in np.atleast_1d(tl.hw.inputs)]
    return tl.rawDAQData[:, names.index(name)]


def photodiode_edges(ns5_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(on, off) sample indices of photodiode steps in one experiment's ns5."""
    data, hdr = laser_timing.open_nsx(ns5_path)
    col = list(hdr["channel_ids"]).index(PHOTODIODE_ID)
    # 20 ms boxcar removes the screen-refresh ripple; a step is then the mean
    # 5 ms later minus the mean now.  Threshold relative to the largest steps so
    # it adapts to the slow AC-coupling decay of step size.
    x = uniform_filter1d(np.asarray(data[:, col], dtype=np.float32), 600)
    lag = 150
    step = np.r_[np.zeros(lag, np.float32), x[lag:] - x[:-lag]]
    thr = 0.4 * np.percentile(np.abs(step), 99.99)

    def _peaks(s):
        idx = np.flatnonzero(s > thr)
        if not idx.size:
            return idx
        starts = idx[np.r_[True, np.diff(idx) > 3000]]   # one edge per 100 ms
        return np.array([i + int(np.argmax(s[i:i + 3000])) for i in starts])

    return _peaks(step), _peaks(-step)


def _udp_stim_starts(tl) -> tuple[np.ndarray, np.ndarray]:
    n = int(tl.mpepUDPCount)
    times, stims = [], []
    for t, ev in zip(tl.mpepUDPTimes[:n], tl.mpepUDPEvents[:n]):
        parts = ev.split()
        if parts[0] == "StimStart":
            times.append(float(t))
            stims.append(int(parts[5]))     # StimStart animal series exp repeat STIM dur
    return np.array(times), np.array(stims)


LASER_ONLY_XFILES = ("stim2Pulses2Waves", "stimRegPulsesWave")


def _laser_label(p: dict, wl_to_pop: dict[int, str]) -> str:
    """Laser condition of one laser-only Protocol stimulus, e.g. 'E 1 ms', 'EI 2+2 ms +12'."""
    if p["Vamp"] == 0:
        return "no laser"
    dur = p["durT"] / 10
    if "f" in p:                                    # stimRegPulsesWave: one-laser train
        return f"{wl_to_pop.get(445, '?')} {p['f']/10:g} Hz train {dur:g} ms"
    w1, w2 = dl._PULSE_TYPE_WAVELENGTHS[int(p["pulseType"])]
    pops = wl_to_pop.get(w1, "?") + (wl_to_pop.get(w2, "?") if p["intT"] else "")
    return f"{pops} {dur:g} ms" + (f" +{p['intT']}" if p["intT"] else "")


def _stim_label(protocol, stim: int, wl_to_pop: dict[int, str]) -> str:
    p = dict(zip(protocol.parnames, np.atleast_2d(protocol.pars)[:, stim - 1]))
    xfile = str(protocol.xfile)
    if xfile.startswith("oglTwoGratings"):
        return f"strip x{p['x1']/10:g} y{p['y1']/10:g} ori{p['ori1']}"
    if xfile.startswith("oglOneGrating"):
        return "blank" if p["c1"] == 0 else f"drift {p['ori1']}°"
    if xfile.startswith("stim2PulsesRandNoise"):
        return "blank" if p["c"] == 0 else f"noise s{p['seedw']}"
    if xfile.startswith(LASER_ONLY_XFILES):
        # No visual parameters; the photodiode sync square still turns on every trial.
        return f"no visual · {_laser_label(p, wl_to_pop)}"
    return f"stim {stim}"


def _match_udp_to_photodiode(tl, stims: np.ndarray, udp_t: np.ndarray, n_on: int) -> np.ndarray:
    """
    Stimulus number of each photodiode period when UDP and photodiode counts
    differ (M150303 exp 13: 40 StimStart, 39 photodiode periods).  Each Timeline
    photodiode onset gets the latest StimStart before it; both are on the
    Timeline clock, so the lag is just render latency.
    """
    pd = _timeline_input(tl, "photoDiode")
    thr = (pd.min() + pd.max()) / 2
    tl_on = tl.rawDAQTimestamps[1:][(pd[1:] > thr) & (pd[:-1] <= thr)]
    if len(tl_on) != n_on:
        raise ValueError(f"{len(tl_on)} Timeline vs {n_on} ns5 photodiode onsets")
    k = np.searchsorted(udp_t, tl_on) - 1
    lag = tl_on - udp_t[k]
    if (k < 0).any() or len(np.unique(k)) != len(k) or lag.max() > 1.0:
        raise ValueError(f"ambiguous UDP->photodiode match (lags {lag.min():.2f}-{lag.max():.2f} s)")
    return stims[k]


def visual_stimuli(session_dir: Path, exp_num: int, animal_id: str) -> dict:
    """
    Every photodiode period in one experiment: `on`/`off` (experiment-local ns5
    samples), `stim` (Protocol stimulus number), `label`, `visual` (False for
    laser-only protocols), `xfile`.  Labels follow UDP order when the counts
    agree, else are matched by Timeline time (`n_udp_unmatched` says how many
    StimStart messages had no photodiode period).
    """
    exp_dir = _exp_dir(session_dir, exp_num)
    on, off = photodiode_edges(laser_timing.find_ns5(Path(session_dir), exp_num, animal_id))
    if len(on) != len(off):
        raise ValueError(f"exp {exp_num}: {len(on)} on vs {len(off)} off photodiode edges")
    tl = _timeline(session_dir, exp_num, animal_id)
    udp_t, stims = _udp_stim_starts(tl)
    n_udp = len(stims)
    if len(stims) != len(on):
        stims = _match_udp_to_photodiode(tl, stims, udp_t, len(on))
    protocol = _load(exp_dir / "Protocol.mat", "Protocol")
    xfile = str(protocol.xfile)
    wl_to_pop = dl._wavelength_to_pop(animal_id)
    return dict(on=on, off=off, stim=stims,
                label=[_stim_label(protocol, s, wl_to_pop) for s in stims],
                visual=not xfile.startswith(LASER_ONLY_XFILES),
                xfile=xfile, n_udp_unmatched=n_udp - len(stims))


def timeline_to_ns5(session_dir: Path, exp_num: int, animal_id: str) -> tuple[float, float, float]:
    """
    (slope, intercept, max_residual_ms) with ns5_sample = slope * timeline_s + intercept,
    fitted on matching photodiode onsets in both recordings.
    """
    tl = _timeline(session_dir, exp_num, animal_id)
    pd = _timeline_input(tl, "photoDiode")
    thr = (pd.min() + pd.max()) / 2
    tl_on = tl.rawDAQTimestamps[1:][(pd[1:] > thr) & (pd[:-1] <= thr)]
    on, _ = photodiode_edges(laser_timing.find_ns5(Path(session_dir), exp_num, animal_id))
    if len(tl_on) != len(on):
        raise ValueError(f"exp {exp_num}: {len(tl_on)} Timeline vs {len(on)} ns5 photodiode onsets")
    slope, intercept = np.polyfit(tl_on, on, 1)
    resid_ms = np.abs(on - (slope * tl_on + intercept)).max() / SAMPLE_RATE_HZ * 1000
    return float(slope), float(intercept), float(resid_ms)


def eye_strobe_times(session_dir: Path, exp_num: int, animal_id: str) -> np.ndarray:
    """Timeline times (s) of eye-camera exposure strobes, one per saved frame
    (counts match in M150303 exps 1-2; exp 3 has 9 extra strobes, which fall
    after frame 2669 — frame k <-> strobe k is checked only up to there)."""
    tl = _timeline(session_dir, exp_num, animal_id)
    s = _timeline_input(tl, "eyeCameraStrobe")
    return tl.rawDAQTimestamps[1:][(s[1:] > 2.5) & (s[:-1] <= 2.5)]
