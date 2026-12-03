"""Extract unsorted waveform marks and validate the clock for the V1 C3PO pilot."""

from pathlib import Path

import h5py
import numpy as np

from data_loader import SAMPLE_RATE_HZ, _iter_trials, _session_layout
from laser_timing import CHANNEL_WAVELENGTH_NM, find_ns5, open_nsx

ANIMAL = "M150605_ICTP1"
SESSION = Path("/mnt/scratch") / ANIMAL
OUTPUT = Path("results/c3po_pilot")
WAVEFORM_BATCH = 100_000


def load_marks(layout: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep signed peak amplitudes in each channel group's stored order."""
    times, waveforms, groups = [], [], []
    with h5py.File(layout["kwik_path"]) as kwik, h5py.File(layout["kwx_path"]) as kwx:
        for shank, group in enumerate(sorted(kwik["channel_groups"], key=int)):
            root = f"channel_groups/{group}"
            samples = kwik[f"{root}/spikes/time_samples"][:].astype(np.int64)
            channels = np.array(sorted(map(int, kwik[f"{root}/channels"])))
            declared = np.asarray(kwik[root].attrs.get("channel_order", channels))
            snippets = kwx[f"{root}/waveforms_filtered"]
            if snippets.shape != (samples.size, 20, channels.size):
                raise ValueError(f"Timestamp and waveform rows disagree in group {group}")
            if not np.array_equal(np.sort(declared), channels):
                raise ValueError(f"Invalid channel list in group {group}")
            amplitudes = np.empty((samples.size, channels.size), dtype=np.float32)
            for start in range(0, samples.size, WAVEFORM_BATCH):
                window = snippets[start:start + WAVEFORM_BATCH].astype(np.float32)
                peak = np.argmax(np.abs(window), axis=1, keepdims=True)
                amplitudes[start:start + len(window)] = np.take_along_axis(window, peak, axis=1)[:, 0]
            times.append(samples)
            waveforms.append(amplitudes)
            groups.append(np.full(samples.size, shank, dtype=np.int8))
            print(f"Group {group}, channels {declared.tolist()}, {samples.size:,} events", flush=True)

    samples = np.concatenate(times)
    # Break same-sample ties without favoring any channel group. Upstream training
    # requires positive inter-event intervals, so retain one random mark per tie.
    order = np.lexsort((np.random.default_rng(0).random(samples.size), samples))
    first = np.r_[True, np.diff(samples[order]) > 0]
    retained = order[first]
    print(f"Retained {len(retained):,}; removed {(~first).sum():,} same-sample events", flush=True)
    return samples[retained], np.concatenate(waveforms)[retained], np.concatenate(groups)[retained]


def load_trials(layout: dict) -> dict[str, np.ndarray]:
    """Reuse the validated trial table and verify its sample clock against raw TTLs."""
    cache = Path("results") / f"trial_counts_b30_{ANIMAL}_s1.npz"
    if cache.exists():
        with np.load(cache) as table:
            condition = table["cond_idx"]
            trials = {key: table[key] for key in ("exp_num", "trial_in_exp", "onset_sample")}
            for key in ("exp_type", "onset_ipi_ms", "dur1_ms", "dur2_ms", "contrast"):
                trials[key] = table[f"cond_{key}"][condition]
    else:
        rows = []
        for entry in _iter_trials(layout, SAMPLE_RATE_HZ // 2, 3 * SAMPLE_RATE_HZ // 2):
            if entry["complete"]:
                trial = entry["trial"]
                durations = np.atleast_1d(trial["dur_ms"])
                rows.append(dict(
                    exp_num=entry["exp_num"], trial_in_exp=entry["trial_in_exp"],
                    onset_sample=trial["onset_sample"], exp_type=trial["exp_type"],
                    onset_ipi_ms=trial["onset_ipi_ms"], dur1_ms=durations[0],
                    dur2_ms=durations[1] if len(durations) > 1 else np.nan,
                    contrast=trial["contrast"],
                ))
        trials = {key: np.asarray([row[key] for row in rows]) for key in rows[0]}
    absolute = np.empty_like(trials["onset_sample"])
    n_checked = 0
    for exp, start, end in layout["exps"]:
        rows = np.flatnonzero(trials["exp_num"] == exp)
        if not rows.size:
            continue
        raw, header = open_nsx(find_ns5(layout["session_dir"], exp, ANIMAL))
        if len(raw) != end - start or header["fs"] != SAMPLE_RATE_HZ:
            raise ValueError(f"NS5 and manifest disagree for experiment {exp}")
        cols = [i for i, channel in enumerate(header["channel_ids"]) if channel in CHANNEL_WAVELENGTH_NM]
        onsets = trials["onset_sample"][rows]
        absolute[rows] = onsets + start
        for onset in onsets[np.linspace(0, len(onsets) - 1, min(12, len(onsets)), dtype=int)]:
            edge = raw[onset - 1:onset + 1, cols] > 2000
            if not np.any(~edge[0] & edge[1]):
                raise ValueError(f"Cached onset {onset} is missing a TTL in experiment {exp}")
            n_checked += 1
    if not np.isin(trials["exp_num"], np.asarray(layout["exps"])[:, 0]).all():
        raise ValueError("Trial table contains experiments missing from the manifest")
    trials["onset"] = absolute
    print(f"Verified {n_checked} raw TTL rising edges; {len(absolute)} cached trials")
    return trials


def pulse_edges(trials: dict[str, np.ndarray]) -> np.ndarray:
    """Cached first onset plus protocol offsets already validated by the trial parser."""
    first = trials["onset"]
    paired = np.isfinite(trials["dur2_ms"])
    offsets = np.rint(trials["dur1_ms"] * SAMPLE_RATE_HZ / 1000).astype(int)
    second_offset = np.rint(trials["onset_ipi_ms"][paired] * SAMPLE_RATE_HZ / 1000).astype(int)
    second = first[paired] + second_offset
    second_width = np.rint(trials["dur2_ms"][paired] * SAMPLE_RATE_HZ / 1000).astype(int)
    return np.unique(np.concatenate((first, first + offsets, second, second + second_width)))


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    layout = _session_layout(SESSION, 1, ANIMAL, None)
    trials = load_trials(layout)
    edges = pulse_edges(trials)
    samples, marks, shank = load_marks(layout)
    event_peak = np.max(np.abs(marks), axis=1)
    high = samples[event_peak > np.quantile(event_peak, 0.99)]
    for radius in (15, 30, 60, 120):
        counts = np.diff(np.searchsorted(samples, np.stack((edges - radius, edges + radius)), side="left"), axis=0)
        tail = np.diff(np.searchsorted(high, np.stack((edges - radius, edges + radius)), side="left"), axis=0)
        print(f"Edges ±{radius / 30:g} ms: {counts.sum():,} events, {tail.sum():,} top-percentile peaks")
    path = OUTPUT / "events.npz"
    temporary = path.with_suffix(".tmp.npz")
    np.savez(temporary, samples=samples, marks=marks, shank=shank,
             exps=np.asarray(layout["exps"]), edges=edges,
             **{f"trial_{key}": val for key, val in trials.items()})
    temporary.replace(path)
    print(f"Saved {path}", flush=True)


if __name__ == "__main__":
    main()
