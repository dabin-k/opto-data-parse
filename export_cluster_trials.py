"""Export per-cluster spike-count trials for condition-held-out evaluation.

The b30 archives supply validated first-pulse onsets and nominal Protocol pulse
timing. The session manifest and KWIK files supply experiment offsets and spike
times. Each mouse gets an NPZ with six train/test arrays and its cluster IDs.
The shared manifest.json defines the six pulse-family codes and time grid.
Use --export-test-ground-truth to also save unmasked test responses for scoring.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path
import tempfile

import numpy as np
from scipy.io import loadmat

import data_loader as dl


ROOT = Path(__file__).resolve().parent
INITIAL_BINS = 10
SAMPLES_PER_MS = dl.SAMPLE_RATE_HZ / 1000
CONDITION_SPLITS = {
    "single_E": "train",
    "single_I": "train",
    "paired_EE": "train",
    "paired_EI": "test",
    "paired_IE": "train",
    "paired_II": "test",
}
CONDITION_CODES = {family: code for code, family in enumerate(CONDITION_SPLITS)}


@dataclass(frozen=True)
class Condition:
    family: str
    first_pop: str
    first_width_samples: int
    second_pop: str
    second_onset_samples: int
    second_width_samples: int

    def pulses(self) -> list[tuple[str, int, int]]:
        """Return population and start/stop samples relative to the first pulse."""
        pulses = [(self.first_pop, 0, self.first_width_samples)]
        if self.second_pop:
            start = self.second_onset_samples
            pulses.append((self.second_pop, start, start + self.second_width_samples))
        return pulses


@dataclass(frozen=True)
class Trial:
    onset: int
    condition: Condition


def _samples(ms: float) -> int:
    samples = ms * SAMPLES_PER_MS
    if not math.isfinite(samples) or not math.isclose(samples, round(samples), abs_tol=1e-6):
        raise ValueError(f"{ms} ms must be a multiple of the 30 kHz sample period")
    return round(samples)


def _read_trials(
    archive: Path, raw_dir: Path, pre: int, post: int
) -> tuple[str, Path, list[Trial]]:
    with np.load(archive) as data:
        animal = str(data["animal_id"].item())
        session = int(data["session"].item())
        session_dir = raw_dir / animal / str(session)
        kwik, _, manifest = dl._find_session_files(session_dir, animal, session)
        source = loadmat(manifest, squeeze_me=True, variable_names=("lims", "SELECTED_EXPERIMENTS"))
        lengths = np.atleast_1d(source["lims"]).astype(np.int64)
        edges = np.r_[0, np.cumsum(lengths)]
        spans = dict(zip(np.atleast_1d(source["SELECTED_EXPERIMENTS"]), zip(edges[:-1], edges[1:])))

        conditions = []
        for family, first, dur1, second, onset2, dur2 in zip(
            data["cond_exp_type"], data["cond_first_pop"], data["cond_dur1_ms"],
            data["cond_second_pop"], data["cond_onset_ipi_ms"], data["cond_dur2_ms"],
            strict=True,
        ):
            conditions.append(Condition(
                str(family), str(first), _samples(dur1), str(second),
                _samples(onset2) if second else 0, _samples(dur2) if second else 0,
            ))
        ends = np.array([c.pulses()[-1][2] for c in conditions])
        codes = data["cond_idx"]
        onsets = data["onset_sample"]
        experiments = data["exp_num"]
        laser_only = data["cond_contrast"][codes] == 0

        trials = []
        excluded = Counter()
        for i in np.flatnonzero(laser_only):
            exp = experiments[i]
            start, stop = spans[exp]
            onset = onsets[i]
            if not 0 <= onset < stop - start:
                raise ValueError(f"{archive.name}: invalid onset in experiment {exp}")
            lo, hi = onset - pre, onset + post
            if ends[codes[i]] > post:
                excluded["pulse ends outside window"] += 1
                continue
            if lo < 0 or hi > stop - start:
                excluded["crosses experiment boundary"] += 1
                continue
            # Include neighboring archived trials even if they also had a screen stimulus.
            if i > 0 and experiments[i - 1] == exp:
                previous_stop = onsets[i - 1] + max(post, ends[codes[i - 1]])
                if lo < previous_stop:
                    excluded["overlaps previous trial"] += 1
                    continue
            if i + 1 < len(onsets) and experiments[i + 1] == exp and hi > onsets[i + 1]:
                excluded["contains next trial's onset"] += 1
                continue
            trials.append(Trial(int(start + onset), conditions[codes[i]]))

    print(f"{animal}: {len(trials)} eligible trials, excluded {dict(excluded)}", flush=True)
    return animal, kwik, trials


def _export_mouse(
    destination: Path, animal: str, kwik: Path, trials: list[Trial],
    pre: int, bin_samples: int, n_bins: int, min_cluster_group: int,
    truth_dir: Path | None,
) -> tuple[int, int]:
    times, unit_ids, units = dl._load_kwik_spikes(kwik, min_cluster_group)
    if not units:
        raise ValueError(f"{animal}: no clusters meet the cluster group threshold")

    splits: dict[str, list[tuple[Trial, int]]] = {"train": [], "test": []}
    repeats: Counter[str] = Counter()
    for trial in trials:
        family = trial.condition.family
        splits[CONDITION_SPLITS[family]].append((trial, repeats[family]))
        repeats[family] += 1

    arrays = {
        "unit_ids": np.array([(u["channel_group"], u["cluster_id"]) for u in units]),
        "cluster_group": np.array([u["cluster_group"] for u in units]),
    }
    for split in ("train", "test"):
        rows = splits[split]
        is_test = split == "test"
        observed = INITIAL_BINS if is_test and truth_dir is None else n_bins
        split_trials = np.empty((len(rows), 2), dtype=np.int64)
        stimulus = np.zeros((len(rows), 2, n_bins), dtype=np.uint8)
        response = np.empty((len(rows), len(units), observed), dtype=np.uint16)

        for i, (trial, repeat) in enumerate(rows):
            split_trials[i] = CONDITION_CODES[trial.condition.family], repeat
            for pop, start, end in trial.condition.pulses():
                lo = (start + pre) // bin_samples
                hi = (end + pre + bin_samples - 1) // bin_samples
                stimulus[i, "EI".index(pop), lo:hi] = 1

            left = trial.onset - pre
            a, b = np.searchsorted(times, [left, left + observed * bin_samples])
            bins = (times[a:b] - left) // bin_samples
            flat = unit_ids[a:b].astype(np.int64) * observed + bins
            counts = np.bincount(flat, minlength=len(units) * observed)
            if counts.max() > np.iinfo(np.uint16).max:
                raise ValueError(f"{animal}: spike count exceeds uint16 at this bin size")
            response[i] = counts.reshape(len(units), observed)

        if is_test:
            if truth_dir is not None:
                np.savez_compressed(
                    truth_dir / f"{animal}_test_ground_truth.npz",
                    test_trials=split_trials,
                    test_stimulus=stimulus,
                    test_response=response,
                    unit_ids=arrays["unit_ids"],
                    cluster_group=arrays["cluster_group"],
                )
            masked = np.full((len(rows), len(units), n_bins), np.nan, dtype=np.float32)
            masked[:, :, :INITIAL_BINS] = response[:, :, :INITIAL_BINS]
            response = masked

        arrays[f"{split}_trials"] = split_trials
        arrays[f"{split}_stimulus"] = stimulus
        arrays[f"{split}_response"] = response

    np.savez_compressed(destination / f"{animal}.npz", **arrays)
    n_train, n_test = (len(arrays[f"{split}_trials"]) for split in ("train", "test"))
    print(f"{animal}: wrote {n_train} train, {n_test} test, {len(units)} clusters", flush=True)
    return n_train, n_test


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="New directory for the export")
    parser.add_argument("--raw-dir", type=Path, default=Path("/mnt/scratch"))
    parser.add_argument("--trial-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--mice", nargs="+", help="Mouse IDs to export (default: all b30 archives)")
    parser.add_argument("--start-ms", type=float, default=-150)
    parser.add_argument("--end-ms", type=float, default=400, help="Exclusive right edge")
    parser.add_argument("--bin-ms", type=float, default=1)
    parser.add_argument("--min-cluster-group", type=int, default=2, choices=range(4))
    parser.add_argument(
        "--export-test-ground-truth", action="store_true",
        help="Save full held-out spike counts in a separate test_ground_truth directory",
    )
    args = parser.parse_args()

    try:
        pre, post, bin_samples = map(_samples, (-args.start_ms, args.end_ms, args.bin_ms))
    except ValueError as exc:
        parser.error(str(exc))
    if pre < 0 or post <= 0 or bin_samples <= 0 or pre % bin_samples or post % bin_samples:
        parser.error("start <= 0 < end, and both must lie on bin edges relative to zero")
    n_bins = (pre + post) // bin_samples
    if n_bins <= INITIAL_BINS:
        parser.error(f"the window must contain more than {INITIAL_BINS} bins")
    if args.output_dir.exists():
        parser.error(f"output directory already exists: {args.output_dir}")

    archives = sorted(args.trial_dir.glob("trial_counts_b30_*_s1.npz"))
    if args.mice:
        available = {path.name.removeprefix("trial_counts_b30_").removesuffix("_s1.npz"):
                     path for path in archives}
        missing = set(args.mice) - available.keys()
        if missing:
            parser.error(f"missing b30 trial archive for {', '.join(sorted(missing))}")
        archives = [available[mouse] for mouse in sorted(set(args.mice))]
    if not archives:
        parser.error(f"no b30 session-1 trial archives in {args.trial_dir}")

    mice = [_read_trials(path, args.raw_dir, pre, post) for path in archives]
    for animal, _, trials in mice:
        families = {trial.condition.family for trial in trials}
        if unknown := families - CONDITION_SPLITS.keys():
            parser.error(f"{animal}: unknown experiment conditions {sorted(unknown)}")
        if {CONDITION_SPLITS[family] for family in families} != {"train", "test"}:
            parser.error(f"{animal}: the configured window must leave both train and test trials")

    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output_dir.parent) as work_dir:
        destination = Path(work_dir) / "export"
        destination.mkdir()
        truth_dir = destination / "test_ground_truth" if args.export_test_ground_truth else None
        if truth_dir is not None:
            truth_dir.mkdir()
        mouse_counts = {}
        for animal, kwik, trials in mice:
            n_train, n_test = _export_mouse(
                destination, animal, kwik, trials, pre, bin_samples, n_bins,
                args.min_cluster_group, truth_dir,
            )
            mouse_counts[animal] = {"train_trials": n_train, "test_trials": n_test}

        manifest = {
            "sampling_freq_hz": dl.SAMPLE_RATE_HZ,
            "start_sample": -pre,
            "end_sample_exclusive": post,
            "bin_samples": bin_samples,
            "n_bins": n_bins,
            "initial_test_bins": INITIAL_BINS,
            "stimulus_rows": ["E", "I"],
            "stimulus_timing": "Protocol durations and intervals; first onset from measured TTL",
            "response_units": "spikes per bin",
            "unit_id_columns": ["channel_group", "cluster_id"],
            "trial_columns": ["condition_code", "repeat_index_zero_based"],
            "min_cluster_group": args.min_cluster_group,
            "conditions": [
                {"code": CONDITION_CODES[family], "family": family, "split": split}
                for family, split in CONDITION_SPLITS.items()
            ],
            "mice": mouse_counts,
        }
        (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        if truth_dir is not None:
            truth_manifest = {
                **manifest,
                "conditions": [entry for entry in manifest["conditions"] if entry["split"] == "test"],
                "mice": {animal: {"test_trials": counts["test_trials"]}
                         for animal, counts in mouse_counts.items()},
                "response_masked": False,
            }
            del truth_manifest["initial_test_bins"]
            (truth_dir / "test_ground_truth_manifest.json").write_text(
                json.dumps(truth_manifest, indent=2) + "\n"
            )
        destination.rename(args.output_dir)
    print(f"Exported {len(mice)} mice to {args.output_dir}")


if __name__ == "__main__":
    main()

