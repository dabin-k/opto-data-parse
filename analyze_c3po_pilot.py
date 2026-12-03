"""Estimate trajectory dimension and laser-aligned effects on held-out trials."""

from argparse import ArgumentParser
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from extract_c3po_events import OUTPUT, SAMPLE_RATE_HZ

TIME_MS = np.arange(-150, 301, 2)
BEFORE = (TIME_MS >= -120) & (TIME_MS <= -20)
AFTER = (TIME_MS >= 20) & (TIME_MS <= 200)
GRID = np.rint(TIME_MS * SAMPLE_RATE_HZ / 1000).astype(int)
PLACEBO_SHIFT = SAMPLE_RATE_HZ // 2


def aligned_trials(filename, events):
    """Use causal last-event interpolation on matched laser and pre-trial windows."""
    with np.load(filename) as data:
        samples, contexts, blocks = data["samples"], data["c"], data["block"]
    candidate_trials = np.flatnonzero(events["trial_contrast"] == 0)
    candidate_onsets = events["trial_onset"][candidate_trials]
    result = {"trial": [], "laser": [], "control": [], "cluster": []}
    first = 0
    for exp, lo, hi, count in blocks:
        s = samples[first:first + count]
        c = contexts[first:first + count]
        first += count
        in_block = (
            (events["trial_exp_num"][candidate_trials] == exp)
            & (candidate_onsets - PLACEBO_SHIFT + GRID[0] >= s[0])
            & (candidate_onsets + GRID[-1] < hi)
        )
        rows = candidate_trials[in_block]
        onset = events["trial_onset"][rows]
        edges = events["edges"]
        pre_start = onset - PLACEBO_SHIFT + GRID[0]
        pre_end = onset + GRID[0]
        clean = np.searchsorted(edges, pre_end) == np.searchsorted(edges, pre_start)
        rows, onset = rows[clean], onset[clean]
        if not len(rows):
            continue
        for label, targets in (("laser", onset), ("control", onset - PLACEBO_SHIFT)):
            idx = np.searchsorted(s, targets[:, None] + GRID, side="right") - 1
            result[label].append(c[idx])
        result["trial"].append(rows)
        # Resample contiguous roughly 20-second groups within experiments.
        result["cluster"].append(np.column_stack((np.full(len(rows), exp),
                                                  (onset - lo) // (20 * SAMPLE_RATE_HZ))))
    if not result["trial"]:
        raise ValueError(f"No complete matched laser trials in {filename}")
    return {key: np.concatenate(value) for key, value in result.items()}


def fit_basis(validation):
    baseline = validation["laser"][:, BEFORE].reshape(-1, validation["laser"].shape[-1])
    mean = baseline.mean(axis=0)
    eigenvalues, vectors = np.linalg.eigh(np.cov(baseline.T))
    return mean, eigenvalues[::-1], vectors[:, ::-1]


def resample(clusters, n=500):
    _, inverse = np.unique(clusters, axis=0, return_inverse=True)
    count = inverse.max() + 1
    tally = np.random.default_rng(0).multinomial(count, np.full(count, 1 / count), size=n)
    return np.vstack((np.ones((1, len(inverse))), tally[:, inverse]))


def rank(traces, weights):
    """Participation ratio of the pooled time-sampled covariance."""
    dim = traces.shape[-1]
    mean1 = traces.mean(axis=1)
    mean2 = np.einsum("nki,nkj->nij", traces, traces) / traces.shape[1]
    weights = weights / weights.sum(axis=1, keepdims=True)
    mu = weights @ mean1
    cov = (weights @ mean2.reshape(len(mean2), -1)).reshape(-1, dim, dim)
    cov -= mu[:, :, None] * mu[:, None, :]
    eigenvalues = np.linalg.eigvalsh(cov).clip(min=0)
    return eigenvalues.sum(axis=1)**2 / (eigenvalues**2).sum(axis=1)


def interval(values):
    return [float(values[0]), *np.quantile(values[1:], [0.025, 0.975]).tolist()]


def analyze(trials, events, basis):
    t = trials["trial"]
    weights = resample(trials["cluster"])
    mean, eigenvalues, vectors = basis
    shift = {}
    for label in ("laser", "control"):
        traces = (trials[label] - mean) @ vectors
        shift[label] = traces - traces[:, BEFORE].mean(axis=1, keepdims=True)
    # Normalize displacement by the RMS spread of validation baseline contexts.
    scale = np.sqrt(eigenvalues.sum())
    distance = {key: np.linalg.norm(track, axis=-1) / scale for key, track in shift.items()}
    delta = distance["laser"] - distance["control"]
    size = delta[:, AFTER].mean(axis=1)
    duration = events["trial_onset_ipi_ms"][t]
    family = events["trial_exp_type"][t]
    paired = duration > 0
    split_ipi = float(np.median(duration[paired])) if paired.any() else 0
    groups = {"all": np.ones(len(t), dtype=bool)}
    groups.update({str(key): family == key for key in np.unique(family)})
    groups["paired_short"] = paired & (duration <= split_ipi)
    groups["paired_long"] = paired & (duration > split_ipi)
    stats = {}
    for label, keep in groups.items():
        if keep.sum() < 5:
            continue
        w = weights[:, keep]
        valid = w.sum(axis=1) > 0
        effect = (w[valid] @ size[keep]) / w[valid].sum(axis=1)
        average = delta[keep].mean(axis=0)
        peak = np.flatnonzero(AFTER)[np.argmax(average[AFTER])]
        recovery = np.flatnonzero((np.arange(len(TIME_MS)) > peak) & (average <= average[peak] / 2))
        direction = (shift["laser"][keep][:, AFTER] - shift["control"][keep][:, AFTER]).mean(axis=(0, 1))
        stats[label] = {
            "trials": int(keep.sum()), "trial_blocks": len(np.unique(trials["cluster"][keep], axis=0)),
            "excess_displacement": interval(effect), "peak_ms": int(TIME_MS[peak]),
            "half_peak_recovery_ms": int(TIME_MS[recovery[0]]) if len(recovery) and average[peak] > 0 else None,
            "mean_response_direction": direction.tolist(),
        }
    stats["effective_rank"] = {
        "baseline": interval(rank(trials["laser"][:, BEFORE], weights)),
        "laser_response": interval(rank(trials["laser"][:, AFTER], weights)),
        "matched_control": interval(rank(trials["control"][:, AFTER], weights)),
    }
    stats["split_ipi_ms"] = split_ipi
    return stats, shift, delta, family


def plot(directory, primary, sensitivity):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), layout="constrained")
    _, shifts, delta, family = primary
    _, _, masked_delta, masked_family = sensitivity
    for label in np.unique(family):
        keep = family == label
        if keep.sum() < 5:
            continue
        trace = shifts["laser"][keep].mean(axis=0)
        color = axes[0].plot(trace[:, 0], trace[:, 1], label=f"{label} ({sum(keep)})")[0].get_color()
        axes[0].scatter(*trace[TIME_MS == 0, :2].T, color=color, s=18)
        axes[1].plot(TIME_MS, delta[keep].mean(axis=0), color=color)
        masked_keep = masked_family == label
        if masked_keep.any():
            axes[2].plot(TIME_MS, masked_delta[masked_keep].mean(axis=0), color=color)
    axes[0].legend(fontsize=8)
    axes[0].set(xlabel="Context PC 1", ylabel="Context PC 2", title="Laser-aligned trajectories")
    for ax, mask in zip(axes[1:], (2, 4)):
        ax.axvline(0, color="0.7", linewidth=1)
        ax.axhline(0, color="0.7", linewidth=1)
        ax.set(xlabel="Time from first pulse (ms)", title=f"Laser − control, ±{mask} ms edge mask")
    axes[1].set_ylabel("Excess displacement (baseline RMS)")
    fig.savefig(directory / "trajectories.png", dpi=160)
    plt.close(fig)


def main(root: Path):
    with np.load(OUTPUT / "events.npz") as saved:
        events = {key: saved[key] for key in saved.files if key.startswith("trial_")}
        events["edges"] = saved["edges"]
    reports = []
    for metrics in sorted(root.glob("*/metrics.json")):
        directory = metrics.parent
        validation = aligned_trials(directory / "validation_contexts.npz", events)
        basis = fit_basis(validation)
        testing = aligned_trials(directory / "test_contexts.npz", events)
        sensitivity = aligned_trials(directory / "test_wider_mask_contexts.npz", events)
        primary = analyze(testing, events, basis)
        wider = analyze(sensitivity, events, basis)
        plot(directory, primary, wider)
        np.savez_compressed(
            directory / "trial_trajectories.npz", time_ms=TIME_MS,
            trial_row=testing["trial"], exp=events["trial_exp_num"][testing["trial"]],
            onset_sample=events["trial_onset"][testing["trial"]],
            pulse_family=primary[3], laser_pc=primary[1]["laser"],
            matched_control_pc=primary[1]["control"],
            validation_pc_basis=basis[2], validation_baseline_variance=basis[1],
        )
        report = json.loads(metrics.read_text())
        report.update(trajectory=primary[0], trajectory_wider_mask=wider[0])
        reports.append(report)
    if not reports:
        raise FileNotFoundError(f"No completed models under {root}")
    (root / "trajectory_summary.json").write_text(json.dumps(reports, indent=2) + "\n")
    for report in reports:
        stats = report["trajectory"]
        print(f"d={report['width']}, seed={report['seed']}: test NLL {report['test']['nll']:.4f}, "
              f"rank {stats['effective_rank']}, "
              f"excess displacement {stats['all']['excess_displacement']}", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=OUTPUT / "fits")
    main(parser.parse_args().models)
