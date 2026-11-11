"""Audit per-spike E/I labels within sorted units; does not change population data.

Run with /home/dabin/miniconda3/bin/python plot_unit_ei_fractions.py.
Percentages use ALL spikes of each eligible cluster in the session, including
QC failures and spikes outside both boxes. Cluster eligibility exactly matches
_load_population_spikes (group >= MIN_CLUSTER_GROUP, including unsorted group 3).
Only existing kNN/wide caches are read: no raw-voltage extraction or kNN build.
"""
from pathlib import Path
import csv

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import argparse

import data_loader as dl

SESSION = 1
MIN_CLUSTER_GROUP = 2
OUT_DIR = Path(__file__).parent / "results" / "unit_ei_fractions"


def compute_unit_fractions(animal_id, session=SESSION):
    """Return unit rows, validating pooled labels against the population cache."""
    kwik, kwx, _ = dl._find_session_files(
        Path("/mnt/scratch") / animal_id / str(session), animal_id, session)
    box_e, box_i = dl._resolve_boxes(animal_id, None, None)
    ei_key = dl._ei_cache_key(kwx.stem, MIN_CLUSTER_GROUP, box_e, box_i)
    rows, retained_times, retained_labels = [], [], []
    with h5py.File(kwik, "r") as fk, h5py.File(kwx, "r") as fx:
        for cg in sorted(fk["channel_groups"].keys()):
            root = f"channel_groups/{cg}"
            clusters = fk[f"{root}/spikes/clusters/main"][()]
            times = fk[f"{root}/spikes/time_samples"][()]
            meta = fk[f"{root}/clusters/main"]
            groups = {int(k): int(meta[k].attrs.get("cluster_group", 3)) for k in meta}
            mask = np.array([groups.get(int(c), 3) >= MIN_CLUSTER_GROUP for c in clusters])
            cls, times = clusters[mask], times[mask]
            if not len(times):
                continue
            key = f"{kwx.stem}_cg{cg}_mcg{MIN_CLUSTER_GROUP}"
            knn_path = dl.CACHE_DIR / f"knn_{key}_k{dl.KNN_K}.npz"
            wide_path = dl.CACHE_DIR / f"wide_{key}_pre{dl.WIDE_PRE}post{dl.WIDE_POST}.npy"
            print(f"channel group {cg}: {len(times):,} spikes", flush=True)
            # Load caches directly so a missing cache cannot start an expensive rebuild.
            with np.load(knn_path) as knn:
                nbr_idx, nbr_dist = knn["nbr_idx"], knn["nbr_dist"]
            wide = np.load(wide_path, mmap_mode="r")
            assert len(wide) == len(times) == len(nbr_idx)
            smoothed = dl._baseline_subtract(
                dl._clusterless_smooth_waveforms(wide, nbr_idx, nbr_dist))
            filt = fx[f"{root}/waveforms_filtered"][()][mask]
            qc = dl._waveform_qc(dl._baseline_subtract(filt.astype(np.float32)),
                                 smoothed[:, :20], nbr_dist)
            labels = dl._classify_ei_boxes(dl._spike_features(smoothed), box_e, box_i)
            keep = qc & (labels != -1)
            retained_times.append(times[keep].astype(np.int64))
            retained_labels.append(labels[keep])
            for cid in np.unique(cls):
                unit = cls == cid
                total = int(unit.sum())
                ne = int(np.count_nonzero(unit & qc & (labels == 0)))
                ni = int(np.count_nonzero(unit & qc & (labels == 1)))
                nq = int(np.count_nonzero(unit & ~qc))
                outside = int(np.count_nonzero(unit & qc & (labels == -1)))
                assert ne + ni + nq + outside == total
                rows.append(dict(
                    animal_id=animal_id, session=session, channel_group=int(cg),
                    cluster_id=int(cid), cluster_group=groups.get(int(cid), 3),
                    n_total=total, n_E=ne, n_I=ni, n_qc_failed=nq,
                    n_outside_boxes=outside, E_pct=100 * ne / total,
                    I_pct=100 * ni / total, classified_pct=100 * (ne + ni) / total,
                    E_pct_of_classified=100 * ne / (ne + ni) if ne + ni else np.nan,
                    I_pct_of_classified=100 * ni / (ne + ni) if ne + ni else np.nan,
                    ei_cache_key=ei_key))
            del smoothed, filt, wide, nbr_idx, nbr_dist
    times = np.concatenate(retained_times)
    labels = np.concatenate(retained_labels)
    order = np.argsort(times, kind="stable")
    cache_path = dl.CACHE_DIR / f"{ei_key}.npz"
    if cache_path.exists():
        with np.load(cache_path) as cached:
            np.testing.assert_array_equal(times[order], cached["time_samples"])
            np.testing.assert_array_equal(labels[order], cached["ei_labels"])
        print("Verified: reconstructed spike times and labels exactly match population cache.", flush=True)
    else:
        print("No matching population cache: cache-equivalence check unavailable.", flush=True)
    return rows


def plot_unit_fractions(rows, out_dir=OUT_DIR):
    """One point per (channel group, cluster); percentages are not trial averages."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    animal = rows[0]["animal_id"]
    stem = out_dir / f"unit_ei_fractions_{animal}_s{rows[0]['session']}"
    with stem.with_suffix(".csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(8, 7), layout="constrained")
    ax.plot([0, 100], [100, 0], color="0.7", ls="--", lw=1,
            label="100% of spikes classified")
    colors = {2: "#2878b5", 3: "#e68a2e"}
    for group in sorted({r["cluster_group"] for r in rows}):
        rr = [r for r in rows if r["cluster_group"] == group]
        name = {0: "noise", 1: "MUA", 2: "good", 3: "unsorted"}.get(group, str(group))
        ax.scatter([r["E_pct"] for r in rr], [r["I_pct"] for r in rr],
                   s=35, alpha=.65, color=colors.get(group), edgecolors="none",
                   label=f"{name} clusters (n={len(rr)})")
    ax.set(xlim=(-2, 102), ylim=(-2, 102), aspect="equal",
           xlabel="Putative E spikes / all spikes in unit (%)",
           ylabel="Putative I spikes / all spikes in unit (%)",
           title=f"{animal}, session {rows[0]['session']} | {len(rows)} clusters")
    ax.grid(alpha=.15)
    ax.legend(loc="upper right", fontsize=9)
    fig.suptitle("Within-unit consistency of the current spike classifier", fontsize=13)
    fig.savefig(stem.with_suffix(".png"), dpi=180)
    plt.close(fig)
    print(f"Saved {stem} [.csv, .png]", flush=True)
    n_classified = np.array([r["n_E"] + r["n_I"] for r in rows])
    valid = n_classified > 0
    purity = np.array([max(r["n_E"], r["n_I"]) / n if n else np.nan
                       for r, n in zip(rows, n_classified)])
    print(f"Units: {len(rows)}; no classified spikes: {(~valid).sum()}")
    print(f"Units with both E and I spikes: {sum(r['n_E'] > 0 and r['n_I'] > 0 for r in rows)}")
    print(f"Units with >=10% of EACH label among classified spikes: {np.count_nonzero(valid & (purity <= .9))}")
    print(f"Median dominant-label share among classified spikes: {100*np.nanmedian(purity):.2f}%")
    print(f"Median classified fraction of all spikes per unit: {np.median([r['classified_pct'] for r in rows]):.2f}%")
    print(f"Totals: {sum(r['n_total'] for r in rows):,} spikes; "
          f"{sum(r['n_E'] for r in rows):,} E; {sum(r['n_I'] for r in rows):,} I")
    return stem


if __name__ == "__main__":
    # take animal_id as input 
    parser = argparse.ArgumentParser()
    parser.add_argument("-a", "--animal_id", help="ID of the animal", default="M150605_ICTP1")
    parser.add_argument("--session", type=int, default=SESSION, help="Session number")
    args = parser.parse_args()

    plot_unit_fractions(compute_unit_fractions(animal_id=args.animal_id, session=args.session))
