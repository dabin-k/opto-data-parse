"""Fixed duration-only cluster labels, repeated-trial rasters and 1 ms PSTHs.

Run: /home/dabin/miniconda3/bin/python plot_single_units.py
Edit the constants below to choose N, random seed, mouse, condition and window.
Waveform duration is measured on the MEAN raw-wide waveform of each cluster,
not by voting over per-spike E/I labels. Only existing waveform caches are read.
The paper's duration ranges are used alone; other waveform features are ignored.
Cluster metadata can be unsorted, so these plots do not establish single cells.
"""
from pathlib import Path
import json

import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np
import scipy.io

import data_loader as dl

ANIMAL_ID = 'M150605_ICTP1'
SESSION = 1
N = 5
SEED = 42
CONDITION_INDEX = 1  # Exact row in saved trial table: single_E, 1 ms, c=0, Tp=500, seed=1.
PRE_S, POST_S = 0.1, 0.4
BIN_SAMPLES = 30  # Exactly 1 ms on the 30 kHz clock.
MIN_CLUSTER_GROUP = 2  # >=2 includes good AND unsorted, matching the waveform cache pool.
MIN_SPIKES = 100  # Stabilise each cluster's mean waveform; independent of condition responses.
I_DURATION_MS = (0.13, 0.33)
E_DURATION_MS = (0.47, 0.83)
ROOT = Path(__file__).parent
OUT_DIR = ROOT / 'results' / 'single_units'


def classify_clusters(animal_id=ANIMAL_ID, session=SESSION):
    """Classify the duration of each cluster mean; return metadata and spike trains."""
    kwik, kwx, manifest = dl._find_session_files(
        Path('/mnt/scratch') / animal_id / str(session), animal_id, session)
    rows, trains = [], {}
    with h5py.File(kwik, 'r') as fk:
        for cg in sorted(fk['channel_groups'].keys()):
            root = f'channel_groups/{cg}'
            cls = fk[f'{root}/spikes/clusters/main'][()]
            times = fk[f'{root}/spikes/time_samples'][()]
            meta = fk[f'{root}/clusters/main']
            groups = {int(k): int(meta[k].attrs.get('cluster_group', 3)) for k in meta}
            mask = np.array([groups.get(int(c), 3) >= MIN_CLUSTER_GROUP for c in cls])
            cls, times = cls[mask], times[mask]
            if not len(times):
                continue
            key = f'{kwx.stem}_cg{cg}_mcg{MIN_CLUSTER_GROUP}'
            wide = np.load(dl.CACHE_DIR / f'wide_{key}_pre{dl.WIDE_PRE}post{dl.WIDE_POST}.npy',
                           mmap_mode='r')
            assert len(wide) == len(times), 'Waveform cache and spike pool differ'
            cids = np.unique(cls)
            means = np.stack([wide[cls == cid].mean(axis=0, dtype=np.float64) for cid in cids])
            means = dl._baseline_subtract(means.astype(np.float32))
            duration = dl._spike_features(means)['duration']
            for cid, dur in zip(cids, duration):
                st = np.sort(times[cls == cid].astype(np.int64))
                pop = 'unassigned'
                if len(st) >= MIN_SPIKES and np.isfinite(dur):
                    if I_DURATION_MS[0] <= dur <= I_DURATION_MS[1]:
                        pop = 'I'
                    elif E_DURATION_MS[0] <= dur <= E_DURATION_MS[1]:
                        pop = 'E'
                row = dict(channel_group=int(cg), cluster_id=int(cid),
                           cluster_group=groups.get(int(cid), 3), n_spikes=len(st),
                           mean_waveform_duration_ms=float(dur), putative_type=pop)
                rows.append(row)
                trains[(int(cg), int(cid))] = st
            print(f'Classified channel group {cg}', flush=True)
    return rows, trains, manifest


def load_condition_trials(animal_id, session, condition_index, manifest, pre_s, post_s):
    """Use validated saved TTL onsets; convert experiment-local to global samples."""
    path = ROOT / 'results' / f'trial_counts_b30_{animal_id}_s{session}.npz'
    m = scipy.io.loadmat(manifest, squeeze_me=True)
    starts = np.r_[0, np.cumsum(np.atleast_1d(m['lims']).astype(np.int64))]
    exps = np.atleast_1d(m['SELECTED_EXPERIMENTS']).astype(int)
    layout = {int(e): (int(starts[i]), int(starts[i+1])) for i, e in enumerate(exps)}
    with np.load(path) as d:
        assert str(d['animal_id']) == animal_id and int(d['session']) == session
        assert int(d['sampling_freq_hz']) == dl.SAMPLE_RATE_HZ
        if not 0 <= condition_index < len(d['cond_exp_type']):
            raise ValueError('CONDITION_INDEX is outside the saved condition table')
        condition = {key.removeprefix('cond_'): d[key][condition_index].item()
                     for key in d.files if key.startswith('cond_') and key != 'cond_idx'}
        keep = np.flatnonzero(d['cond_idx'] == condition_index)
        trials = []
        for i in keep:
            exp = int(d['exp_num'][i])
            start, end = layout[exp]
            onset = start + int(d['onset_sample'][i])
            if onset - round(pre_s * dl.SAMPLE_RATE_HZ) < start or onset + round(post_s * dl.SAMPLE_RATE_HZ) > end:
                continue
            trials.append(dict(exp_num=exp, trial_in_exp=int(d['trial_in_exp'][i]),
                               onset_sample_local=int(d['onset_sample'][i]), onset_sample_global=onset))
    if not trials:
        raise ValueError('No complete trials for this condition/window')
    return condition, trials, path


def bin_units(selected, trains, trials, pre_s, post_s):
    pre, post, nb, t = dl._trial_bins(pre_s, post_s, BIN_SAMPLES)
    if nb * BIN_SAMPLES != pre + post:
        raise ValueError('Window must be an exact multiple of 1 ms')
    counts = np.zeros((len(selected), len(trials), nb), dtype=np.int32)
    for u, row in enumerate(selected):
        st = trains[(row['channel_group'], row['cluster_id'])]
        for j, trial in enumerate(trials):
            onset = trial['onset_sample_global']
            lo, hi = np.searchsorted(st, [onset-pre, onset+post])
            idx = (st[lo:hi] - onset + pre) // BIN_SAMPLES
            counts[u, j] = np.bincount(idx, minlength=nb)
            assert int(counts[u, j].sum()) == hi - lo
    return counts, t


def plot_single_units(n=N, seed=SEED, animal_id=ANIMAL_ID, session=SESSION,
                      condition_index=CONDITION_INDEX, pre_s=PRE_S, post_s=POST_S):
    rows, trains, manifest = classify_clusters(animal_id, session)
    rng = np.random.default_rng(seed)
    selected = []
    for pop in ('E', 'I'):
        pool = [r for r in rows if r['putative_type'] == pop]
        print(f'{pop}: {len(pool)} eligible clusters', flush=True)
        if len(pool) < n:
            raise ValueError(f'Need {n} {pop} clusters; only {len(pool)} eligible')
        selected.extend(pool[int(i)].copy() for i in rng.choice(len(pool), size=n, replace=False))
    condition, trials, source = load_condition_trials(
        animal_id, session, condition_index, manifest, pre_s, post_s)
    counts, time = bin_units(selected, trains, trials, pre_s, post_s)
    bin_s = BIN_SAMPLES / dl.SAMPLE_RATE_HZ
    psth = counts.mean(axis=1) / bin_s
    colors = {'E': '#c43c39', 'I': '#2869b3'}
    nr = len(selected)
    fig, axes = plt.subplots(nr, 2, figsize=(12, 1.5*nr+1.6), squeeze=False,
                             sharex=True, gridspec_kw={'width_ratios': [1.65, 1]})
    maxcount = max(1, int(counts.max()))
    cmap = plt.get_cmap('Greys', maxcount+1)
    norm = BoundaryNorm(np.arange(maxcount+2)-.5, cmap.N)
    for u, row in enumerate(selected):
        raster, rate = axes[u]
        im = raster.imshow(counts[u], origin='lower', aspect='auto', interpolation='nearest',
                           extent=[-pre_s*1000, post_s*1000, .5, len(trials)+.5], cmap=cmap, norm=norm)
        raster.set_ylabel(f"{row['putative_type']} | cg{row['channel_group']} c{row['cluster_id']}\n"
                          f"{row['mean_waveform_duration_ms']:.3f} ms\nTrial",
                          color=colors[row['putative_type']], fontsize=8)
        raster.set_yticks([1, len(trials)])
        rate.stairs(psth[u], np.r_[time-bin_s/2, time[-1]+bin_s/2]*1000,
                    color=colors[row['putative_type']], linewidth=.7)
        rate.set_ylabel('Spikes/s', fontsize=8)
        rate.set_ylim(0, max(1.0, 1.05 * float(psth[u].max())))
        rate.grid(axis='y', alpha=.15)
        for ax in (raster, rate):
            ax.axvline(0, color='0.4', lw=.6, ls=':')
            pulses = [(0, condition['dur1_ms'], condition['first_pop'])]
            if condition['second_pop']:
                pulses.append((condition['onset_ipi_ms'], condition['dur2_ms'], condition['second_pop']))
            for onset, duration, pop in pulses:
                ax.axvspan(onset, onset+duration, color=colors[pop], alpha=.18)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=8)
    axes[0, 0].set_title(f'1 ms spike-count rasters | {len(trials)} repeats', fontsize=10)
    axes[0, 1].set_title('Per-cluster PSTH | 1 ms, no smoothing', fontsize=10)
    for ax in axes[-1]:
        ax.set_xlabel('Time from first laser onset (ms)')
    title = (f"{animal_id} s{session} | {n} putative E + {n} putative I clusters | random seed {seed}\n"
             f"Condition {condition_index}: {condition['exp_type']}, pulse {condition['dur1_ms']:g} ms, "
             f"gap {condition['ipi_ms']:g} ms, contrast {condition['contrast']}, "
             f"Tp {condition['tp_ms']:g} ms, stimulus seed {condition['seed']:g}\n"
             'Fixed labels from mean-waveform trough-to-peak duration only; clusters are not verified single cells')
    fig.suptitle(title, fontsize=11, y=.995)
    fig.subplots_adjust(left=.1, right=.92, bottom=.05, top=.91, hspace=.16, wspace=.18)
    cax = fig.add_axes([.95, .74, .012, .15])
    fig.colorbar(im, cax=cax, ticks=np.arange(maxcount+1), label='Spikes / 1 ms bin')
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f'raster_{animal_id}_s{session}_cond{condition_index}_n{n}_seed{seed}'
    fig.savefig(stem.with_suffix('.png'), dpi=180)
    plt.close(fig)
    print(json.dumps(selected, indent=2))
    print(f'Counts shape {counts.shape}; total {counts.sum()} spikes; maximum bin count {counts.max()}')
    print(f'Saved {stem} [.png]', flush=True)
    return stem


if __name__ == '__main__':
    plot_single_units()
