"""Six single-trial heatmaps using fixed duration-only cluster labels.

Run: /home/dabin/miniconda3/bin/python plot_six_conditions.py
Only the requested PNG is saved. Call plot_six_conditions(animal_id=...) to
select matching laser-only conditions automatically; pass condition_indices to
override. Change TRIAL_INDEX to select another repeat.
Reds/Blues encode spike counts for E/I clusters; row order is identical in all
panels. Rates are unsmoothed mean spikes/s/cluster within each single trial.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import h5py

import data_loader as dl
import plot_single_units as units

ANIMAL_ID = 'M150605_ICTP1'
SESSION = 1
TRIAL_INDEX = 0
PRE_S, POST_S = .1, .4


def select_conditions(animal_id, session=SESSION):
    """Laser-only rows nearest 2 ms singles / 1 ms pairs, with 70 ms pair gaps.

    Condition indices differ by mouse. Prefer the original Tp=500 paradigm,
    then more repeats when otherwise equivalent. Never choose based on activity.
    """
    path = units.ROOT / 'results' / f'trial_counts_b30_{animal_id}_s{session}.npz'
    kinds = ('single_E', 'single_I', 'paired_EE', 'paired_EI', 'paired_II', 'paired_IE')
    chosen = []
    with np.load(path) as d:
        for kind in kinds:
            paired = kind.startswith('paired')
            candidates = np.flatnonzero((d['cond_exp_type']==kind)&(d['cond_contrast']==0))
            if not len(candidates):
                raise ValueError(f'{animal_id}: no laser-only {kind} condition')
            def rank(k):
                d1 = float(d['cond_dur1_ms'][k])
                duration_error = abs(d1-(1 if paired else 2))
                if paired:
                    duration_error += abs(float(d['cond_dur2_ms'][k])-1)
                return (abs(float(d['cond_ipi_ms'][k])-70) if paired else 0,
                        duration_error, float(d['cond_tp_ms'][k])!=500,
                        -int(np.count_nonzero(d['cond_idx']==k)), int(k))
            k = int(min(candidates,key=rank))
            chosen.append(k)
            print(f'{animal_id}: {kind} condition {k}, '
                  f'durations {d["cond_dur1_ms"][k]:g}/{d["cond_dur2_ms"][k]:g} ms, '
                  f'gap {d["cond_ipi_ms"][k]:g} ms',flush=True)
    return chosen


def plot_six_conditions(animal_id=ANIMAL_ID, session=SESSION, condition_indices=None,
                        classified=None):
    rows, trains, manifest = (units.classify_clusters(animal_id, session)
                             if classified is None else classified)
    if condition_indices is None:
        condition_indices = select_conditions(animal_id, session)
    out_path = units.ROOT / 'results' / 'single_trial' / f'six_conditions_{animal_id}_s{session}.png' 
    selected = [r for pop in ('E', 'I') for r in rows if r['putative_type'] == pop]
    ne = sum(r['putative_type'] == 'E' for r in selected)
    ni = len(selected) - ne
    if not ne or not ni:
        raise ValueError(f'{animal_id}: duration cutoffs must yield both E and I clusters')
    panels = []
    for k in condition_indices:
        cond, trials, _ = units.load_condition_trials(
            animal_id, session, k, manifest, PRE_S, POST_S)
        trial = trials[TRIAL_INDEX]
        binned, time = units.bin_units(selected, trains, [trial], PRE_S, POST_S)
        counts = binned[:, 0]
        bin_s = units.BIN_SAMPLES / dl.SAMPLE_RATE_HZ
        erate = counts[:ne].mean(axis=0) / bin_s
        irate = counts[ne:].mean(axis=0) / bin_s
        panels.append(dict(condition=cond, trial=trial, counts=counts,
                           E_rate=erate, I_rate=irate, condition_index=k))
    assert [p['condition']['exp_type'] for p in panels] == [
        'single_E', 'single_I', 'paired_EE', 'paired_EI', 'paired_II', 'paired_IE']

    # Check all six panels independently against signed raw KWIK sample times.
    kwik, _, _ = dl._find_session_files(
        Path('/mnt/scratch')/animal_id/str(session), animal_id, session)
    edges_samples = np.arange(len(time)+1)*units.BIN_SAMPLES-round(PRE_S*dl.SAMPLE_RATE_HZ)
    with h5py.File(kwik, 'r') as f:
        for cg in sorted({r['channel_group'] for r in selected}):
            g = f[f'channel_groups/{cg}/spikes']
            times = g['time_samples'][()].astype(np.int64)
            cls = g['clusters/main'][()]
            for u, row in enumerate(selected):
                if row['channel_group'] != cg:
                    continue
                st = times[cls == row['cluster_id']]
                for p in panels:
                    rel = st-p['trial']['onset_sample_global']
                    rel = rel[(rel >= edges_samples[0]) & (rel < edges_samples[-1])]
                    np.testing.assert_array_equal(p['counts'][u], np.histogram(rel, bins=edges_samples)[0])
    for p in panels:
        np.testing.assert_allclose(p['E_rate'], p['counts'][:ne].sum(axis=0)/(ne*bin_s))
        np.testing.assert_allclose(p['I_rate'], p['counts'][ne:].sum(axis=0)/(ni*bin_s))
    print(f'PASS: all {len(selected)*6} cluster/trial histograms and group rate denominators verified.', flush=True)

    fig = plt.figure(figsize=(18, 11), layout='constrained')
    outer = fig.add_gridspec(2, 3, hspace=.08, wspace=.04)
    maxcount = max(1, max(int(p['counts'].max()) for p in panels))
    norm = Normalize(vmin=0, vmax=maxcount)
    maxrate = max(float(p[pop+'_rate'].max()) for p in panels for pop in ('E', 'I'))
    colors = {'E': '#bf252a', 'I': '#2166ac'}
    edges_ms = edges_samples/dl.SAMPLE_RATE_HZ*1000
    for idx, p in enumerate(panels):
        grid = outer[idx//3, idx%3].subgridspec(2, 1, height_ratios=[3, 1], hspace=.03)
        raster = fig.add_subplot(grid[0])
        rate = fig.add_subplot(grid[1], sharex=raster)
        cond, trial, counts = p['condition'], p['trial'], p['counts']
        raster.imshow(counts[:ne], origin='upper', aspect='auto', interpolation='nearest',
                      extent=[edges_ms[0], edges_ms[-1], ne-.5, -.5], cmap='Reds', norm=norm)
        raster.imshow(counts[ne:], origin='upper', aspect='auto', interpolation='nearest',
                      extent=[edges_ms[0], edges_ms[-1], ne+ni-.5, ne-.5], cmap='Blues', norm=norm)
        raster.set_ylim(ne+ni-.5, -.5)
        raster.axhline(ne-.5, color='.5', lw=.6)
        raster.set_yticks([(ne-1)/2, ne+(ni-1)/2], [f'E (n={ne})', f'I (n={ni})'])
        raster.tick_params(axis='x', labelbottom=False)
        name = cond['exp_type'].replace('single_', '').replace('paired_', '')
        timing = (f"{cond['dur1_ms']:g} ms pulse" if not cond['second_pop'] else
                  f"{cond['dur1_ms']:g}+{cond['dur2_ms']:g} ms pulses, {cond['ipi_ms']:g} ms gap")
        raster.set_title(f"{name} | {timing}\ncondition {p['condition_index']}, exp {trial['exp_num']}, trial {trial['trial_in_exp']}",
                         fontsize=11)
        for pop in ('E', 'I'):
            rate.stairs(p[pop+'_rate'], edges_ms, color=colors[pop], lw=.85, label=pop)
        rate.set_ylim(0, max(1, 1.1*maxrate))
        rate.set_xlim(edges_ms[0], edges_ms[-1])
        rate.set_xticks([-100, 0, 100, 200, 300, 400])
        rate.set_xlabel('Time from first pulse (ms)', fontsize=9)
        rate.set_ylabel('Spikes/s/cluster', fontsize=9)
        rate.grid(axis='y', alpha=.15)
        if idx == 0:
            rate.legend(frameon=False, ncol=2, fontsize=8, loc='upper right')
        for ax in (raster, rate):
            pulses = [(0, cond['dur1_ms'], cond['first_pop'])]
            if cond['second_pop']:
                pulses.append((cond['onset_ipi_ms'], cond['dur2_ms'], cond['second_pop']))
            for onset, duration, pop in pulses:
                ax.axvspan(onset, onset+duration, color=colors[pop], alpha=.2)
                ax.axvline(onset, color=colors[pop], ls=':', lw=.6, alpha=.7)
            ax.spines[['top', 'right']].set_visible(False)
            ax.tick_params(labelsize=9)
        print(f"{name}: condition {p['condition_index']}, trial {trial}; "
              f"E spikes {counts[:ne].sum()}, I spikes {counts[ne:].sum()}", flush=True)
    fig.suptitle(f'{animal_id}, session {session} | first repeat of six laser-only conditions\n'
                 f'1 ms bins; fixed mean-waveform duration labels; same {ne} E + {ni} I clusters in every panel\n'
                 f'Heatmap: Reds = E, Blues = I; colour intensity = spike count (0-{maxcount}); '
                 'lower curves = single-trial mean rates, no smoothing', fontsize=12)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f'Saved only {out_path}', flush=True)
    return out_path


if __name__ == '__main__':
    plot_six_conditions()
