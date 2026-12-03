"""One-trial heatmap of all duration-classified clusters and mean E/I rates.

Run: /home/dabin/miniconda3/bin/python plot_single_trial.py
Edit CONDITION_INDEX and TRIAL_INDEX (zero-based within that condition) below.
Reuses the fixed mean-waveform duration labels from plot_single_units.py.
Unassigned clusters are excluded; silent classified clusters remain included.
Each population rate = sum of its cluster counts / (n_clusters * bin_seconds).
No time smoothing, baseline normalisation or averaging across trials is applied.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm
import numpy as np

import data_loader as dl
import plot_single_units as units

ANIMAL_ID = units.ANIMAL_ID
SESSION = units.SESSION
CONDITION_INDEX = units.CONDITION_INDEX
TRIAL_INDEX = 0
PRE_S, POST_S = units.PRE_S, units.POST_S
OUT_DIR = units.ROOT / 'results' / 'single_trial'


def plot_single_trial(animal_id=ANIMAL_ID, session=SESSION,
                      condition_index=CONDITION_INDEX, trial_index=TRIAL_INDEX,
                      pre_s=PRE_S, post_s=POST_S):
    rows, trains, manifest = units.classify_clusters(animal_id, session)
    # Preserve original order within each type. Include inactive clusters as well.
    e_units = [r for r in rows if r['putative_type'] == 'E']
    i_units = [r for r in rows if r['putative_type'] == 'I']
    selected = e_units + i_units
    ne, ni = len(e_units), len(i_units)
    if not ne or not ni:
        raise ValueError('Both E and I groups are required')
    condition, trials, source = units.load_condition_trials(
        animal_id, session, condition_index, manifest, pre_s, post_s)
    if not 0 <= trial_index < len(trials):
        raise ValueError(f'trial_index must be between 0 and {len(trials)-1}')
    trial = trials[trial_index]
    binned, time = units.bin_units(selected, trains, [trial], pre_s, post_s)
    counts = binned[:, 0, :]
    bin_s = units.BIN_SAMPLES / dl.SAMPLE_RATE_HZ
    e_rate = counts[:ne].mean(axis=0) / bin_s
    i_rate = counts[ne:].mean(axis=0) / bin_s
    edges_ms = np.r_[time - bin_s/2, time[-1]+bin_s/2] * 1000
    colors = {'E': '#c43c39', 'I': '#2869b3'}
    fig, (raster, rate) = plt.subplots(
        2, 1, figsize=(11, 7), sharex=True,
        gridspec_kw={'height_ratios': [3, 1.3]}, layout='constrained')
    maxcount = max(1, int(counts.max()))
    cmap = plt.get_cmap('Greys', maxcount+1)
    norm = BoundaryNorm(np.arange(maxcount+2)-.5, cmap.N)
    im = raster.imshow(counts, aspect='auto', origin='upper', interpolation='nearest',
                       extent=[edges_ms[0], edges_ms[-1], len(selected)-.5, -.5],
                       cmap=cmap, norm=norm)
    raster.axhline(ne-.5, color='#666666', lw=.8)
    raster.set_yticks([0, ne//2, ne-1, ne+ni//2, len(selected)-1],
                     ['E 1', f'E {ne//2+1}', f'E {ne}', f'I {ni//2+1}', f'I {ni}'])
    raster.set_ylabel('Cluster (fixed duration labels)')
    raster.set_title(f'All {ne} putative E clusters above all {ni} putative I clusters | {bin_s*1000:g} ms bins', fontsize=11)
    bar = fig.colorbar(im, ax=raster, ticks=np.arange(maxcount+1), pad=.015, fraction=.025)
    bar.set_label(f'Spikes / cluster / {bin_s*1000:g} ms')
    rate.stairs(e_rate, edges_ms, color=colors['E'], lw=1, label=f'E (n={ne})')
    rate.stairs(i_rate, edges_ms, color=colors['I'], lw=1, label=f'I (n={ni})')
    rate.set(xlabel='Time from first laser onset (ms)',
             ylabel='Mean rate\n(spikes/s/cluster)', ylim=(0, max(1, 1.1*max(e_rate.max(), i_rate.max()))))
    rate.legend(loc='upper right', frameon=False, ncol=2)
    rate.grid(axis='y', alpha=.2)
    for ax in (raster, rate):
        ax.axvline(0, color='0.4', ls=':', lw=.8)
        pulses = [(0, condition['dur1_ms'], condition['first_pop'])]
        if condition['second_pop']:
            pulses.append((condition['onset_ipi_ms'], condition['dur2_ms'], condition['second_pop']))
        for onset, duration, pop in pulses:
            ax.axvspan(onset, onset+duration, color=colors[pop], alpha=.2)
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle(
        f"{animal_id} s{session} | condition {condition_index}: {condition['exp_type']}, "
        f"{condition['dur1_ms']:g} ms pulse, contrast {condition['contrast']}\n"
        f"Trial {trial_index+1}/{len(trials)} | experiment {trial['exp_num']}, "
        f"trial_in_exp {trial['trial_in_exp']} | unsorted clusters; no time smoothing", fontsize=12)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUT_DIR / f'heatmap_{animal_id}_s{session}_cond{condition_index}_trial{trial_index}'
    fig.savefig(stem.with_suffix('.png'), dpi=180)
    plt.close(fig)
    print(f'Shape {counts.shape}; E {ne} clusters, I {ni}; excluded {len(rows)-ne-ni} unassigned.')
    print(f'Trial {trial_index+1}/{len(trials)}: {trial}')
    print(f'E spikes {counts[:ne].sum()}, I spikes {counts[ne:].sum()}; '
          f'active clusters {np.count_nonzero(counts.sum(axis=1))}; max bin count {counts.max()}')
    print(f'Peak mean rates: E {e_rate.max():.4f}, I {i_rate.max():.4f} spikes/s/cluster')
    print(f'Saved {stem} [.png]', flush=True)
    return stem


if __name__ == '__main__':
    plot_single_trial()
