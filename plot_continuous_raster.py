"""Continuous all-cluster raster over a stretch of the concatenated recording.

Run: /home/dabin/miniconda3/bin/python plot_continuous_raster.py
Spike times in the kwik are already on the concatenated (global) 30 kHz clock, so
a window like 0-300 s is cut straight from them; the manifest `lims` give the
experiment boundaries.  Laser pulses are drawn from the ns5 TTL channels
(experiment-local samples, shifted by the experiment start); their text labels
come from the saved trial table, except in laser-only protocols, where the trial
track label already gives the laser condition.  Photodiode periods mark trials:
green where the protocol shows a visual stimulus, grey where it has none.
Cluster order and E/I labels are the fixed mean-waveform duration labels from
plot_single_units.py, the same order as plot_single_trial.py.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import scipy.io

import data_loader as dl
import laser_timing
import plot_single_units as units
import pupil
import visual_stimuli

ANIMAL_ID = 'M150303_ICTP2'
SESSION = 1
T0_S, T1_S = 0.0, 300.0
RATE_BIN_S = 0.05
COLORS = {'E': '#c43c39', 'I': '#2869b3'}
VISUAL_COLOR = '#3a9a3a'
NO_VISUAL_COLOR = '0.6'
OUT_DIR = units.ROOT / 'results' / 'continuous_raster'


def _experiment_starts(manifest):
    m = scipy.io.loadmat(manifest, squeeze_me=True)
    starts = np.r_[0, np.cumsum(np.atleast_1d(m['lims']).astype(np.int64))]
    exps = np.atleast_1d(m['SELECTED_EXPERIMENTS']).astype(int)
    return {int(e): (int(starts[i]), int(starts[i+1])) for i, e in enumerate(exps)}


def _in_window(layout, t0, t1):
    fs = dl.SAMPLE_RATE_HZ
    return {e: (a, b) for e, (a, b) in layout.items() if b / fs > t0 and a / fs < t1}


def _ttl_pulses(session_dir, animal_id, layout, t0, t1):
    """(start_s, dur_s, pop) of every laser TTL pulse in [t0, t1), straight from the
    ns5 laser channels, so protocols the trial table does not parse (exps 8-9
    trains) are drawn too."""
    fs = dl.SAMPLE_RATE_HZ
    wl_to_pop = dl._wavelength_to_pop(animal_id)
    out = []
    for e, (a, _) in _in_window(layout, t0, t1).items():
        p = laser_timing.laser_pulses(laser_timing.find_ns5(session_dir, e, animal_id))
        for on, w, ch in zip(p['onset'], p['width'], p['channel']):
            pop = wl_to_pop.get(laser_timing.CHANNEL_WAVELENGTH_NM[int(ch)])
            if pop and t0 <= (a + on) / fs < t1:
                out.append(((a + on) / fs, max(w, 0) / fs, pop))
    return out


def _pulse_labels(animal_id, session, layout, t0, t1, skip_exps):
    """(onset_s, pop, label) per trial from the saved trial table, for experiments
    whose track label does not already say what the laser did."""
    fs = dl.SAMPLE_RATE_HZ
    out = []
    with np.load(units.ROOT / 'results' / f'trial_counts_b30_{animal_id}_s{session}.npz') as d:
        for i, c in enumerate(d['cond_idx']):
            e = int(d['exp_num'][i])
            onset = (layout[e][0] + int(d['onset_sample'][i])) / fs
            if e in skip_exps or not t0 <= onset < t1:
                continue
            first, second = str(d['cond_first_pop'][c]), str(d['cond_second_pop'][c])
            dur1, dur2 = float(d['cond_dur1_ms'][c]), float(d['cond_dur2_ms'][c])
            label = (f'{first} {dur1:g} ms' if not second else
                     f"{first}{second} {dur1:g}+{dur2:g} ms, +{float(d['cond_onset_ipi_ms'][c]):g}")
            out.append((onset, first, label))
    return out


def _stim_periods(session_dir, animal_id, layout, t0, t1):
    """(start_s, stop_s, label, is_visual) per photodiode period in [t0, t1), and the
    set of laser-only experiments (no visual stimulus by protocol)."""
    fs = dl.SAMPLE_RATE_HZ
    out, laser_only = [], set()
    for e, (a, _) in _in_window(layout, t0, t1).items():
        v = visual_stimuli.visual_stimuli(session_dir, e, animal_id)
        if not v['visual']:
            laser_only.add(e)
        for on, off, label in zip(v['on'], v['off'], v['label']):
            if t0 <= (a + on) / fs < t1:
                out.append(((a + on) / fs, (a + off) / fs, label, v['visual']))
    return out, laser_only


def _pupil_in_window(session_dir, animal_id, layout, t0, t1):
    """Global times and pupil diameters of all eye frames in [t0, t1)."""
    fs = dl.SAMPLE_RATE_HZ
    ts, ds = [], []
    for e, (a, b) in layout.items():
        if b / fs <= t0 or a / fs >= t1:
            continue
        strobes = visual_stimuli.eye_strobe_times(session_dir, e, animal_id)
        slope, intercept, _ = visual_stimuli.timeline_to_ns5(session_dir, e, animal_id)
        n = int(np.sum((a + slope * strobes + intercept) / fs < t1))
        # Round up to whole 30 s of frames so nearby windows hit the same cache file.
        n = min(len(strobes), -(-n // 900) * 900)
        r = pupil.pupil_trace(session_dir, e, animal_id, n_frames=n)
        t = a / fs + r['t_local_s']
        keep = (t >= t0) & (t < t1)
        ts.append(np.r_[t[keep], np.nan])           # NaN: no line across camera gaps
        ds.append(np.r_[r['diameter_px'][keep], np.nan])
    return np.concatenate(ts), np.concatenate(ds)


def plot_continuous_raster(animal_id=ANIMAL_ID, session=SESSION, t0_s=T0_S, t1_s=T1_S):
    rows, trains, manifest = units.classify_clusters(animal_id, session)
    selected = ([r for r in rows if r['putative_type'] == 'E']
                + [r for r in rows if r['putative_type'] == 'I'])
    ne = sum(r['putative_type'] == 'E' for r in selected)
    ni = len(selected) - ne
    fs = dl.SAMPLE_RATE_HZ
    lo, hi = int(t0_s * fs), int(t1_s * fs)
    spikes = []
    for row in selected:
        st = trains[(row['channel_group'], row['cluster_id'])]
        spikes.append(st[np.searchsorted(st, lo):np.searchsorted(st, hi)] / fs)
    layout = _experiment_starts(manifest)
    session_dir = Path('/mnt/scratch') / animal_id / str(session)
    periods, laser_only = _stim_periods(session_dir, animal_id, layout, t0_s, t1_s)
    pulses = _ttl_pulses(session_dir, animal_id, layout, t0_s, t1_s)
    labels = _pulse_labels(animal_id, session, layout, t0_s, t1_s, laser_only)
    pupil_t, pupil_d = _pupil_in_window(session_dir, animal_id, layout, t0_s, t1_s)

    # ~20 px per second: a 1-2 ms pulse is far below a pixel, so pulses are drawn
    # as full-height coloured lines (width is not to scale) and labelled above.
    fig, (track, raster, rate, pup) = plt.subplots(
        4, 1, figsize=(0.2 * (t1_s - t0_s), 14), sharex=True, dpi=100,
        gridspec_kw={'height_ratios': [1.1, 4, 1, 1]}, layout='constrained')
    for start, stop, label, is_visual in periods:
        track.axvspan(start, stop, facecolor=VISUAL_COLOR if is_visual else NO_VISUAL_COLOR,
                      alpha=.35, lw=0)
        track.text((start + stop) / 2, 0.03, label, rotation=90, ha='center', va='bottom',
                   fontsize=7, transform=track.get_xaxis_transform())
    track.set_yticks([])
    track.set_ylabel('Trial /\nvisual\nstimulus', rotation=0, ha='right', va='center')
    pup.plot(pupil_t, pupil_d, color='0.2', lw=.7)
    pup.set(xlabel='Time from recording start (s)', ylabel='Pupil diameter\n(px, equiv. circle)')
    raster.eventplot(spikes, colors='k', linelengths=0.9, linewidths=0.6)
    raster.axhline(ne - .5, color='#666666', lw=.8)
    raster.set_ylim(len(selected) - .5, -.5)
    raster.set_yticks([0, ne - 1, len(selected) - 1], ['E 1', f'E {ne}', f'I {ni}'])
    raster.set_ylabel('Cluster (fixed duration labels)')

    edges = np.arange(t0_s, t1_s + RATE_BIN_S / 2, RATE_BIN_S)
    for pop, sl in (('E', slice(0, ne)), ('I', slice(ne, None))):
        allst = np.concatenate(spikes[sl]) if spikes[sl] else np.array([])
        n = len(spikes[sl])
        rate.stairs(np.histogram(allst, edges)[0] / (n * RATE_BIN_S), edges,
                    color=COLORS[pop], lw=.8, label=f'{pop} (n={n})')
    rate.set(ylabel=f'Mean rate\n(spikes/s/cluster,\n{RATE_BIN_S*1000:g} ms bins)')
    rate.legend(loc='upper left', frameon=False, ncol=2)

    panels = (track, raster, rate, pup)
    for e, (a, b) in layout.items():
        a, b = a / fs, b / fs
        if b <= t0_s or a >= t1_s:
            continue
        for ax in panels:
            ax.axvline(max(a, t0_s), color='0.3', lw=1.2, ls='--')
        raster.text(max(a, t0_s) + .3, -0.02, f'exp {e}', transform=raster.get_xaxis_transform(),
                    va='top', fontsize=11, color='0.3')
    for start, dur, pop in pulses:
        for ax in panels:
            ax.axvspan(start, start + dur, facecolor=COLORS[pop], edgecolor=COLORS[pop],
                       alpha=.6, lw=1.2)
    for start, pop, label in labels:
        track.text(start, 1.01, label, transform=track.get_xaxis_transform(),
                   rotation=90, va='bottom', ha='center', fontsize=8, color=COLORS[pop])
    for ax in panels:
        ax.set_xlim(t0_s, t1_s)
        ax.spines[['top', 'right']].set_visible(False)
    track.set_title(f'{animal_id} s{session} | continuous recording {t0_s:g}-{t1_s:g} s | '
                    f'all {ne} E above all {ni} I clusters | photodiode trial periods: green = visual '
                    f'stimulus, grey = laser-only protocol (no visual stimulus) | laser TTL pulses: '
                    f'E red, I blue (line width not to scale)', fontsize=12, pad=70)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f'continuous_{animal_id}_s{session}_{t0_s:g}-{t1_s:g}s.png'
    fig.savefig(out)
    plt.close(fig)
    print(f'{sum(len(s) for s in spikes)} spikes; {len(pulses)} pulses; saved {out}', flush=True)
    return out


if __name__ == '__main__':
    plot_continuous_raster()
