"""Whole-session per-cluster firing-rate heatmap in 200 ms bins; PNG only.

Run: /home/dabin/miniconda3/bin/python plot_session_rates.py
Includes every cluster in the current >=2 metadata pool, including unassigned
clusters. Labels use trough-to-following-peak duration of the whole-session mean
waveform, as in plot_single_units.py. Time is concatenated recorded time, not
wall-clock time. Bins restart at experiment boundaries and partial final bins
use their actual exposure. Bottom population means use 60 s bins, also
restarting at experiment boundaries. No baseline normalisation is applied.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
import numpy as np
import scipy.io

import data_loader as dl
import plot_single_units as units

ANIMAL_ID = 'M150605_ICTP1'
SESSION = 1
BIN_MS = 200
POP_BIN_S = 60


def plot_session_rates(animal_id=ANIMAL_ID, session=SESSION, classified=None):
    rows, trains, manifest = (units.classify_clusters(animal_id, session)
                             if classified is None else classified)
    out_path = units.ROOT / 'results' / 'session_rates' / f'session_rates_{animal_id}_s{session}_b{BIN_MS}ms.png' 
    selected = [r for pop in ('E', 'I', 'unassigned') for r in rows if r['putative_type'] == pop]
    m = scipy.io.loadmat(manifest, squeeze_me=True)
    lengths = np.atleast_1d(m['lims']).astype(np.int64)
    experiments = np.atleast_1d(m['SELECTED_EXPERIMENTS']).astype(int)
    starts = np.r_[0, np.cumsum(lengths)]
    bin_samples = round(BIN_MS/1000*dl.SAMPLE_RATE_HZ)
    # Never combine spikes from different experiments in a single bin.
    edges = np.r_[np.concatenate([np.arange(a,b,bin_samples,dtype=np.int64)
                                  for a,b in zip(starts[:-1],starts[1:])]), starts[-1]]
    exposure = np.diff(edges)/dl.SAMPLE_RATE_HZ
    pop_edges = np.r_[np.concatenate([
        np.arange(a,b,round(POP_BIN_S*dl.SAMPLE_RATE_HZ),dtype=np.int64)
        for a,b in zip(starts[:-1],starts[1:])]), starts[-1]]
    pop_exposure = np.diff(pop_edges)/dl.SAMPLE_RATE_HZ
    counts = np.zeros((len(selected), len(exposure)), dtype=np.int32)
    mean_rates = []
    for i, row in enumerate(selected):
        st = trains[(row['channel_group'], row['cluster_id'])]
        assert np.all((st >= 0) & (st < starts[-1]))
        counts[i] = np.histogram(st, bins=edges)[0]
        assert int(counts[i].sum()) == len(st)
        mean_rates.append(len(st)/(starts[-1]/dl.SAMPLE_RATE_HZ))
    rates = counts / exposure[np.newaxis, :]
    mean_rates = np.asarray(mean_rates)
    np.testing.assert_allclose((rates*exposure).sum(axis=1), counts.sum(axis=1))
    np.testing.assert_allclose((rates*exposure).sum(axis=1)/exposure.sum(), mean_rates)
    assert all(int(t) in edges for t in starts)
    print(f'PASS: all {len(selected)} cluster spike totals conserved; rates integrate to exact counts; experiment boundaries are bin edges.', flush=True)
    sizes = {pop: sum(r['putative_type']==pop for r in selected) for pop in ('E','I','unassigned')}
    # Square-root colour scale reveals low-rate cells while preserving absolute Hz.
    # The colour bars show rates in Hz, not transformed values; no clipping.
    vmax = float(rates.max())
    norm = PowerNorm(gamma=.5, vmin=0, vmax=max(1,vmax))
    fig = plt.figure(figsize=(18,9), layout='constrained')
    grid = fig.add_gridspec(2,2, height_ratios=[5,1.2], width_ratios=[12,1.7],
                           hspace=.04, wspace=.025)
    heat = fig.add_subplot(grid[0,0])
    mean = fig.add_subplot(grid[0,1], sharey=heat)
    poprate = fig.add_subplot(grid[1,0], sharex=heat)
    key = fig.add_subplot(grid[1,1]); key.axis('off')
    x = edges/dl.SAMPLE_RATE_HZ/60
    offset=0
    colors={'E':'#bf252a','I':'#2166ac','unassigned':'.45'}
    for pop,cmap in [('E','Reds'),('I','Blues'),('unassigned','Greys')]:
        n=sizes[pop]
        image=heat.pcolormesh(x, np.arange(offset,offset+n+1)-.5,
                              rates[offset:offset+n], cmap=cmap, norm=norm,
                              rasterized=True, shading='flat', antialiased=False)
        bar=fig.colorbar(image, ax=mean, location='right', fraction=.12, pad=.08,
                         shrink=.5, label=f'{pop}: spikes/s')
        ticks=[v for v in (0,1,5,20,100,500) if v<=vmax]
        bar.set_ticks(ticks)
        bar.ax.tick_params(labelsize=8)
        mean.barh(np.arange(offset,offset+n), mean_rates[offset:offset+n],
                  height=1, color=colors[pop], linewidth=0)
        if offset:
            heat.axhline(offset-.5, color='.5', lw=.7)
            mean.axhline(offset-.5, color='.5', lw=.7)
        if pop in ('E','I'):
            spikes = np.concatenate([trains[(r['channel_group'],r['cluster_id'])]
                                     for r in selected[offset:offset+n]])
            pop_counts = np.histogram(spikes,bins=pop_edges)[0]
            coarse_rate = pop_counts/(n*pop_exposure)
            assert int(pop_counts.sum()) == int(counts[offset:offset+n].sum())
            np.testing.assert_allclose((coarse_rate*pop_exposure*n).sum(),len(spikes))
            poprate.stairs(coarse_rate, pop_edges/dl.SAMPLE_RATE_HZ/60,
                           color=colors[pop], lw=1.3, baseline=None, label=f'{pop} (n={n})')
            print(f'{pop}: {len(coarse_rate)} population bins, mean-rate range '
                  f'{coarse_rate.min():.6f}–{coarse_rate.max():.6f} spikes/s/cluster; spike totals verified.')
        offset += n
    heat.set_ylim(len(selected)-.5,-.5)
    centers=[];offset=0
    for pop in sizes:
        centers.append(offset+(sizes[pop]-1)/2);offset+=sizes[pop]
    heat.set_yticks(centers,[f'E (n={sizes["E"]})', f'I (n={sizes["I"]})',
                               f'Unassigned\n(n={sizes["unassigned"]})'])
    heat.set_ylabel('Clusters, grouped by whole-session waveform duration')
    heat.tick_params(axis='x', labelbottom=False)
    heat.set_title('200 ms rate bins | colour intensity uses a square-root scale (absolute spikes/s)',fontsize=11,pad=34)
    mean.set_xlabel('Whole-session\nmean spikes/s',fontsize=9)
    mean.tick_params(axis='y',left=False,labelleft=False)
    mean.grid(axis='x',alpha=.15)
    for a,b,exp in zip(starts[:-1],starts[1:],experiments):
        left=a/dl.SAMPLE_RATE_HZ/60;right=b/dl.SAMPLE_RATE_HZ/60
        heat.axvline(left,color='.5',lw=.5,alpha=.6)
        poprate.axvline(left,color='.5',lw=.5,alpha=.3)
        heat.text((left+right)/2,1.01,str(exp),ha='center',va='bottom',fontsize=8,rotation=90,
                  transform=heat.get_xaxis_transform())
    heat.text(0,1.01,'Exp.',ha='right',va='bottom',fontsize=8,
              transform=heat.transAxes)
    poprate.set(xlabel='Concatenated recorded time (minutes; inter-experiment gaps omitted)',
                ylabel='Mean spikes/s\nper cluster (60 s bins)', xlim=(x[0],x[-1]))
    poprate.legend(loc='upper right',ncol=2,fontsize=9,frameon=False)
    poprate.grid(axis='y',alpha=.2)
    key.text(0,.9,'Mean-waveform labels\nI: 0.13–0.33 ms\nE: 0.47–0.83 ms\n≥100 session spikes\nOthers unassigned',
             va='top',fontsize=9)
    for ax in (heat,mean,poprate):
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'{animal_id}, session {session} | {len(selected)} clusters | '
                 f'{x[-1]:.2f} recorded minutes across {len(experiments)} experiments\n'
                 'Fixed trough-to-following-peak labels from whole-session mean waveforms; unsorted clusters',fontsize=13)
    out_path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out_path,dpi=220)
    plt.close(fig)
    print(f'Counts shape {counts.shape}; bin exposure range {exposure.min():.6f}–{exposure.max():.6f} s')
    print(f'Total recorded duration {x[-1]:.6f} min; experiments {experiments.tolist()}')
    print(f'Population sizes {sizes}; max 200ms rate {vmax:.4f} spikes/s')
    offset=0
    for pop,n in sizes.items():
        rr=mean_rates[offset:offset+n]
        print(f'{pop}: mean session rate {rr.mean():.6f}; median {np.median(rr):.6f}; range {rr.min():.6f}–{rr.max():.6f} spikes/s')
        offset+=n
    print(f'Saved only {out_path}',flush=True)
    return out_path


if __name__=='__main__':
    plot_session_rates()
