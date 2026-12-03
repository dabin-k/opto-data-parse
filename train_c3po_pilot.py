"""Fit and verify a clusterless C3PO model on blocked V1 recording data."""

from argparse import ArgumentParser
from pathlib import Path
from subprocess import check_output
import json

import jax
import numpy as np
from scipy.special import logsumexp

from c3po.analysis.analysis import C3poAnalysis
from c3po.utils.clusterless import _resolve_clusterless_model_args, C3PO, train_model

from extract_c3po_events import OUTPUT, SAMPLE_RATE_HZ

WINDOW = 512
DILATIONS = (1, 2, 4, 8, 16, 32)
KERNEL = 5
SMOOTH = 4
HISTORY = SMOOTH - 1 + (KERNEL - 1) * sum(DILATIONS)
NEGATIVES = 16
BATCH = 16
SPLITS = ("train", "validation", "test")


def blocks(samples: np.ndarray, experiments: np.ndarray, edges: np.ndarray, mask_ms: float) -> dict:
    """Keep chronological blocks within each experiment and optionally mask TTL edges."""
    radius = round(mask_ms * SAMPLE_RATE_HZ / 1000)
    if radius:
        right = np.searchsorted(edges, samples - radius, side="left")
        left = np.searchsorted(edges, samples + radius, side="right")
        included = right == left
    else:
        included = np.ones(len(samples), dtype=bool)
    output = {split: [] for split in SPLITS}
    for exp, start, stop in experiments:
        boundaries = np.rint(start + (stop - start) * np.array([0, 0.7, 0.85, 1])).astype(int)
        for split, lo, hi in zip(SPLITS, boundaries[:-1], boundaries[1:]):
            first, last = np.searchsorted(samples, (lo, hi))
            rows = np.flatnonzero(included[first:last]) + first
            if rows.size < WINDOW + 1:
                raise ValueError(f"Experiment {exp}, {split}: too few marks")
            output[split].append((exp, lo, hi, rows))
    return output


def input_windows(samples, features, training_blocks, limit):
    indices = []
    for _, _, _, rows in training_blocks:
        start = np.arange(1, len(rows) - WINDOW + 1, WINDOW // 2)
        indices.extend((rows, i) for i in start)
    order = np.random.default_rng(0).permutation(len(indices))[:limit]
    windows = np.stack([rows[i - 1:i + WINDOW] for rows, i in (indices[j] for j in order)])
    delays = (np.diff(samples[windows], axis=1) * (1000 / SAMPLE_RATE_HZ)).astype(np.float32)
    return features[windows[:, 1:]], delays


def embed_blocks(embed, params, raw_samples, features, entries):
    """Embed causally with a fixed window and a full receptive-field overlap."""
    output = []
    size = 8192
    for exp, lo, hi, rows in entries:
        samples = raw_samples[rows]
        delays = (np.diff(samples) * (1000 / SAMPLE_RATE_HZ)).astype(np.float32)
        marks = features[rows[1:]]
        z, c = [], []
        for start in range(HISTORY, len(marks), size):
            chunk = slice(start - HISTORY, start + size)
            count = len(marks[chunk])
            pad = HISTORY + size - count
            x = np.pad(marks[chunk], ((0, pad), (0, 0)))
            dt = np.pad(delays[chunk], (0, pad), constant_values=1.0)
            zi, ci = map(np.asarray, embed(params, x[None], dt[None]))
            z.append(zi[0, HISTORY:count])
            c.append(ci[0, HISTORY:count])
        block = np.concatenate(z), np.concatenate(c), samples[HISTORY + 1:], exp, lo, hi
        if not np.isfinite(block[0]).all() or not np.isfinite(block[1]).all():
            raise ValueError(f"Nonfinite held-out embeddings for experiment {exp}")
        output.append(block)
    return output


def score(blocks, mean_context) -> dict:
    """Rank the real next mark against empirical-frequency draws from the same block."""
    rng = np.random.default_rng(0)
    losses, static_losses, correct = [], [], []
    for z, c, *_ in blocks:
        i = np.arange(0, len(c) - 1, 4)
        # Draw from the block's event frequency, excluding the exact target row.
        other = rng.integers(0, len(z) - 1, (len(i), NEGATIVES))
        other += other >= (i + 1)[:, None]
        candidates = z[np.column_stack((i + 1, other))]
        norm = np.sum(candidates**2, axis=-1)
        logits = np.einsum("nkd,nd->nk", candidates, c[i]) + norm
        static = candidates @ mean_context + norm
        losses.append(logsumexp(logits, axis=1) - logits[:, 0])
        static_losses.append(logsumexp(static, axis=1) - static[:, 0])
        correct.append(np.argmax(logits, axis=1) == 0)
    return dict(
        n_targets=sum(map(len, losses)),
        nll=float(np.concatenate(losses).mean()),
        context_free_nll=float(np.concatenate(static_losses).mean()),
        frequency_nll=float(np.log1p(NEGATIVES)),
        top1=float(np.concatenate(correct).mean()),
    )


def run(width: int, seed: int, epochs: int, limit: int, root: Path, evaluate_existing: bool) -> None:
    with np.load(OUTPUT / "events.npz") as data:
        samples, marks, shank = (data[k] for k in ("samples", "marks", "shank"))
        experiments, edges = data["exps"], data["edges"]
    primary = blocks(samples, experiments, edges, 2.0)
    sensitivity = blocks(samples, experiments, edges, 4.0)
    train_rows = np.concatenate([item[3] for item in primary["train"]])
    peak = np.max(np.abs(marks), axis=1)
    scale = np.array([np.median(peak[train_rows[shank[train_rows] == j]]) for j in np.unique(shank)])
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("Invalid per-shank training amplitude scale")
    features = np.column_stack((np.arcsinh(marks / scale[shank, None]), shank)).astype(np.float32)
    x, dt = input_windows(samples, features, primary["train"], limit)

    config = _resolve_clusterless_model_args(dimensions=width, n_neg_samples=NEGATIVES,
                                              n_shanks=len(scale))
    config["context_args"].update(
        layer_dilations=DILATIONS, layer_kernel_size=(KERNEL,) * len(DILATIONS),
        expanded_dim=24, smoothing=SMOOTH, leaky_relu=True,
    )
    config["encoder_args"]["shank_encoder_params"]["widths"] = (32, 32)
    model = C3PO(**config)
    model_dir = root / f"d{width}_seed{seed}"
    if evaluate_existing:
        restored = C3poAnalysis(model_dir=model_dir)
        if json.dumps(restored.model_args, sort_keys=True) != json.dumps(config, sort_keys=True):
            raise ValueError("The saved architecture differs from the current pilot configuration")
        params, history = restored.params, None
    else:
        if model_dir.exists():
            raise FileExistsError(f"Model directory already exists: {model_dir}")
        key = jax.random.PRNGKey(seed)
        np.random.seed(seed)
        params = model.init(key, x[:BATCH], dt[:BATCH], key)
        print(f"Width {width}; seed {seed}; {len(x)} windows; {epochs} epochs; {jax.devices()}", flush=True)
        params, history = train_model(
            model, params, x, dt, learning_rate=0.001, n_epochs=epochs,
            initial_batch_size=BATCH, min_batch_size=BATCH, initial_n_neg=NEGATIVES,
            max_n_neg=NEGATIVES, buffer_size=epochs + 1,
        )
        if len(history) != epochs or not np.isfinite(history).all():
            raise RuntimeError(f"C3PO completed only {len(history)} finite epochs")

    @jax.jit
    def embed(parameters, x, dt):
        return model.apply(parameters, x, dt, method=model.embed)

    _, train_c = embed(params, x[:32], dt[:32])
    mean_context = np.asarray(train_c[:, HISTORY:]).mean(axis=(0, 1))
    validation = embed_blocks(embed, params, samples, features, primary["validation"])
    test = embed_blocks(embed, params, samples, features, primary["test"])
    wide_mask_test = embed_blocks(embed, params, samples, features, sensitivity["test"])

    analysis = C3poAnalysis(model=model, model_args=config, params=params)
    analysis.z = np.concatenate([b[0] for b in test])
    analysis.c = np.concatenate([b[1] for b in test])
    analysis.t = np.concatenate([b[2] for b in test]) / SAMPLE_RATE_HZ
    if not evaluate_existing:
        analysis.save_model(model_dir)
    reloaded = C3poAnalysis(model_dir=model_dir)
    np.testing.assert_array_equal(reloaded.t, analysis.t)
    # Check serialized weights exactly. GPU kernels can differ slightly between
    # compiled evaluations, so use a numerical tolerance for replayed contexts.
    jax.tree.map(np.testing.assert_array_equal, reloaded.params, params)
    np.testing.assert_allclose(reloaded.z, analysis.z, rtol=5e-3, atol=2e-3)
    np.testing.assert_allclose(reloaded.c, analysis.c, rtol=5e-3, atol=2e-3)
    for name, embedded in (("validation", validation), ("test", test), ("test_wider_mask", wide_mask_test)):
        np.savez(
            model_dir / f"{name}_contexts.npz",
            c=np.concatenate([b[1] for b in embedded]),
            samples=np.concatenate([b[2] for b in embedded]),
            block=np.asarray([(*b[3:], len(b[2])) for b in embedded], dtype=np.int64),
        )
    report = dict(
        width=width, seed=seed, epochs=epochs, windows=len(x), waveform_scale=scale.tolist(), waveform_transform="arcsinh",
        c3po_revision=check_output(["git", "-C", "/home/dabin/code/c3po", "rev-parse", "HEAD"], text=True).strip(),
        split_fractions=[0.7, 0.15, 0.15], trained_events=len(train_rows),
        primary_mask_ms=2, sensitivity_mask_ms=4, warmup_events=HISTORY,
        training_nll=None if history is None else [float(v) for v in history], validation=score(validation, mean_context),
        test=score(test, mean_context), test_wider_mask=score(wide_mask_test, mean_context),
    )
    (model_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("width", type=int)
    parser.add_argument("seed", type=int)
    parser.add_argument("--epochs", type=int, default=36)
    parser.add_argument("--windows", type=int, default=384)
    parser.add_argument("--output", type=Path, default=OUTPUT / "fits")
    parser.add_argument('--evaluate-existing', action='store_true')
    args = parser.parse_args()
    run(args.width, args.seed, args.epochs, args.windows, args.output, args.evaluate_existing)
