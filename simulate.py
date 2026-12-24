"""Recreate the three synthetic studies without importing or executing archived scripts."""
import argparse
import csv
import json
import math
import sys
import time
from itertools import zip_longest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORLDS = ('iid', 'paired', 'affine', 'null')
PAIRS = ((0, 1), (0, 2), (1, 2))
STUDIES = {'exploration': (93000, 40), 'matched': (180000, 100), 'confirmation': (810000, 100)}
HEADERS = {
    'exploration': 'seed train world budget a b agreement gain_a gain_b',
    'matched': 'seed train world mode budget agreement gain',
    'confirmation': 'seed train world mode budget agreement gain',
    'trace': 'seed train grammar candidate program score best elapsed_s',
}


def tables(rng, n, world):
    # Preserve the initial draw even for affine tables to reproduce the original stream.
    h = rng.integers(0, 2, (n, 8, 8))
    if world == 'paired':
        h[:, 1::2] = h[:, ::2]
    elif world == 'affine':
        points = np.array([[i >> j & 1 for j in range(3)] for i in range(8)])
        h = (rng.integers(0, 2, (n, 8, 3)) @ points.T + rng.integers(0, 2, (n, 8, 1))) % 2
    elif world == 'null':
        h[:] = h[:, :1]
    elif world != 'iid':
        raise ValueError(world)
    return h


def features(h):
    p = h.mean(1)
    z = h - p[:, None, :]
    cov = np.einsum('nhq,nhb->nqb', z, z) / 8
    i = np.arange(8)
    cov[:, i, i] = 0
    q = .1 + .8 * p
    expected = .64 * (cov ** 2).sum(2) / (7 * q * (1 - q))
    x = np.stack([p, 1 - p, np.abs(cov).mean(2), np.ones_like(p)], -1)
    return x, expected


def sample(rng, n, world):
    h = tables(rng, n, world)
    x, expected = features(h)
    target = h[np.arange(n), rng.integers(8, size=n)]
    y = target ^ (rng.random(target.shape) < .1)
    weights = np.where(h == y[:, None, :], .9, .1)
    post = np.einsum('nhq,nhb->nqb', weights, h) / weights.sum(1)[:, :, None]
    prior = x[:, :, 0]
    d = (prior[:, None, :] - target[:, None, :]) ** 2 - (post - target[:, None, :]) ** 2
    i = np.arange(8)
    d[:, i, i] = 0
    return x, d.sum(2) / 7, expected


def draw(rng, depth=3):
    if depth == 0 or rng.random() < .3:
        return int(rng.integers(4))
    return int(rng.integers(3)), draw(rng, depth - 1), draw(rng, depth - 1)


def evaluate(tree, x, grammar):
    if isinstance(tree, int):
        return x[..., tree]
    op, left, right = tree
    u, v = evaluate(left, x, grammar), evaluate(right, x, grammar)
    if grammar == 0:
        return u + v if op == 0 else u - v if op == 1 else u * v
    if grammar == 1:
        return np.minimum(u, v) if op == 0 else np.maximum(u, v) if op == 1 else -abs(u - v)
    return (u + v) / 2 if op == 0 else u * v if op == 1 else u / (1 + abs(v))


def select(tree, x, grammar, jitter):
    return np.argmax(evaluate(tree, x, grammar) + jitter, axis=1)


def train_models(rng, train, budgets, seed, trace):
    models = {}
    ix = np.arange(256)
    for a in range(3):
        x, noisy, exact = sample(rng, 256, train)
        tie = rng.random(noisy.shape) * 1e-9
        start = time.perf_counter()
        bank, actions = [], []
        best = -np.inf
        for k in range(1, 129):
            tree = draw(rng)
            action = select(tree, x, a, tie)
            bank.append(tree)
            actions.append(action)
            if trace:
                score = noisy[ix, action].mean()
                best = max(score, best)
                trace.writerow((seed, train, a, k, repr(tree), score, best, time.perf_counter() - start))
        for mode, utility in enumerate([noisy] if trace else [noisy, exact]):
            scores = utility[ix, np.asarray(actions)].mean(1)
            for b in budgets:
                models[a, mode, b] = bank[np.argmax(scores[:b])]
    return models


def replicate(study, writer, trace=None):
    offset, blocks = STUDIES[study]
    early = study == 'exploration'
    if early != (trace is not None):
        raise ValueError('Only exploration has a training trace')
    n, budgets = (128, [1, 32, 128]) if early else (256, [32, 128])
    for seed in range(blocks):
        rng = np.random.default_rng(offset + seed)
        tests = {w: sample(rng, n, w) for w in WORLDS}
        for train in WORLDS[:3]:
            models = train_models(rng, train, budgets, seed, trace)
            for w, (x, noisy, exact) in tests.items():
                utility = noisy if early else exact
                ties = [rng.random(utility.shape) * 1e-9 for _ in range(3)]
                for mode in range(1 if early else 2):
                    for b in budgets:
                        u = [select(models[a, mode, b], x, a, ties[a]) for a in range(3)]
                        g = [(utility[np.arange(n), act] - utility.mean(1)).mean() for act in u]
                        c = [(u[a] == u[k]).mean() for a, k in PAIRS]
                        if early:
                            for (a, k), value in zip(PAIRS, c):
                                writer.writerow((seed, train, w, b, a, k, value, g[a], g[k]))
                        else:
                            writer.writerow((seed, train, w, mode, b, np.mean(c), np.mean(g)))


def compare(name, dest):
    fields = HEADERS[name].split()
    floats = {'score', 'best', 'gain', 'gain_a', 'gain_b', 'agreement'}
    errors = {key: 0.0 for key in fields if key in floats}
    mismatches = {key: 0 for key in errors}
    with (ROOT / 'data' / (name + '.csv')).open() as ref, (dest / (name + '.csv')).open() as got:
        a, b = csv.DictReader(ref), csv.DictReader(got)
        if a.fieldnames != fields or b.fieldnames != fields:
            raise ValueError(name + ' header mismatch')
        for i, (x, y) in enumerate(zip_longest(a, b), 1):
            if x is None or y is None:
                raise ValueError(name + ' length mismatch')
            for key in fields:
                if key == 'elapsed_s':
                    continue
                if key in floats:
                    diff = abs(float(x[key]) - float(y[key]))
                    if not math.isfinite(diff):
                        raise ValueError('non-finite number')
                    errors[key] = max(errors[key], diff)
                    mismatches[key] += int(diff > 1e-12)
                elif x[key] != y[key]:
                    raise ValueError((name, i, key))
    return dict(rows=i, max_abs_error=errors, outside_tolerance=mismatches)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path, help='New directory only')
    dest = parser.parse_args().output
    dest.mkdir(parents=True, exist_ok=False)
    start, cpu = time.perf_counter(), time.process_time()
    checks = {}
    for study in STUDIES:
        with (dest / (study + '.csv')).open('x', newline='') as f:
            w = csv.writer(f)
            w.writerow(HEADERS[study].split())
            if study == 'exploration':
                with (dest / 'trace.csv').open('x', newline='') as t:
                    trace = csv.writer(t)
                    trace.writerow(HEADERS['trace'].split())
                    replicate(study, w, trace)
                checks['trace'] = compare('trace', dest)
            else:
                replicate(study, w)
        checks[study] = compare(study, dest)
        print(study, checks[study], flush=True)
    passed = not any(any(x['outside_tolerance'].values()) for x in checks.values())
    report = dict(checks=checks, passed=passed, numpy=np.__version__, python=sys.version.split()[0],
                  elapsed_s=time.perf_counter() - start, cpu_s=time.process_time() - cpu)
    (dest / 'comparison.json').write_text(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit('One or more numerical discrepancies. Inspect comparison.json.')


if __name__ == '__main__':
    main()
