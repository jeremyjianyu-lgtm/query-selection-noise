"""Validate the full factorial grids and calculate paired, block-level estimates."""
import argparse
import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
WORLDS = ('iid', 'paired', 'affine', 'null')
PAIRS = ((0, 1), (0, 2), (1, 2))
NAMES = ('exploration', 'matched', 'confirmation')
TOL = 1e-12


def records(path):
    with path.open(encoding='utf-8', newline='') as f:
        yield from csv.DictReader(f)


def blocks(path, early):
    n = 40 if early else 100
    levels = [1, 32, 128] if early else [32, 128]
    cells = list(product(range(n), WORLDS[:3], WORLDS, [0] if early else [0, 1], levels))
    required = set(product(cells, PAIRS if early else [None]))
    shape = (n, 3, 4, 1 if early else 2, len(levels), 3 if early else 1, 2)
    values = np.empty(shape)
    for r in records(path):
        s, t, w, b = int(r['seed']), r['train'], r['world'], int(r['budget'])
        mode = 0 if early else int(r['mode'])
        pair = (int(r['a']), int(r['b'])) if early else None
        key = ((s, t, w, mode, b), pair)
        if key not in required:
            raise ValueError(('duplicate or unexpected', key))
        required.remove(key)
        c = float(r['agreement'])
        g = (float(r['gain_a']) + float(r['gain_b'])) / 2 if early else float(r['gain'])
        resolution = 128 if early else 768
        if not (0 <= c <= 1 and abs(c * resolution - round(c * resolution)) <= TOL
                and np.isfinite(g) and (w != 'null' or g == 0)):
            raise ValueError(('invalid measure', key))
        values[s, WORLDS.index(t), WORLDS.index(w), mode, levels.index(b),
               PAIRS.index(pair) if early else 0] = c, g
    if required:
        raise ValueError('missing cells')
    # retain the seed, world, scoring mode, budget and metric axes
    return values.mean(axis=(1, 5))


def estimate(d, index, family):
    alpha = .025 / family
    lo, hi = np.quantile(d[index].mean(1), [alpha, 1 - alpha], method='linear')
    return dict(delta=float(d.mean()), lo=float(lo), hi=float(hi))


def summarize(data):
    out = {k: [] for k in (*NAMES, 'utility')}
    ix40 = np.random.default_rng(246).integers(40, size=(20000, 40))
    ix100 = np.random.default_rng(55).integers(100, size=(10000, 100))
    # Explicitly new sensitivity run. The historical utility script was not provided.
    ux = np.random.default_rng(20261224).integers(100, size=(20000, 100))
    for name in NAMES:
        x = blocks(data / (name + '.csv'), name == 'exploration')
        for i, w in enumerate(WORLDS):
            if name == 'exploration':
                for j, metric in enumerate(['agreement', 'gain']):
                    a, b = x[:, i, 0, 1, j], x[:, i, 0, 2, j]
                    out[name].append(dict(world=w, metric=metric, mean32=float(a.mean()),
                                          mean128=float(b.mean()), **estimate(b - a, ix40, 8)))
                continue
            delta = x[:, i, :, 1, :] - x[:, i, :, 0, :]
            noisy, expected = delta[:, 0, 0], delta[:, 1, 0]
            for k, d in [('noisy', noisy), ('expected', expected), ('interaction', expected - noisy)]:
                out[name].append(dict(world=w, contrast=k, **estimate(d, ix100, 12)))
            if name == 'matched':
                for m in (0, 1):
                    out['utility'].append(dict(world=w, mode=m, **estimate(delta[:, m, 1], ux, 8)))
    return out


def compare(out, refs):
    report = {}
    for name, rows in out.items():
        group = {'exploration': 'metric', 'utility': 'mode'}.get(name, 'contrast')
        def key(r):
            return r['world'], str(r[group])
        fn = 'utility_historical' if name == 'utility' else name
        old = list(records(refs / (fn + '.csv')))
        ref = {key(r): r for r in old}
        if len(old) != len(ref) or set(ref) != {key(r) for r in rows}:
            raise ValueError(name + ' missing or repeated summary')
        diffs = []
        alt = []
        for row in rows:
            x = ref[key(row)]
            for col in row:
                if col not in ['world', group]:
                    label = 'gain_delta' if name == 'utility' and col == 'delta' else col
                    diff = abs(row[col] - float(x[label]))
                    if not np.isfinite(diff):
                        raise ValueError('non-finite reference value')
                    if name == 'utility' and col in ('lo', 'hi'):
                        alt.append(diff)
                    else:
                        diffs.append(diff)
        report[name] = dict(contrasts=len(rows), matched_numbers=len(diffs), max_abs_diff=max(diffs))
        if alt:
            report[name].update(new_interval_endpoints=len(alt), max_change=max(alt))
        if max(diffs) > TOL:
            raise ValueError((name, max(diffs)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=ROOT / 'data')
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    out = summarize(args.data)
    report = compare(out, ROOT / 'reference')
    print(json.dumps(report, indent=2))
    if args.out:
        args.out.mkdir(parents=True, exist_ok=False)
        for name, rows in out.items():
            with (args.out / (name + '.csv')).open('x', newline='') as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
        (args.out / 'validation.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
