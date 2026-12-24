"""Independent expectation calculation plus structural and negative controls."""
import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

import analyse
import simulate as sim


def enumerate_gain(h, j):
    """Average realized gains over all 8 row choices and both possible observations."""
    prior = sum(row.astype(float) for row in h) / 8
    total = 0.0
    for y in (0, 1):
        weights = [9 if row[j] == y else 1 for row in h]
        post = sum(w * row for w, row in zip(weights, h)) / sum(weights)
        for row, weight in zip(h, weights):
            d = (prior - row) ** 2 - (post - row) ** 2
            total += weight / 80 * sum(d[k] for k in range(8) if k != j) / 7
    return total


class Reproduction(unittest.TestCase):
    def test_conditional_expectation(self):
        rng = np.random.default_rng(401)
        for w in sim.WORLDS:
            tables = sim.tables(rng, 24, w)
            _, expected = sim.features(tables)
            resolved = [[enumerate_gain(table, j) for j in range(8)] for table in tables]
            np.testing.assert_allclose(expected, resolved, atol=1e-14, rtol=0)

    def test_identical_rows(self):
        x, sampled, exact = sim.sample(np.random.default_rng(21), 32, 'null')
        self.assertTrue(np.all(sampled == 0) and np.all(exact == 0))
        self.assertTrue(np.all(x[..., 2] == 0))

    def test_divisor_eight(self):
        table = np.array([[0] * 8] * 4 + [[1] * 8] * 4)
        x, exact = sim.features(table[None, :, :])
        self.assertTrue(np.all(x[..., 2] == .25 * 7 / 8))
        np.testing.assert_allclose(exact, .16, atol=1e-15, rtol=0)

    def test_corruption(self):
        p = sim.ROOT / 'data' / 'matched.csv'
        lines = p.read_text().splitlines()
        with tempfile.TemporaryDirectory() as d:
            tmp = Path(d) / 'partial.csv'
            for bad in (lines[:-1], lines + [lines[1]], [s.replace(',null,', ',nan,') for s in lines]):
                tmp.write_text('\n'.join(bad))
                with self.assertRaises(ValueError):
                    analyse.blocks(tmp, False)

    def test_reference_and_decision(self):
        out = analyse.summarize(sim.ROOT / 'data')
        result = analyse.compare(out, sim.ROOT / 'reference')
        self.assertEqual(sum(r['matched_numbers'] for r in result.values()), 120)
        checks = {r['world']: r for r in out['confirmation'] if r['contrast'] == 'interaction'}
        self.assertEqual({w for w, r in checks.items() if r['lo'] > 0}, {'iid', 'affine'})
        for name in ['matched', 'confirmation']:
            self.assertTrue(all(r['delta'] == r['lo'] == r['hi'] == 0 for r in out[name]
                                if r['world'] == 'null' and r['contrast'] == 'expected'))

    def test_trace(self):
        best, clocks = {}, {}
        with (sim.ROOT / 'data' / 'trace.csv').open() as f:
            for i, r in enumerate(csv.DictReader(f), 1):
                key = r['seed'], r['train'], r['grammar']
                score, clock = float(r['score']), float(r['elapsed_s'])
                self.assertTrue(np.isfinite(score) and np.isfinite(clock))
                self.assertGreaterEqual(clock, clocks.get(key, 0))
                self.assertEqual(int(r['candidate']), (i - 1) % 128 + 1)
                clocks[key] = clock
                best[key] = max(best.get(key, -np.inf), score)
                self.assertEqual(float(r['best']), best[key])
        self.assertEqual((len(best), i), (360, 46080))


if __name__ == '__main__':
    unittest.main()
