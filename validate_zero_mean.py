"""
Approximation error of the Monte Carlo + regression estimates, measured out of sample.

For each coefficient / weighting scheme and for ranking lengths n that are NOT in the
training grid, fresh uniform random permutations are drawn (fixed seed) and the mean of
the standardized coefficient g(Gamma) is computed with its Monte Carlo standard error.

Identity checked numerically for every case (hats = fitted values, tildes = sample
moments about the fitted mean):
    mean[g_hat(Gamma)] = - g1*(Gamma_hat - mean(Gamma))
                         + g2*(Vl_tilde - Vl_hat) + h2*(Vr_tilde - Vr_hat)

Usage (run from anywhere):
    python validate_zero_mean.py [repo_dir] [scale]
      repo_dir : folder containing ranking_coefficients.py and estimation_results/
                 (default: the folder of this script)
      scale    : multiplies the number of permutations (default 1; use 0.1 for a quick test,
                 3 or more for tighter Kendall estimates at large n)
Outputs (written next to this script):
    validation_zero_mean.csv   one row per (coefficient, scheme, f, n)
    validation_table.tex       LaTeX table for the manuscript
"""
import csv
import math
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else here
SCALE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
sys.path.insert(0, repo)
os.chdir(repo)                       # estimation_results/ is read with a relative path
import ranking_coefficients as rc    # noqa: E402
from params import q, a_min, a_max_kendall, a_max_spearman  # noqa: E402

SEED = 20261215
SCHEMES = [(ws, wt, n0) for ws in ('add', 'mult') for wt, n0 in ((1, 0), (2, 0), (2, 1), (2, 2))]
# (n, number of permutations)
GRID = {
    'spearman': [(12, 40000), (25, 40000), (60, 40000), (150, 40000), (534, 20000),
                 (2000, 10000), (10000, 4000), (30000, 2000)],
    'kendall': [(12, 40000), (25, 40000), (60, 20000), (150, 8000), (534, 2000),
                (1500, 400), (3000, 300), (9000, 120)],
}
# n ranges used in the LaTeX table
RANGES = [(11, 1000), (1001, 10 ** 7)]


def gammas(B, coeff_type, ws, wt, n0):
    """Raw coefficients between the natural order and each row of B (vectorised)."""
    a = np.arange(1, B.shape[1] + 1, dtype=float)
    fa, fb = rc.f(a, str(wt), n0), rc.f(B, str(wt), n0)
    w = fa + fb if ws == 'add' else fa * fb
    if coeff_type == 'spearman':
        w = w / w.sum(1, keepdims=True)
        am, bm = (w * a).sum(1), (w * B).sum(1)
        cov = (w * a * B).sum(1) - am * bm
        return cov / np.sqrt(((w * a * a).sum(1) - am ** 2) * ((w * B * B).sum(1) - bm ** 2))
    num, den = np.zeros(len(B)), np.zeros(len(B))
    for i in range(B.shape[1] - 1):
        ww = w[:, i:i + 1] * w[:, i + 1:]
        num += (ww * np.sign(B[:, i + 1:] - B[:, i:i + 1])).sum(1)
        den += ww.sum(1)
    return num / den


def main():
    rng = np.random.default_rng(SEED)
    train = {'spearman': {round(q ** a) for a in range(a_min, a_max_spearman + 1)},
             'kendall': {round(q ** a) for a in range(a_min, a_max_kendall + 1)}}
    for coeff_type, grid in GRID.items():
        assert not train[coeff_type] & {n for n, _ in grid}, 'validation n in the training grid'
        assert max(n for n, _ in grid) <= max(train[coeff_type]), 'validation n outside the fitted range'
        for ws, wt, n0 in SCHEMES:       # vectorised coefficients == repository functions
            b = rng.permutation(np.arange(1, 14))
            ref = rc.standard_gamma_calc(coeff_type, ws, wt, list(range(1, 14)), b, n0)['gamma']
            assert abs(ref - gammas(b[None, :].astype(float), coeff_type, ws, wt, n0)[0]) < 1e-10

    rows = []
    for coeff_type, grid in GRID.items():
        for ws, wt, n0 in SCHEMES:
            for n, m in grid:
                m = max(50, int(round(m * SCALE)))
                chunk, xs, done = max(1, int(2e7 // n)), [], 0
                while done < m:
                    k = min(chunk, m - done)
                    B = np.argsort(rng.random((k, n)), axis=1) + 1.0   # uniform random permutations
                    xs.append(gammas(B, coeff_type, ws, wt, n0))
                    done += k
                x = np.concatenate(xs)
                gb, V, Vl = rc.p_params_calc(coeff_type, ws, str(wt), str(n0), n)
                g0, g1, g2, h2 = rc.g_params_calc(gamma_bar=gb, V=V, V_left=Vl, n=n)
                d = x - gb
                left = x < gb
                g = np.where(left, g0 + g1 * d + g2 * d * d, g0 + g1 * d + h2 * d * d)
                Vl_t, Vr_t = (d * d * left).mean(), (d * d * ~left).mean()
                t_mean = -g1 * (gb - x.mean())
                t_left, t_right = g2 * (Vl_t - Vl), h2 * (Vr_t - (V - Vl))
                assert abs(g.mean() - (t_mean + t_left + t_right)) < 1e-9     # error-propagation identity
                se = g.std(ddof=1) / math.sqrt(m)
                rows.append(dict(
                    coeff=coeff_type, scheme=ws, f='1/i' if wt == 1 else f'1/(i+{n0})^2', n=n, n_perm=m,
                    mean_raw=x.mean(), fitted_mean=gb, err_fitted_mean=gb - x.mean(),
                    se_mean_raw=x.std(ddof=1) / math.sqrt(m), V_sample=x.var(), V_fitted=V,
                    mean_std=g.mean(), se_mean_std=se, sd_std=g.std(ddof=1),
                    term_mean=t_mean, term_left=t_left, term_right=t_right,
                    min_slope=float(rc._node_slopes(g0, g1, gb).min())))
                print(f"{coeff_type:8} {ws:4} {rows[-1]['f']:10} n={n:6d} m={m:6d}  E[g]={g.mean():+.4f} "
                      f"(se {se:.4f})  fitted-mean error={gb - x.mean():+.4f}", flush=True)

    with open(os.path.join(here, 'validation_zero_mean.csv'), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)

    # ---- LaTeX table: worst case over the weighting functions f and over n in each range ----
    lines = []
    for coeff_type in GRID:
        for ws in ('add', 'mult'):
            for lo, hi in RANGES:
                sel = [r for r in rows if r['coeff'] == coeff_type and r['scheme'] == ws and lo <= r['n'] <= hi]
                if not sel:
                    continue
                worst = max(sel, key=lambda r: abs(r['mean_std']))
                lines.append(' & '.join([
                    coeff_type.title(), 'additive' if ws == 'add' else 'multiplicative',
                    f"${min(r['n'] for r in sel)}$--${max(r['n'] for r in sel)}$",
                    f"${max(abs(r['err_fitted_mean']) for r in sel):.3f}$",
                    f"${abs(worst['mean_std']):.3f}$", f"${worst['se_mean_std']:.3f}$",
                    f"${min(r['sd_std'] for r in sel):.2f}$--${max(r['sd_std'] for r in sel):.2f}$",
                ]) + r' \\')
    table = '\n'.join(lines)
    with open(os.path.join(here, 'validation_table.tex'), 'w') as fh:
        fh.write(table + '\n')
    share = np.median([abs(r['term_mean']) / (abs(r['term_mean']) + abs(r['term_left']) + abs(r['term_right']))
                       for r in rows])
    print('\nRows for the LaTeX table (also saved in validation_table.tex):\n' + table)
    print(f'\nMedian share of the mean term in the error decomposition: {100 * share:.0f}%')
    print(f"Overall: max |E[g]| = {max(abs(r['mean_std']) for r in rows):.4f}; "
          f"null SD of g between {min(r['sd_std'] for r in rows):.3f} and {max(r['sd_std'] for r in rows):.3f}")


if __name__ == '__main__':
    main()
