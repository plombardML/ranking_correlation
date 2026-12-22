"""
Comparison of the proposed standardization with simpler alternatives.

Part A - piecewise-linear calibration (breakpoint at the mean, g' discontinuous):
    g_PL(x) = g0 + (1+g0)/(1+Gbar) (x-Gbar)  for x <  Gbar
            = g0 + (1-g0)/(1-Gbar) (x-Gbar)  for x >= Gbar,
    g0 = -Gbar*Delta / (1 - Gbar^2 - Delta),   Delta = E|Gamma - Gbar|,
    admissible (increasing) iff Delta < 1 - |Gbar|.
  Its minimum slope is compared with that of the proposed (max-min) transformation.
  Delta is exact for n <= N_EXACT (full enumeration) and estimated by Monte Carlo otherwise.

Part B - effect of the rule used to choose (g0, g1) on the segment S:
    'maxmin' (paper), 'midpoint' of S, 'closest0' (admissible g0 closest to 0).
  Reported: sup over [-1,1] of |g_rule(x) - g_maxmin(x)| and the minimum slope of each rule.

Usage:  python compare_calibrations.py [repo_dir]
Outputs (next to this script): comparison_pl.csv, comparison_rules.csv, and a summary on screen.
Runtime: a few minutes.
"""
import csv
import itertools
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
repo = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else here
sys.path.insert(0, repo)
os.chdir(repo)
import ranking_coefficients as rc                      # noqa: E402
from ranking_coeff_params import max_ranking_length    # noqa: E402

SEED = 20261220
N_EXACT = 8                                            # full enumeration up to this n
SCHEMES = [(ct, ws, wt, n0) for ct in ('spearman', 'kendall') for ws in ('add', 'mult')
           for wt, n0 in ((1, 0), (2, 0), (2, 1), (2, 2))]
# Monte Carlo lengths for Part A: (n, number of permutations)
MC_GRID = {'spearman': [(12, 20000), (25, 20000), (60, 20000), (150, 20000), (534, 10000),
                        (2000, 5000), (10000, 2000), (30000, 1000)],
           'kendall': [(12, 20000), (25, 20000), (60, 10000), (150, 4000), (534, 1000), (1500, 300)]}
XS = np.linspace(-1, 1, 4001)


def gammas(B, coeff_type, ws, wt, n0):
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


def g_quad(x, pars, gb):
    g0, g1, g2, h2 = pars
    d = x - gb
    return np.where(x < gb, g0 + g1 * d + g2 * d * d, g0 + g1 * d + h2 * d * d)


def g_pl(x, g0, gb):
    d = x - gb
    return np.where(x < gb, g0 + (1 + g0) / (1 + gb) * d, g0 + (1 - g0) / (1 - gb) * d)


def fname(wt, n0):
    return '1/i' if wt == 1 else f'1/(i+{n0})^2'


def part_a(rng):
    rows = []
    for ct, ws, wt, n0 in SCHEMES:
        cases = [(n, None) for n in range(3, N_EXACT + 1)] + MC_GRID[ct]
        for n, m in cases:
            if m is None:
                B = np.array(list(itertools.permutations(range(1, n + 1))), dtype=float)
            else:
                B = np.argsort(rng.random((m, n)), axis=1) + 1.0
            x = np.concatenate([gammas(B[i:i + max(1, int(2e7 // n))], ct, ws, wt, n0)
                                for i in range(0, len(B), max(1, int(2e7 // n)))])
            gb, V, Vl = rc.p_params_calc(ct, ws, str(wt), str(n0), n)
            delta = np.abs(x - gb).mean()
            pars = rc.g_params_calc(gamma_bar=gb, V=V, V_left=Vl, n=n)
            s_mm = rc._node_slopes(pars[0], pars[1], gb)
            admissible = delta < 1 - abs(gb)
            g0_pl = -gb * delta / (1 - gb ** 2 - delta)
            s_pl = np.array([(1 + g0_pl) / (1 + gb), (1 - g0_pl) / (1 - gb)])
            rows.append(dict(
                coeff=ct, scheme=ws, f=fname(wt, n0), n=n, exact=m is None,
                gamma_bar=gb, delta=delta, pl_admissible=bool(admissible),
                g0_maxmin=pars[0], g0_pl=g0_pl,
                smin_maxmin=s_mm.min(), smax_maxmin=s_mm.max(),
                smin_pl=s_pl.min(), smax_pl=s_pl.max(), slope_jump_pl=s_pl.max() / s_pl.min(),
                gain=s_mm.min() / s_pl.min() - 1,
                sd_maxmin=g_quad(x, pars, gb).std(), sd_pl=g_pl(x, g0_pl, gb).std(),
                mean_pl=g_pl(x, g0_pl, gb).mean()))
        print(f'  part A done: {ct} {ws} {fname(wt, n0)}', flush=True)
    return rows


def part_b():
    rows = []
    for ct, ws, wt, n0 in SCHEMES:
        nmax = max_ranking_length[ct]
        ns = list(range(3, 11)) + sorted({int(round(1.3 ** k)) for k in range(10, 60)
                                          if 11 <= round(1.3 ** k) <= nmax} | {nmax})
        for n in ns:
            gb, V, Vl = rc.p_params_calc(ct, ws, str(wt), str(n0), n)
            p = {rule: rc.g_params_calc(gamma_bar=gb, V=V, V_left=Vl, n=n, rule=rule) for rule in ('maxmin', 'midpoint', 'closest0')}
            s = {rule: rc._node_slopes(p[rule][0], p[rule][1], gb).min() for rule in p}
            ref = g_quad(XS, p['maxmin'], gb)
            rows.append(dict(
                coeff=ct, scheme=ws, f=fname(wt, n0), n=n,
                g0_maxmin=p['maxmin'][0], g0_midpoint=p['midpoint'][0], g0_closest0=p['closest0'][0],
                smin_maxmin=s['maxmin'], smin_midpoint=s['midpoint'], smin_closest0=s['closest0'],
                sup_diff_midpoint=np.abs(g_quad(XS, p['midpoint'], gb) - ref).max(),
                sup_diff_closest0=np.abs(g_quad(XS, p['closest0'], gb) - ref).max()))
    return rows


def save(rows, name):
    with open(os.path.join(here, name), 'w', newline='') as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)


def where(r):
    return f"{r['coeff']} {r['scheme']} {r['f']} n={r['n']}"


def main():
    rng = np.random.default_rng(SEED)
    A, B = part_a(rng), part_b()
    save(A, 'comparison_pl.csv')
    save(B, 'comparison_rules.csv')

    print('\n=== A. Proposed transformation vs piecewise-linear calibration ===')
    print(f"cases: {len(A)};  piecewise-linear admissible in {sum(r['pl_admissible'] for r in A)} of them")
    gains = sorted(A, key=lambda r: r['gain'])
    print(f"gain in minimum slope (proposed / PL - 1): min {100 * gains[0]['gain']:.1f}% ({where(gains[0])}), "
          f"median {100 * np.median([r['gain'] for r in A]):.1f}%, "
          f"max {100 * gains[-1]['gain']:.0f}% ({where(gains[-1])})")
    print(f"cases where the proposed minimum slope is larger: {sum(r['gain'] > 0 for r in A)} of {len(A)}")
    for ct in ('spearman', 'kendall'):
        for ws in ('add', 'mult'):
            for quad in (False, True):
                sel = [r for r in A if r['coeff'] == ct and r['scheme'] == ws and (r['f'] != '1/i') == quad]
                print(f"   {ct:8} {ws:4} {'1/(i+n0)^2' if quad else '1/i':10}: gain "
                      f"{100 * min(r['gain'] for r in sel):5.1f}% to {100 * max(r['gain'] for r in sel):5.0f}%;  "
                      f"min slope proposed {min(r['smin_maxmin'] for r in sel):.2f}, PL {min(r['smin_pl'] for r in sel):.2f}")
    j = max(A, key=lambda r: r['slope_jump_pl'])
    print(f"PL slope ratio across the breakpoint: median {np.median([r['slope_jump_pl'] for r in A]):.1f}, "
          f"max {j['slope_jump_pl']:.1f} ({where(j)})")
    print(f"largest slope: proposed up to {max(r['smax_maxmin'] for r in A):.1f}, PL up to {max(r['smax_pl'] for r in A):.1f}")
    print(f"null SD of the calibrated coefficient, proposed / PL: "
          f"{min(r['sd_maxmin'] / r['sd_pl'] for r in A):.2f} to {max(r['sd_maxmin'] / r['sd_pl'] for r in A):.2f}")
    print(f"check: max |mean of g_PL| over exact cases = {max(abs(r['mean_pl']) for r in A if r['exact']):.1e}")

    print('\n=== B. Effect of the selection rule for (g0, g1) ===')
    print(f'cases: {len(B)}')
    for rule in ('midpoint', 'closest0'):
        w = max(B, key=lambda r: r[f'sup_diff_{rule}'])
        print(f"{rule:9}: sup|g - g_maxmin|  median {np.median([r[f'sup_diff_{rule}'] for r in B]):.3f}, "
              f"max {w[f'sup_diff_{rule}']:.3f} ({where(w)});  minimum slope between "
              f"{min(r[f'smin_{rule}'] for r in B):.3f} and {max(r[f'smin_{rule}'] for r in B):.3f}")
    print(f"maxmin   : minimum slope between {min(r['smin_maxmin'] for r in B):.3f} and {max(r['smin_maxmin'] for r in B):.3f}")
    flat = sum(r['smin_closest0'] < 1e-6 for r in B)
    zero = sum(abs(r['g0_closest0']) < 1e-9 for r in B)
    print(f"closest0 : g0 = 0 admissible in {zero} of {len(B)} cases; "
          f"vanishing slope (endpoint of S) in {flat} of {len(B)} cases")


if __name__ == '__main__':
    main()
