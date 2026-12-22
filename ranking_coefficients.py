import json
import math
import numpy as np

from ranking_coeff_params import opt_deg_dic, monotonicity_epsilon, fvr_epsilon, max_ranking_length, wtype_to_n_0_list
from params import n_max_exact


_estimation_results = None

def load_estimation_results():
    global _estimation_results
    if _estimation_results is None:
        dics = []
        for name in ('gamma_dic_dic', 'V_dic_dic', 'pars_dic_dic'):
            with open(f'estimation_results/{name}.json', 'r', encoding='utf8') as json_file:
                dics.append(json.load(json_file))
        _estimation_results = tuple(dics)
    return _estimation_results


def f(x, weight_type, n_0=0):
    n_0 = int(n_0)
    if weight_type == '1':
        return 1 / x
    elif weight_type == '2':
        return 1 / (x + n_0) ** 2
    else:
        raise ValueError(f'Unexpected weight_type: {weight_type}')


def w_calculator(aa, bb, n_0, weight_type='1', weighting_scheme='add'):
    aa_w = np.array([f(x, weight_type=weight_type, n_0=n_0) for x in aa])
    bb_w = np.array([f(x, weight_type=weight_type, n_0=n_0) for x in bb])
    if weighting_scheme == 'add':
        return aa_w + bb_w
    elif weighting_scheme == 'mult':
        return aa_w * bb_w
    else:
        raise ValueError(f"Unexpected weighting_scheme: {weighting_scheme}")


def spearman(aa, bb, w):
    n = len(bb)
    wsum = sum(w)
    aam = sum([w[i] * aa[i] for i in range(n)]) / wsum
    bbm = sum([w[i] * bb[i] for i in range(n)]) / wsum
    ssa = math.sqrt(sum([w[i] * (aa[i] ** 2 - aam ** 2) for i in range(n)]) / wsum)
    ssb = math.sqrt(sum([w[i] * (bb[i] ** 2 - bbm ** 2) for i in range(n)]) / wsum)
    coeff = sum([w[i] * (aa[i] - aam) * (bb[i] - bbm) for i in range(n)]) / (wsum * ssa * ssb)
    return coeff


# def kendall(aa, bb, w):
#     n = len(bb)
#     num = 0
#     den = 0
#     for i in range(0, n):
#         for j in list(range(0, i)) + list(range(i + 1, n)):
#             x = w[i] * w[j]
#             num += x * np.sign((aa[j] - aa[i]) * (bb[j] - bb[i]))
#             den += x        
#     return num / den


def kendall(aa, bb, w):
    aa = np.asarray(aa, dtype=float)
    bb = np.asarray(bb, dtype=float)
    w = np.asarray(w, dtype=float)
    num = 0.0
    den = 0.0
    for i in range(len(aa) - 1):          # unordered pairs i < j (the factor 2 cancels)
        ww = w[i] * w[i + 1:]
        num += np.dot(ww, np.sign(aa[i + 1:] - aa[i]) * np.sign(bb[i + 1:] - bb[i]))
        den += ww.sum()
    return num / den



def gamma_calc(aa, bb, w, coeff_type):
    if coeff_type == 'spearman':
        return spearman(aa, bb=bb, w=w)
    elif coeff_type == 'kendall':
        return kendall(aa, bb=bb, w=w)
    else:
        raise ValueError(f'Unknown coeff_type: {coeff_type}') 


def n_to_x(n):
    return 1 / int(n)


def n_to_x_log(n):
    return 1 / math.log(int(n))


def poly_estimator(n, pars, is_log):
    if is_log:
        x = n_to_x_log(n)
    else:
        x = n_to_x(n)
    return sum([x ** i * pars[i] for i in range(len(pars))])


def x_is_log(wtype, weighting_scheme, y_type='gamma'):
    if y_type == 'gamma':
        if wtype == '1' or weighting_scheme == 'mult':
            return True
        else:
            return False
    else:
        if wtype == '2' and weighting_scheme == 'mult':
            return True
        else:
            return False


def p_params_calc(coeff_type, weighting_scheme, wtype, n_0, n):
    gamma_dic_dic, V_dic_dic, pars_dic_dic = load_estimation_results()
    if n <= n_max_exact:
        gamma_bar = gamma_dic_dic[coeff_type][weighting_scheme][wtype]['gamma_dic_exact'][n_0][str(n)]
        V = V_dic_dic[coeff_type][weighting_scheme][wtype]['V_dic_exact'][n_0][str(n)]
        V_left = V_dic_dic[coeff_type][weighting_scheme][wtype]['V_left_dic_exact'][n_0][str(n)]
    else:
        # calculate gamma_bar
        is_log = pars_dic_dic['gamma'][coeff_type][weighting_scheme][wtype][n_0]['is_log']
        pars = pars_dic_dic['gamma'][coeff_type][weighting_scheme][wtype][n_0]['pars']
        gamma_bar = poly_estimator(n, pars, is_log)
        
        # calculate V
        is_log = pars_dic_dic['V'][coeff_type][weighting_scheme][wtype][n_0]['is_log']
        pars = pars_dic_dic['V'][coeff_type][weighting_scheme][wtype][n_0]['pars']
        V = poly_estimator(n, pars, is_log)
        
        # calculate V_left
        is_log = pars_dic_dic['V_left'][coeff_type][weighting_scheme][wtype][n_0]['is_log']
        pars = pars_dic_dic['V_left'][coeff_type][weighting_scheme][wtype][n_0]['pars']
        V_left = poly_estimator(n, pars, is_log)
    return gamma_bar, V, V_left



def _node_slopes(g0, g1, gamma_bar):
    a, b = 1 + gamma_bar, 1 - gamma_bar
    return np.array([2 * (1 + g0) / a - g1, g1, 2 * (1 - g0) / b - g1])


# ---------------------------------------------------------------------------
# Triangle-based choice of (g_0, g_1)  
#   rule='maxmin'   : maximise min(g'(-1), g'(gamma_bar), g'(1))  (recommended)
#   rule='closest0' : g_0 admissible and closest to 0
#   rule='midpoint' : midpoint of the admissible zero-mean segment
# ---------------------------------------------------------------------------
def g_params_calc(gamma_bar, V, V_left, n, rule='maxmin', tol=1e-12):
    a, b = 1 + gamma_bar, 1 - gamma_bar
    if abs(gamma_bar) < 1e-12 or n == 2:                      # identity: admissible, zero mean
        return 0.0, 1.0, 0.0, 0.0
    V_r = V - V_left
    # E[g(Gamma)] = c0 + c1*g0 + c2*g1   (exact for the quadratic spline)
    c0 = -V_left / a**2 + V_r / b**2
    c1 = 1 - V_left / a**2 - V_r / b**2
    c2 = V_left / a - V_r / b
    norm = np.hypot(c1, c2)
    if norm < tol:
        raise ValueError('E[g] does not depend on (g0, g1): degenerate distribution')
    nvec = np.array([c1, c2]) / norm
    P0 = -c0 / norm * nvec                          # point of the zero-mean line
    d = np.array([-nvec[1], nvec[0]])               # direction of the zero-mean line
    s0 = _node_slopes(P0[0], P0[1], gamma_bar)
    s1 = _node_slopes(P0[0] + d[0], P0[1] + d[1], gamma_bar) - s0
    lo, hi = -np.inf, np.inf                        # admissible segment: all slopes >= 0
    for c, k in zip(s0, s1):
        if abs(k) < tol:
            if c < -tol:
                raise ValueError('Bound consistency error: no admissible zero-mean g')
        elif k > 0:
            lo = max(lo, -c / k)
        else:
            hi = min(hi, -c / k)
    if lo > hi:
        raise ValueError('Bound consistency error: no admissible zero-mean g')
    if rule == 'midpoint':
        t = 0.5 * (lo + hi)
    elif rule == 'closest0':
        t = 0.5 * (lo + hi) if abs(d[0]) < tol else float(np.clip(-P0[0] / d[0], lo, hi))
    elif rule == 'maxmin':
        cands = [lo, hi]
        for i in range(3):
            for j in range(i + 1, 3):
                if abs(s1[i] - s1[j]) > tol:
                    t_ij = (s0[j] - s0[i]) / (s1[i] - s1[j])
                    if lo - 1e-12 <= t_ij <= hi + 1e-12:
                        cands.append(t_ij)
        t = max(cands, key=lambda t: (np.min(s0 + t * s1), -abs(P0[0] + t * d[0])))
    else:
        raise ValueError(f'Unknown rule: {rule}')
    g_0, g_1 = (float(v) for v in P0 + t * d)
    if min(_node_slopes(g_0, g_1, gamma_bar)) <= 0 and rule == 'maxmin':
        raise ValueError('Only boundary solutions exist: g would have a zero node slope')
    g_2 = -(1 + g_0) / a**2 + g_1 / a
    h_2 = (1 - g_0) / b**2 - g_1 / b
    return g_0, g_1, g_2, h_2





def g_calc(gamma, g_0, g_1, g_2, h_2, gamma_bar):
    if gamma < gamma_bar:
        g = g_0 + g_1 * (gamma - gamma_bar) + g_2 * (gamma - gamma_bar) ** 2
    else:
        g = g_0 + g_1 * (gamma - gamma_bar) + h_2 * (gamma - gamma_bar) ** 2
    return g


def validate_rankings(aa, bb):
    n = len(aa)
    if len(bb) != n: raise ValueError('aa and bb should have the same length')
    if n < 2: raise ValueError('rankings must have length >= 2')
    target = np.arange(1, n + 1)
    for r in (aa, bb):
        arr = np.asarray(r)
        if arr.dtype.kind not in 'iuf' or not np.array_equal(np.sort(arr), target):
            raise ValueError('aa and bb must be tie-free rankings using positions 1..n')



def standard_gamma_calc(coeff_type: str, weighting_scheme: str, wtype: int, aa: list, bb: list, n_0: int):
    """
    Compute a standardized gamma value based on ranking correlation and weighting parameters.

    This function calculates the standardized gamma coefficient for two ranking vectors,
    using a specified weighting scheme and correlation type (Spearman or Kendall).
    It validates the configuration and applies weighting and gamma computation accordingly.

    Parameters
    ----------
    coeff_type : {'spearman', 'kendall'}
        Type of rank correlation coefficient to use.
    weighting_scheme : {'add', 'mult'}
        The method used for computing weights: additive or multiplicative.
    wtype : {1, 2}
        An integer identifier for the weight type. wtype=1 corresponds to weighting function $f(i)=1/i$, wtype=2 corresponds to $f(i)=1/(i+n_0)^2$.
    aa : list of float
        First ranking vector. Must be the same length as `bb`.
    bb : list of float
        Second ranking vector. Must be the same length as `aa`.
    n_0 : int
        Parameter that further specifies the weigthing function. Must match allowed values for given `wtype`.

    Returns
    -------
    dict
        A dictionary containing the following keys:
        
        - 'standard_gamma' : float
            The standardized gamma value (final output).
        - 'gamma' : float
            The raw gamma coefficient.
        - 'gamma_avg' : float
            The expected value of gamma.
        - 'V' : float
            The variance of gamma.
        - 'V_left' : float
            Left-side component of the variance of gamma.

    Raises
    ------
    ValueError
        If any parameter is outside the acceptable set of values, or if input lists are mismatched in length.

    Examples
    --------
    >>> standard_gamma_calc(
    ...     coeff_type='spearman',
    ...     weighting_scheme='add',
    ...     wtype=1,
    ...     aa=[1, 2, 3],
    ...     bb=[3, 2, 1],
    ...     n_0=0
    ... )
    {'standard_gamma': ..., 'gamma': ..., 'gamma_avg': ..., 'V': ..., 'V_left': ...}
    """

    if coeff_type not in ('spearman', 'kendall'):
        raise ValueError(f'Unacceptable coeff_type={coeff_type}. Acceptable values are \'spearman\', \'kendall\'')    
    if weighting_scheme not in ('add', 'mult'):
        raise ValueError(f'Unacceptable weighting_scheme={weighting_scheme}. Acceptable values are \'add\', \'mult\'')
    if wtype in (1, 2):
        wtype = str(wtype)
        n_0_list = wtype_to_n_0_list[wtype]
    else:
        raise ValueError(f'Unacceptable wtype={wtype}. Acceptable values are 1, 2')
    n = len(aa)
    validate_rankings(aa, bb)
    # if len(bb) != n:
    #     raise ValueError('aa and bb should have the same length')
    if n_0 in n_0_list:
        n_0 = str(n_0)
    else:
        raise ValueError(f'Unacceptable n_0={n_0}. Acceptable values for n_0 when wtype={wtype} are {n_0_list}')

    is_log_gamma = x_is_log(wtype=wtype, weighting_scheme=weighting_scheme, y_type='gamma')
    is_log_V = x_is_log(wtype=wtype, weighting_scheme=weighting_scheme, y_type='V')
    if is_log_gamma or is_log_V:
        n_max = max_ranking_length[coeff_type]
        if n > n_max:
            raise ValueError(f'Ranking length outside of known range for these parameters. Please choose rankings of length <= {n_max} or change parameters')

    w = w_calculator(aa=aa, bb=bb, n_0=n_0, weight_type=wtype, weighting_scheme=weighting_scheme)
    gamma = gamma_calc(aa=aa, bb=bb, w=w, coeff_type=coeff_type)

    gamma_bar, V, V_left = p_params_calc(coeff_type=coeff_type, weighting_scheme=weighting_scheme, wtype=wtype, n_0=n_0, n=n)
    g_0, g_1, g_2, h_2 = g_params_calc(gamma_bar=gamma_bar, V=V, V_left=V_left, n=n)

    g = float(g_calc(gamma, g_0, g_1, g_2, h_2, gamma_bar))

    out = {
        'standard_gamma': g,
        'gamma': float(gamma),
        'gamma_avg': gamma_bar,
        'V': V,
        'V_left': V_left
    }
    
    return out


