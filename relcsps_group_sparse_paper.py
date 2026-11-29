# -*- coding: utf-8 -*-
"""Section 6.2: exact group-LASSO at kappa=30, 1e3, 1e4 and 1e6.
The original formal solvers, tuning grids, stable gap evaluation and timing are retained.
Only manuscript objective-gap figures are exported: assets/figure-06.pdf (iterations)
and assets/figure-05.pdf (time), with matching PNG previews.
Usage: python relcsps_group_sparse_paper.py
Replot: python relcsps_group_sparse_paper.py --replot-from OLD_RESULT_DIR
The legacy mu_damp parametrization is retained; mu_article=sqrt(mu_damp).
"""

import json
import math
import os
import platform
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
os.environ.setdefault('MPLCONFIGDIR', os.path.join(tempfile.gettempdir(), 'relcsps_matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Journal artwork settings. Kept in this file so the script is standalone.
from matplotlib.ticker import MaxNLocator, ScalarFormatter, NullFormatter
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.labelsize": 10, "axes.titlesize": 10,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5, "axes.linewidth": 1.0,
    "lines.linewidth": 1.5, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.facecolor": "white", "axes.unicode_minus": False,
})
PLOT_STYLE = {
    'Relativistic-CSPS': {'linestyle': '-',  'marker': '^', 'linewidth': 2.6, 'zorder': 22},
    'FISTA':     {'linestyle': '-',  'marker': None, 'linewidth': 1.7, 'zorder': 5},
    'FISTA-BT':  {'linestyle': '--', 'marker': None, 'linewidth': 1.7, 'zorder': 6},
    'ADLR-FISTA':{'linestyle': '-.', 'marker': None, 'linewidth': 1.7, 'zorder': 8},
    'Free-FISTA':{'linestyle': ':',  'marker': None, 'linewidth': 1.9, 'zorder': 7},
    'ADMM':      {'linestyle': '-',  'marker': None, 'linewidth': 1.7, 'zorder': 4},
}


def _plot_kwargs(name: str, n: int):
    st = PLOT_STYLE.get(name, {})
    markevery = max(1, n // 14)
    return {
        'linestyle': st.get('linestyle', '-'),
        'marker': st.get('marker', None),
        'markevery': markevery if st.get('marker', None) else None,
        'markersize': 4.5 if st.get('marker', None) else None,
        'linewidth': st.get('linewidth', 1.7),
        'zorder': st.get('zorder', 5),
    }


def _paper_style(name, n=0):
    """Preserve the uploaded script's original colors, lines and markers."""
    return _plot_kwargs(name, n)

def _paper_axis(ax, *, gap=False):
    ax.grid(True, which="major", alpha=0.22, linewidth=0.6)
    ax.tick_params(direction="out", width=1.0)
    if gap:
        ax.set_yscale("log")
        ax.set_ylim(bottom=3e-15)
    if ax.get_xlabel() == "Iteration":
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, min_n_ticks=3))
    elif ax.get_xlabel() == "Time (s)":
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        formatter = ScalarFormatter(useMathText=True)
        formatter.set_powerlimits((-3, 4))
        ax.xaxis.set_major_formatter(formatter)


def _paper_legend(fig, axes, ncol=3, top=0.83):
    axes = np.asarray(axes, dtype=object).ravel()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=ncol,
               frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=1.2, h_pad=1.2)


def _save_paper_figure(fig, path):
    """Export original vector artists, plus a 300 dpi preview of the same figure."""
    stem = os.path.splitext(os.fspath(path))[0]
    directory = os.path.dirname(os.path.abspath(stem))
    os.makedirs(directory, exist_ok=True)
    for extension in ("pdf", "png"):
        fd, temporary = tempfile.mkstemp(prefix="._paper_", suffix="." + extension, dir=directory)
        os.close(fd)
        try:
            options = {"dpi": 300} if extension == "png" else {}
            fig.savefig(temporary, format=extension, bbox_inches="tight", facecolor="white", **options)
            if os.path.getsize(temporary) == 0:
                raise OSError(f"Empty {extension.upper()} export for {stem}")
            os.replace(temporary, stem + "." + extension)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)
    plt.close(fig)
    return stem + ".pdf"

from matplotlib.ticker import FixedLocator, LogFormatterMathtext

plt.rcParams['axes.unicode_minus'] = False

Array = np.ndarray

# Plotting floors for log-scale curves.
PROTOCOL_VERSION = 'RELCSPS_PAPER_V6_4_GROUP_SPARSE_A2_INDEPENDENT_DAMPING'
RELEASE_SCRIPT = 'relcsps_group_sparse_paper.py'
GAP_FLOOR = 1e-14
TUNING_FLOOR = 1e-12
ERR_FLOOR = 1e-14

# Curves are clipped at 1e-14, while the displayed axis extends slightly
# lower so the clipped tail does not sit on the bottom frame.  The explicit
# major ticks reproduce the paper style: 10^-1, 10^-3, ..., 10^-13.
DISPLAY_Y_MIN = 3e-15
DISPLAY_Y_TICKS = tuple(10.0 ** exponent for exponent in (-1, -3, -5, -7, -9, -11, -13))

# Shared paper-final grids match the LASSO experiment where the parameters
# have the same meaning.  The group-sparse delta_rel tail below is the only
# problem-family-specific boundary extension; endpoints are audit sentinels.
CSPS_TAU_MULT_GRID = [0.50, 1.00, 1.50, 2.00, 3.00, 4.00, 5.00,
                      6.00, 8.00, 10.00, 12.00, 16.00, 20.00]
CSPS_MU_DAMP_GRID = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0]
# A2: these are candidates for the algorithmic damping nu (legacy code key
# mu_damp), distinct from the objective's certified curvature mu_F_cert.
# The former upper endpoint 1e4 won in the stiff sweep.  Fixed-protocol
# bracketing showed that kappa=1e6 moves to 3e4 when that point is exposed,
# while the best candidate at 3e5 is already worse in every affected case.
# The short geometric tail therefore makes all observed winners interior.
# This is boundary remediation only: no problem, score, horizon, baseline or
# prox-coupling choice is changed, and the same grid is used for every case.
CSPS_DELTA_REL_GRID = [1e-10, 1e-8, 1e-6, 1e-2, 1.0, 100.0,
                       1e4, 3e4, 1e5, 3e5]
FISTA_L0_OVER_L_GRID = [1e-5, 1e-4, 1e-3, 0.003, 0.01, 0.03,
                        0.10, 0.30, 1.0, 3.0, 10.0, 30.0, 100.0]
ADLR_RATIO_GRID = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0,
                   16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0]
FREE_RHO_GRID = [0.75, 0.80, 0.85, 0.90]
FREE_DELTA_GRID = [0.90, 0.95, 0.99, 0.995, 0.999]
EXACT_ADMM_RHO_OVER_L_GRID = [
    1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 2e-2, 3e-2, 5e-2,
    7.5e-2, 1e-1, 1.5e-1, 2e-1, 3e-1, 5e-1, 7.5e-1,
    1.0, 1.5, 2.0, 5.0, 10.0, 30.0,
]

ALGORITHM_REFERENCES = {
    'FISTA': 'Beck and Teboulle, SIAM J. Imaging Sci., 2009, doi:10.1137/080716542',
    'FISTA-BT': 'Aujol et al., SIAM J. Optimization, 2024, FISTA-adaBT / Algorithm 1',
    'ADLR-FISTA': 'Aujol, Dossal, Labarriere and Rondepierre, JOTA, 2025, FISTA Restart Using an Automatic Estimation of the Growth Parameter',
    'Free-FISTA': 'Aujol et al., SIAM J. Optimization, 2024, doi:10.1137/23M158961X',
    'ADMM': 'Boyd et al., Foundations and Trends in Machine Learning, 2011',
    'Relativistic-CSPS': 'Proposed method in the accompanying paper',
}

# The main curves use a cancellation-free objective-gap formula.  Therefore a
# fixed 1e-14 display floor is meaningful even when F(x_star) has a large
# nonzero offset.  The floor is visualization-only: values below it mean
# "at or below the displayed accuracy", not that the algorithm was modified.
def gap_floor_for_plot(f_star: float) -> float:
    del f_star  # retained in the signature for backward compatibility
    return float(GAP_FLOOR)



# ---------------------------------------------------------------------
# basic helpers
# ---------------------------------------------------------------------

def set_seed(seed: int = 0) -> np.random.Generator:
    np.random.seed(seed)
    return np.random.default_rng(seed)


def prox_l1(x: Array, lam: float) -> Array:
    return np.sign(x) * np.maximum(np.abs(x) - lam, 0.0)


def group_l2_norm(x: Array, groups: List[Array]) -> float:
    return float(sum(np.linalg.norm(x[g]) for g in groups))


def prox_group_l1(x: Array, lam: float, groups: List[Array]) -> Array:
    z = x.copy()
    for g in groups:
        vg = z[g]
        nrm = np.linalg.norm(vg)
        if nrm <= lam:
            z[g] = 0.0
        else:
            z[g] = (1.0 - lam / (nrm + 1e-15)) * vg
    return z


def support_metrics(x: Array, x_true: Array, tol: float = 1e-8) -> Dict[str, float]:
    pred = np.flatnonzero(np.abs(x) > tol)
    truth = np.flatnonzero(np.abs(x_true) > tol)
    pred_set, truth_set = set(pred.tolist()), set(truth.tolist())
    tp = len(pred_set & truth_set)
    fp = len(pred_set - truth_set)
    fn = len(truth_set - pred_set)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-15)
    return {
        'nnz': int(len(pred_set)),
        'support_precision': float(prec),
        'support_recall': float(rec),
        'support_f1': float(f1),
    }


def group_support_metrics(x: Array, x_true: Array, groups: List[Array], tol: float = 1e-8) -> Dict[str, float]:
    pred = {i for i, g in enumerate(groups) if np.linalg.norm(x[g]) > tol}
    truth = {i for i, g in enumerate(groups) if np.linalg.norm(x_true[g]) > tol}
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-15)
    return {
        'active_groups_pred': int(len(pred)),
        'active_groups_true': int(len(truth)),
        'group_precision': float(prec),
        'group_recall': float(rec),
        'group_f1': float(f1),
    }


def rel_error(x: Array, x_true: Optional[Array]) -> float:
    if x_true is None:
        return float('nan')
    denom = float(np.linalg.norm(x_true))
    if denom == 0.0:
        return float(np.linalg.norm(x - x_true))
    return float(np.linalg.norm(x - x_true) / denom)




def rho_timevarying(mu_damp: float, t0: float, t1: float) -> float:
    t0 = max(t0, 1e-12)
    t1 = max(t1, t0 + 1e-15)
    if mu_damp <= 1e-15:
        return (t0 / t1) ** 3
    a = math.sqrt(mu_damp)
    def log_sinh_pos(x: float) -> float:
        if x < 20.0:
            return math.log(max(math.sinh(x), 1e-300))
        return x-math.log(2.0)+math.log1p(-math.exp(-2.0*x))
    return float(math.exp(3.0*(log_sinh_pos(a*t0)-log_sinh_pos(a*t1))))




# ---------------------------------------------------------------------
# structured SPD operator: H = diag(d) + beta * U U^T
# ---------------------------------------------------------------------

class LowRankSPD:
    def __init__(self, diag: Array, U: Array, beta: float):
        self.diag = np.asarray(diag, dtype=float)
        self.U = np.asarray(U, dtype=float)
        self.beta = float(beta)
        self.n = self.diag.size
        self.rank = self.U.shape[1] if self.U.ndim == 2 else 0
        self._cache: Dict[float, Tuple[Array, Array]] = {}

    def matvec(self, x: Array) -> Array:
        y = self.diag * x
        if self.rank > 0 and abs(self.beta) > 0.0:
            y = y + self.beta * (self.U @ (self.U.T @ x))
        return y

    def solve(self, rhs: Array, shift: float = 0.0) -> Array:
        """Solve (H + shift I) x = rhs by Woodbury."""
        ds = self.diag + shift
        inv_ds = 1.0 / np.maximum(ds, 1e-18)
        if self.rank == 0 or abs(self.beta) <= 0.0:
            return inv_ds * rhs

        key = float(shift)
        if key not in self._cache:
            DinvU = inv_ds[:, None] * self.U
            small = (1.0 / max(self.beta, 1e-18)) * np.eye(self.rank) + self.U.T @ DinvU
            small_inv = np.linalg.inv(small)
            self._cache[key] = (inv_ds, small_inv)
        else:
            inv_ds, small_inv = self._cache[key]

        Dinv_rhs = inv_ds * rhs
        corr = DinvU = inv_ds[:, None] * self.U
        mid = small_inv @ (self.U.T @ Dinv_rhs)
        return Dinv_rhs - corr @ mid

    def quadratic_centered(self, x: Array, c: Array) -> float:
        d = x - c
        return 0.5 * float(d @ self.matvec(d))

    def power_L(self, seed: int = 0, iters: int = 120) -> float:
        rng = np.random.default_rng(seed)
        v = rng.normal(size=self.n)
        v /= np.linalg.norm(v) + 1e-15
        for _ in range(iters):
            w = self.matvec(v)
            nw = np.linalg.norm(w)
            if nw <= 1e-15:
                return 0.0
            v = w / nw
        return float(v @ self.matvec(v))

    def min_diag(self) -> float:
        return float(np.min(self.diag))


def make_lowrank_spd(n: int, cond: float, rank: int, beta: float, seed: int) -> LowRankSPD:
    if not np.isfinite(cond) or cond < 1.0 or not np.isfinite(beta) or beta < 0.0:
        raise ValueError('A2 curvature certification requires cond>=1 and beta>=0.')
    rng = np.random.default_rng(seed)
    diag = np.geomspace(1.0 / cond, 1.0, num=n)
    rng.shuffle(diag)
    if rank > 0:
        U = rng.normal(size=(n, rank))
        U, _ = np.linalg.qr(U)
    else:
        U = np.zeros((n, 0))
    return LowRankSPD(diag=diag, U=U, beta=beta)


def exact_spectrum_stats(H: LowRankSPD) -> Dict[str, float]:
    """Compute exact eigenvalue statistics for the diagonal+low-rank H.

    The problem sizes in this benchmark are at most 1024, so a dense eigvalsh
    is acceptable and makes the reported condition numbers unambiguous.
    """
    M = np.diag(H.diag)
    if H.rank > 0 and abs(H.beta) > 0.0:
        M = M + H.beta * (H.U @ H.U.T)
    eigs = np.linalg.eigvalsh(M)
    lam_min = float(max(eigs[0], 0.0))
    lam_max = float(eigs[-1])
    cond = float(lam_max / max(lam_min, 1e-300))
    return {
        'lambda_min_exact': lam_min,
        'lambda_max_exact': lam_max,
        'condition_number_exact': cond,
    }


# ---------------------------------------------------------------------
# exact problem class
# ---------------------------------------------------------------------

@dataclass
class ExactCompositeProblem:
    name: str
    dim: int
    H: LowRankSPD
    c: Array
    lam: float
    h_name: str
    prox_h: Callable[[Array, float], Array]
    h: Callable[[Array], float]
    x_star: Array
    x0: Array
    metadata: Dict[str, object] = field(default_factory=dict)

    def g(self, x: Array) -> float:
        return self.H.quadratic_centered(x, self.c)

    def grad_g(self, x: Array) -> Array:
        return self.H.matvec(x - self.c)

    def obj(self, x: Array) -> float:
        return self.g(x) + self.h(x)

    @property
    def L(self) -> float:
        return self.metadata['L']

    @property
    def f_star(self) -> float:
        return self.metadata['f_star']


# ---------------------------------------------------------------------
# exact problem builders
# ---------------------------------------------------------------------

def finalize_problem(
    name: str,
    H: LowRankSPD,
    lam: float,
    x_star: Array,
    z_star: Array,
    h_name: str,
    prox_h: Callable[[Array, float], Array],
    h: Callable[[Array], float],
    x0: Array,
    metadata: Optional[Dict[str, object]] = None,
) -> ExactCompositeProblem:
    c = x_star + H.solve(lam * z_star, shift=0.0)
    meta = {} if metadata is None else dict(metadata)
    spec_stats = exact_spectrum_stats(H)
    # Use the exact spectral Lipschitz constant so every fixed-step baseline
    # receives the canonical, provably safe step 1/L.
    L_est = float(spec_stats['lambda_max_exact'])
    tmp = ExactCompositeProblem(name, x_star.size, H, c, lam, h_name, prox_h, h, x_star, x0, metadata={})
    f_star = tmp.obj(x_star)
    meta.update({'L': float(L_est), 'f_star': float(f_star), 'lambda': float(lam),
                 'mu_F_cert': H.min_diag(),
                 'mu_F_source': 'min(diag(H)); beta*U*U.T is positive semidefinite'})
    meta.update(spec_stats)
    return ExactCompositeProblem(name, x_star.size, H, c, lam, h_name, prox_h, h, x_star, x0, metadata=meta)




def make_exact_group_problem(
    seed: int = 1,
    n: int = 800,
    group_size: int = 8,
    active_groups: int = 10,
    lam: float = 0.09,
    cond: float = 30.0,
    rank: int = 5,
    beta: float = 0.02,
) -> ExactCompositeProblem:
    rng = set_seed(seed)
    H = make_lowrank_spd(n=n, cond=cond, rank=rank, beta=beta, seed=seed)
    groups = [np.arange(i, min(i + group_size, n)) for i in range(0, n, group_size)]

    x_star = np.zeros(n)
    active = rng.choice(len(groups), size=active_groups, replace=False)
    for gid in active:
        g = groups[gid]
        x_star[g] = rng.normal(scale=1.0, size=len(g))

    z_star = np.zeros(n)
    for gid in active:
        g = groups[gid]
        ng = np.linalg.norm(x_star[g])
        if ng > 1e-15:
            z_star[g] = x_star[g] / ng

    def prox_h(v: Array, step: float) -> Array:
        return prox_group_l1(v, step * lam, groups)

    def h(x: Array) -> float:
        return lam * group_l2_norm(x, groups)

    x0 = np.zeros(n)
    return finalize_problem(
        name='exact_group_lasso_quadratic',
        H=H,
        lam=lam,
        x_star=x_star,
        z_star=z_star,
        h_name='group_l1',
        prox_h=prox_h,
        h=h,
        x0=x0,
        metadata={'seed': seed, 'task_type': 'group_exact', 'groups': groups, 'group_size': group_size, 'nominal_cond': cond, 'rank': rank, 'beta': beta, 'problem_conditioning': 'normal_mild'}
    )




# ---------------------------------------------------------------------
# run record and metric helpers
# ---------------------------------------------------------------------

def stable_objective_gap(problem: ExactCompositeProblem, x: Array) -> float:
    """Cancellation-free evaluation of the exact per-iterate objective gap.

    For g(x)=0.5*(x-c)^T H (x-c), the KKT relation at the constructed exact
    solution gives

        F(x)-F(x_star) = 0.5*e^T H e + D_h^{s_star}(x, x_star),

    where e=x-x_star and s_star=-grad g(x_star) belongs to partial h(x_star).
    The l1 and group-l1 Bregman terms below are evaluated group/coordinate-wise
    without subtracting two large, nearly equal objective values.
    """
    x = np.asarray(x, dtype=float)
    x_star = np.asarray(problem.x_star, dtype=float)
    e = x - x_star
    quadratic_gap = 0.5 * float(e @ problem.H.matvec(e))

    if problem.h_name == 'group_l1':
        bregman = 0.0
        for group in problem.metadata['groups']:
            a = x_star[group]
            b = x[group]
            norm_a = float(np.linalg.norm(a))
            norm_b = float(np.linalg.norm(b))
            if norm_a <= 1e-15:
                # The KKT construction uses z_star,g=0 on inactive groups.
                bregman += norm_b
                continue

            z = a / norm_a
            parallel = float(z @ b)
            perpendicular = b - parallel * z
            denominator = norm_b + parallel
            if denominator > 1e-30:
                # Stable identity: ||b||-z^T b = ||b_perp||^2/(||b||+z^T b).
                bregman += float(perpendicular @ perpendicular) / denominator
            else:
                # Safe fallback for an iterate antiparallel to z.
                bregman += max(norm_b - parallel, 0.0)
        gap = quadratic_gap + float(problem.lam) * bregman

    elif problem.h_name == 'l1':
        active = np.abs(x_star) > 1e-15
        bregman_terms = np.abs(x[~active]).sum()
        if np.any(active):
            signs = np.sign(x_star[active])
            values = x[active]
            # |b|-sign(a)b is exactly zero for matching signs and 2|b|
            # otherwise; this conditional form avoids cancellation.
            bregman_terms += np.sum(
                np.where(signs * values >= 0.0, 0.0, 2.0 * np.abs(values))
            )
        gap = quadratic_gap + float(problem.lam) * float(bregman_terms)

    else:
        # Generic exact identity.  The specialized branches above are used by
        # all paper experiments and are substantially more stable near x_star.
        s_star = -problem.grad_g(x_star)
        bregman = (
            float(problem.h(x)) - float(problem.h(x_star))
            - float(s_star @ e)
        )
        gap = quadratic_gap + max(bregman, 0.0)

    # H is positive definite and the Bregman term is nonnegative.  max only
    # removes a possible last-bit negative roundoff in the scalar reduction.
    return max(float(gap), 0.0)


_STABLE_GAP_BY_OBJ_HISTORY_ID: Dict[int, List[float]] = {}
_STABLE_GAP_TIME_BY_OBJ_HISTORY_ID: Dict[int, float] = {}


@dataclass
class RunRecord:
    x: Array
    obj_hist: List[float]
    best_hist: List[float]
    time_hist: List[float]
    sol_err_hist: List[float]
    task_metric_hist: List[float]
    converged: bool = False
    stop_reason: str = 'max_iter'
    primal_residual_hist: List[float] = field(default_factory=list)
    dual_residual_hist: List[float] = field(default_factory=list)
    convergence_iteration: Optional[int] = None
    time_q1_hist: List[float] = field(default_factory=list)
    time_q3_hist: List[float] = field(default_factory=list)
    timing_total_samples: List[float] = field(default_factory=list)
    stable_gap_hist: List[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.stable_gap_hist:
            self.stable_gap_hist = _STABLE_GAP_BY_OBJ_HISTORY_ID.pop(
                id(self.obj_hist), []
            )
        # The auxiliary stable-gap diagnostic is excluded from the reported
        # algorithm time.  This entry is kept only while a run is being built.
        _STABLE_GAP_TIME_BY_OBJ_HISTORY_ID.pop(id(self.obj_hist), None)


def task_metric(problem: ExactCompositeProblem, x: Array) -> float:
    task_type = problem.metadata.get('task_type', '')
    if task_type == 'lasso_exact':
        return support_metrics(x, problem.x_star)['support_f1']
    if task_type == 'group_exact':
        groups = problem.metadata['groups']
        return group_support_metrics(x, problem.x_star, groups)['group_f1']
    if task_type == 'wavelet_exact':
        return support_metrics(x, problem.x_star)['support_f1']
    return float('nan')


def summarize_solution(problem: ExactCompositeProblem, rec: RunRecord) -> Dict[str, float]:
    x = rec.x
    final_obj = float(problem.obj(x))
    stable_gaps = np.asarray(rec.stable_gap_hist, dtype=float)
    out = {
        'objective': final_obj,
        'final_true_gap': float(max(final_obj - problem.f_star, 0.0)),
        'best_true_gap': float(max(min(rec.obj_hist) - problem.f_star, 0.0)),
        'final_stable_true_gap': (
            float(stable_gaps[-1]) if stable_gaps.size else float('nan')
        ),
        'best_stable_true_gap': (
            float(np.min(stable_gaps)) if stable_gaps.size else float('nan')
        ),
        'late_stage_oscillation': float(max(rec.obj_hist[-1] - min(rec.obj_hist), 0.0)),
        'runtime_sec': float(rec.time_hist[-1]),
        'runtime_q1_sec': float(rec.time_q1_hist[-1]) if rec.time_q1_hist else float(rec.time_hist[-1]),
        'runtime_q3_sec': float(rec.time_q3_hist[-1]) if rec.time_q3_hist else float(rec.time_hist[-1]),
        'runtime_samples_sec': [float(v) for v in rec.timing_total_samples],
        'iterations': int(len(rec.obj_hist)),
        'solution_rel_err': rel_error(x, problem.x_star),
        'converged': bool(rec.converged),
        'stop_reason': rec.stop_reason,
        'final_primal_residual': float(rec.primal_residual_hist[-1]) if rec.primal_residual_hist else None,
        'final_dual_residual': float(rec.dual_residual_hist[-1]) if rec.dual_residual_hist else None,
        'convergence_iteration': rec.convergence_iteration,
        'prox_gradient_residual': float(np.linalg.norm(
            (x-problem.prox_h(x-(1.0/problem.L)*problem.grad_g(x),
                              1.0/problem.L))*problem.L
        )),
    }

    task_type = problem.metadata.get('task_type', '')
    if task_type in ('lasso_exact', 'wavelet_exact'):
        out.update(support_metrics(x, problem.x_star))
    if task_type == 'group_exact':
        out.update(group_support_metrics(x, problem.x_star, problem.metadata['groups']))
    if task_type == 'wavelet_exact':
        W = problem.metadata['basis']
        side = problem.metadata['side']
        img = W.T @ x
        img = img - img.min()
        img = img / (img.max() + 1e-15)
        img_true = problem.metadata['image_true'].reshape(-1)
        out['image_rel_err'] = float(np.linalg.norm(img - img_true) / (np.linalg.norm(img_true) + 1e-15))
        out['psnr'] = psnr_unit_interval(img, img_true)
    return out


def gap_threshold_time(problem: ExactCompositeProblem, rec: RunRecord, thr: float) -> float:
    denom = max(float(problem.obj(problem.x0))-float(problem.f_star), TUNING_FLOOR)
    relative_gaps = np.maximum(np.asarray(rec.obj_hist)-problem.f_star, 0.0)/denom
    idx = np.where(relative_gaps <= thr)[0]
    if idx.size == 0:
        return float('inf')
    return float(rec.time_hist[int(idx[0])])


# ---------------------------------------------------------------------
# solvers
# ---------------------------------------------------------------------

class ExactCompositeSolvers:
    def __init__(self, problem: ExactCompositeProblem):
        self.problem = problem

    def _init_record(self):
        obj_hist: List[float] = []
        _STABLE_GAP_BY_OBJ_HISTORY_ID[id(obj_hist)] = []
        _STABLE_GAP_TIME_BY_OBJ_HISTORY_ID[id(obj_hist)] = 0.0
        return obj_hist, [], [], [], []

    def _append_record(self, x: Array, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist, best_val: float, t0: float):
        fx = self.problem.obj(x)
        best_val = min(best_val, fx)
        obj_hist.append(float(fx))
        stable_gap_t0 = time.perf_counter()
        _STABLE_GAP_BY_OBJ_HISTORY_ID[id(obj_hist)].append(
            stable_objective_gap(self.problem, x)
        )
        _STABLE_GAP_TIME_BY_OBJ_HISTORY_ID[id(obj_hist)] += (
            time.perf_counter() - stable_gap_t0
        )
        best_hist.append(float(best_val))
        # Keep wall-clock curves comparable with the original experiment:
        # evaluating the extra diagnostic is not charged to any algorithm.
        time_hist.append(float(
            time.perf_counter() - t0
            - _STABLE_GAP_TIME_BY_OBJ_HISTORY_ID[id(obj_hist)]
        ))
        sol_err_hist.append(rel_error(x, self.problem.x_star))
        task_metric_hist.append(task_metric(self.problem, x))
        return best_val


    def fista(self, max_iter: int, step: Optional[float] = None) -> RunRecord:
        p = self.problem
        x = p.x0.copy()
        y = x.copy()
        t = 1.0
        step = 1.0 / p.L if step is None else step
        obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist = self._init_record()
        best_val = float('inf')
        t0 = time.perf_counter()
        for _ in range(max_iter):
            x_old = x.copy()
            x = p.prox_h(y - step * p.grad_g(y), step)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_next
            y = x + beta * (x - x_old)
            t = t_next
            best_val = self._append_record(x, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist, best_val, t0)
        return RunRecord(x, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist)




    def fista_bt(
        self,
        max_iter: int,
        L0: Optional[float] = None,
        rho_bt: float = 0.8,
        delta: float = 0.95,
        epsilon: float = 0.0,
        max_backtracks: int = 500,
    ) -> RunRecord:
        """Paper-style FISTA adaBT baseline.

        This replaces the previous Scheinberg--Goldfarb--Bai full-backtracking
        implementation.  It follows the FISTA-BT / FISTA adaBT logic used in
        the Free-FISTA paper family:

            tau <- tau / delta       if the previous step allowed a forward try,
            tau_trial = rho_bt^j tau until the Bregman condition holds,

        with the variable-step FISTA update

            t_{k+1} = (1 + sqrt(1 + 4 t_k^2 tau_k/tau_{k+1})) / 2.
        """
        p = self.problem
        x = p.x0.copy()
        x_prev = p.x0.copy()

        L0 = float(p.L if L0 is None else L0)
        L0 = max(L0, 1e-18)
        tau = 1.0 / L0
        t = 1.0
        forward = True

        obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist = self._init_record()
        best_val = float('inf')
        t0 = time.perf_counter()

        for _ in range(max_iter):
            if forward:
                tau = tau / max(delta, 1e-12)

            accepted = False
            j = 0
            while j < max_backtracks:
                tau_trial = (rho_bt ** j) * tau
                tau_trial = max(float(tau_trial), 1e-18)

                t_trial = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t * tau / tau_trial))
                beta = (t - 1.0) / t_trial
                y = x + beta * (x - x_prev)

                grad_y = p.grad_g(y)
                x_trial = p.prox_h(y - tau_trial * grad_y, tau_trial)
                diff = x_trial - y
                diff_norm_sq = float(np.dot(diff, diff))
                breg = float(p.g(x_trial) - p.g(y) - np.dot(grad_y, diff))

                if breg <= diff_norm_sq / (2.0 * tau_trial) + 1e-12:
                    accepted = True
                    break
                j += 1

            if not accepted:
                # Safe fallback: use the last trial. This should rarely happen
                # for the convex quadratic smooth term, but prevents infinite
                # loops under roundoff.
                tau_trial = max((rho_bt ** max_backtracks) * tau, 1e-18)
                t_trial = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t * tau / tau_trial))
                beta = (t - 1.0) / t_trial
                y = x + beta * (x - x_prev)
                grad_y = p.grad_g(y)
                x_trial = p.prox_h(y - tau_trial * grad_y, tau_trial)
                diff = x_trial - y
                diff_norm_sq = float(np.dot(diff, diff))
                breg = float(p.g(x_trial) - p.g(y) - np.dot(grad_y, diff))

            forward = breg <= rho_bt * diff_norm_sq / (2.0 * tau_trial) + 1e-12

            x_prev = x.copy()
            x = x_trial.copy()
            tau = tau_trial
            t = t_trial

            best_val = self._append_record(x, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist, best_val, t0)
            if epsilon > 0.0 and math.sqrt(max(diff_norm_sq, 0.0)) < epsilon:
                break

        return RunRecord(x, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist)

    def adaptive_restart_fista(
        self,
        max_iter: int,
        step: Optional[float] = None,
        estimated_ratio: float = 1.0,
        C: float = 6.38,
        alpha: float = 3.0,
        epsilon: float = 0.0,
    ) -> RunRecord:
        """Paper-style ADLR/FISTA_automatic_restart baseline.

        This replaces the previous O'Donoghue--Candes gradient-restart rule.
        It runs fixed-step FISTA in restart blocks and updates the next block
        length from the online growth-parameter estimate, matching the
        FISTA_automatic_restart baseline used by the Free-FISTA paper family.
        """
        p = self.problem
        step = 1.0 / p.L if step is None else float(step)

        x = p.x0.copy()
        n = max(1, int(2.0 * C * math.sqrt(max(float(estimated_ratio), 1e-18))))
        i_total = 0
        obj_estimate: List[float] = [float(p.obj(x))]
        n_tab: List[int] = [n]

        obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist = self._init_record()
        best_val = float('inf')
        t0 = time.perf_counter()

        while i_total < max_iter:
            block_len = min(n, max_iter - i_total)
            y = x.copy()
            t_block = 1.0

            for i in range(1, block_len + 1):
                x_old = x.copy()
                x = p.prox_h(y - step * p.grad_g(y), step)
                diff = x - y

                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_block * t_block))
                # Official ADLR/Composite_optimization convention:
                # y_k = x_k + (i-1)/(i+alpha-1) (x_k-x_{k-1}).
                y = x + (i - 1.0) / (i + alpha - 1.0) * (x - x_old)
                t_block = t_next

                best_val = self._append_record(
                    x, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist, best_val, t0
                )
                i_total += 1
                if epsilon > 0.0 and np.linalg.norm(diff) < epsilon:
                    break
            obj_estimate.append(float(p.obj(x)))

            if len(obj_estimate) >= 3:
                obj_arr = np.asarray(obj_estimate, dtype=float)
                n_arr = np.asarray(n_tab, dtype=float)
                denom = obj_arr[1:-1] - obj_arr[-1]
                numer = obj_arr[:-2] - obj_arr[-1]
                valid = (denom > 1e-300) & (numer > 0)
                if np.any(valid):
                    tab_mu = (4.0 / (step * (n_arr[:-1][valid] + 1.0) ** 2)) * (numer[valid] / denom[valid])
                    mu_est = float(np.min(tab_mu))
                    if mu_est > 0 and n <= C / math.sqrt(max(step * mu_est, 1e-300)):
                        n = min(2 * n, max_iter)

            n_tab.append(n)
            if i_total >= max_iter:
                break

        return RunRecord(x, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist)




    def free_fista(
        self,
        max_iter: int,
        L0: Optional[float] = None,
        rho_bt: float = 0.8,
        delta: float = 0.95,
        C: Optional[float] = None,
        Lmin: Optional[float] = None,
        max_backtracks: int = 500,
    ) -> RunRecord:
        """Free-FISTA, Algorithm 3 of Aujol et al. (2024), in full."""
        p = self.problem
        if not (0.0 < rho_bt < 1.0 and 0.0 < delta <= 1.0):
            raise ValueError('Free-FISTA requires rho in (0,1), delta in (0,1].')
        C = float(6.38 / math.sqrt(rho_bt) if C is None else C)
        Lmin = float(1e-12 * p.L if Lmin is None else Lmin)
        L_plus = max(float(p.L if L0 is None else L0), Lmin)
        n = max(1, int(math.floor(2.0 * C)))
        x_plus = p.x0.copy(); total = 0
        restart_values: List[float] = [float(p.obj(p.x0))]
        block_lengths: List[int] = []
        obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist = self._init_record()
        best_val = float('inf'); t0 = time.perf_counter()

        def fista_adabt(x_start: Array, L_start: float, length: int) -> Tuple[Array, float]:
            nonlocal best_val
            x = x_start.copy(); x_prev = x.copy()
            tau = 1.0 / max(L_start, Lmin); tk = 1.0
            for _ in range(length):
                tau0 = min(tau / delta, 1.0 / Lmin)
                for j in range(max_backtracks + 1):
                    tau_trial = max((rho_bt ** j) * tau0, 1e-18)
                    t_trial = 0.5 * (1.0 + math.sqrt(1.0 + 4.0*(tau/tau_trial)*tk*tk))
                    y = x + (tk - 1.0) / t_trial * (x - x_prev)
                    grad_y = p.grad_g(y)
                    x_trial = p.prox_h(y - tau_trial * grad_y, tau_trial)
                    diff = x_trial - y
                    diff_norm_sq = float(np.dot(diff, diff))
                    breg = float(p.g(x_trial) - p.g(y) - np.dot(grad_y, diff))
                    if breg <= diff_norm_sq / (2.0 * tau_trial) + 1e-12:
                        break
                else:
                    raise RuntimeError('Free-FISTA FISTA-adaBT failed.')
                x_prev, x = x, x_trial
                tau, tk = tau_trial, t_trial
                best_val = self._append_record(
                    x, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist, best_val, t0
                )
            return x, max(1.0/tau, Lmin)

        def fb_bt(r: Array, L_start: float) -> Tuple[Array, float]:
            nonlocal best_val
            gr = p.grad_g(r)
            for j in range(max_backtracks + 1):
                tau = max((rho_bt ** j) / max(L_start, Lmin), 1e-18)
                r_plus = p.prox_h(r - tau*gr, tau)
                diff = r_plus - r
                breg = float(p.g(r_plus) - p.g(r) - np.dot(gr, diff))
                if breg <= float(np.dot(diff, diff))/(2.0*tau) + 1e-12:
                    break
            else:
                raise RuntimeError('Free-FISTA FB-BT failed.')
            best_val = self._append_record(
                r_plus, obj_hist, best_hist, time_hist, sol_err_hist,
                task_metric_hist, best_val, t0
            )
            return r_plus, max(1.0/tau, Lmin)

        while total < max_iter:
            block_len = min(n, max_iter-total)
            rj, Lj = fista_adabt(x_plus, L_plus, block_len)
            total += block_len
            restart_values.append(float(p.obj(rj)))
            block_lengths.append(int(n))
            if block_len < n or total >= max_iter:
                x_plus = rj
                break
            if len(restart_values) >= 3:
                vals = np.asarray(restart_values, dtype=float)
                ns = np.asarray(block_lengths, dtype=float)
                denom = vals[1:-1] - vals[-1]
                numer = vals[:-2] - vals[-1]
                valid = (denom > 1e-300) & (numer > 0)
                if np.any(valid):
                    kappa_est = float(np.min(
                        4.0*numer[valid] /
                        (rho_bt*(ns[:-1][valid]+1.0)**2*denom[valid])
                    ))
                    if kappa_est > 0 and n <= C/math.sqrt(kappa_est):
                        n *= 2
            if total < max_iter:
                x_plus, L_plus = fb_bt(rj, Lj)
                total += 1
        return RunRecord(x_plus, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist)



    def relativistic_csps(
        self,
        max_iter: int,
        tau: float,
        mu_damp: float,
        prox_scale: float,
        delta_rel: float,
        t_init: float = 1e-3,
    ) -> RunRecord:
        """KKT-consistent Relativistic-CSPS.

        The effective drift step is normalized by a relativistic kinetic factor,
        while both smooth and nonsmooth kicks remain tied to the same nominal
        integration step tau:

            p_half = r p - 2 tau grad g(q)
            s = sqrt(1 + delta_rel ||p_half||^2 / n)
            tau_eff = tau / s
            y = q + tau_eff p_half
            lambda = 2 * prox_scale * tau * tau_eff
            q_new = prox_{lambda h}(y)
            u = (y - q_new) / lambda
            p_hat = p_half - 2 tau u
            p_new = r p_hat

        This is the KKT-consistent coupling: at a fixed point, u = -grad g(q),
        hence 0 in grad g(q) + partial h(q).
        """
        p = self.problem
        q = p.x0.copy()
        mom = np.zeros_like(q)
        tau = float(max(tau, 1e-18))
        delta_rel = float(max(delta_rel, 0.0))
        n = max(int(q.size), 1)
        t_now = t_init

        obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist = self._init_record()
        best_val = float('inf')
        t0 = time.perf_counter()

        for _ in range(max_iter):
            t_next = t_now + tau
            r = math.sqrt(rho_timevarying(mu_damp, t_now, t_next))

            p_tilde = r * mom
            p_half = p_tilde - 2.0 * tau * p.grad_g(q)

            s = math.sqrt(1.0 + delta_rel * float(np.dot(p_half, p_half)) / n)
            tau_eff = tau / max(s, 1e-15)

            y = q + tau_eff * p_half
            lam = 2.0 * prox_scale * tau * tau_eff
            q_new = p.prox_h(y, lam)
            u = (y - q_new) / max(lam, 1e-15)
            p_hat = p_half - 2.0 * tau * u

            mom = r * p_hat
            q = q_new
            t_now = t_next

            best_val = self._append_record(q, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist, best_val, t0)

        return RunRecord(q, obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist)


    def admm(self, max_iter: int, rho: float) -> RunRecord:
        """Exact scaled ADMM used by the referenced condition-sweep script."""
        p = self.problem
        rho = float(max(rho, 1e-18))
        x = p.x0.copy()
        z = x.copy()
        u = np.zeros_like(x)
        Hc = p.H.matvec(p.c)

        obj_hist, best_hist, time_hist, sol_err_hist, task_metric_hist = self._init_record()
        best_val = float('inf')
        t0 = time.perf_counter()

        for _ in range(max_iter):
            rhs = Hc + rho * (z - u)
            x = p.H.solve(rhs, shift=rho)
            z = p.prox_h(x + u, 1.0 / max(rho, 1e-18))
            u = u + x - z
            best_val = self._append_record(x, obj_hist, best_hist, time_hist,
                                           sol_err_hist, task_metric_hist,
                                           best_val, t0)

        return RunRecord(x, obj_hist, best_hist, time_hist,
                         sol_err_hist, task_metric_hist)


# ---------------------------------------------------------------------
# tuning
# ---------------------------------------------------------------------

def record_score(problem: ExactCompositeProblem, rec: RunRecord,
                 horizon: Optional[int] = None) -> float:
    """Unified fixed-horizon log-relative-gap AUC; lower is better.

    This score is used *only* for ADMM and Relativistic-CSPS.  It evaluates the
    whole convergence trajectory instead of rewarding a single lucky final
    iterate.  Solution error and support recovery are report-only metrics.
    """
    vals = np.asarray(rec.obj_hist, dtype=float)
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return float('inf')
    if horizon is not None and vals.size < int(horizon):
        vals = np.pad(vals, (0, int(horizon)-vals.size), mode='edge')
    f0 = float(problem.obj(problem.x0))
    denom = max(f0 - float(problem.f_star), TUNING_FLOOR)
    rel_gap = np.maximum((vals - float(problem.f_star)) / denom, TUNING_FLOOR)
    return float(np.mean(np.log10(rel_gap)))


def _time_to_gap_iter(problem: ExactCompositeProblem, rec: RunRecord, thr: float) -> int:
    """Iteration index used only as a tie-breaker during tuning."""
    vals = np.asarray(rec.obj_hist, dtype=float)
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return 10**9
    gaps = np.maximum(vals - float(problem.f_star), 0.0)
    hit = np.where(gaps <= float(thr))[0]
    if hit.size == 0:
        return int(10 * vals.size)
    return int(hit[0] + 1)


def _speed_tie_score(problem: ExactCompositeProblem, rec: RunRecord) -> float:
    """Iteration-to-threshold tie-breaker when log-gap AUC scores are equal."""
    vals = np.asarray(rec.obj_hist, dtype=float)
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return float('inf')
    n = max(int(vals.size), 1)
    thresholds = [1e-2, 1e-4, 1e-6, 1e-8]
    iter_part = 0.0
    for thr in thresholds:
        iter_part += _time_to_gap_iter(problem, rec, thr) / n
    final_gap = max(float(vals[-1]) - float(problem.f_star), 0.0)
    best_gap = max(float(np.min(vals)) - float(problem.f_star), 0.0)
    oscill = max(final_gap - best_gap, 0.0)
    return float(iter_part + 1e-6 * oscill)


def _candidate_payload(problem: ExactCompositeProblem, rec: RunRecord, score: float) -> Dict[str, float]:
    """Common tuning diagnostics saved with each chosen candidate."""
    vals = np.asarray(rec.obj_hist, dtype=float)
    final_gap = max(float(vals[-1]) - float(problem.f_star), 0.0) if vals.size else float('inf')
    best_gap = max(float(np.min(vals)) - float(problem.f_star), 0.0) if vals.size else float('inf')
    solerr = float(rec.sol_err_hist[-1]) if rec.sol_err_hist else float('inf')
    return {
        'score': float(score),
        'final_gap_scan': float(final_gap),
        'best_gap_scan': float(best_gap),
        'solution_rel_err_scan': float(solerr),
        'speed_tie_score': float(_speed_tie_score(problem, rec)),
        'iter_to_gap_1e-2_scan': int(_time_to_gap_iter(problem, rec, 1e-2)),
        'iter_to_gap_1e-4_scan': int(_time_to_gap_iter(problem, rec, 1e-4)),
        'iter_to_gap_1e-6_scan': int(_time_to_gap_iter(problem, rec, 1e-6)),
        'iter_to_gap_1e-8_scan': int(_time_to_gap_iter(problem, rec, 1e-8)),
    }


def _is_better_tuning_candidate(score: float, speed_tie_score: float, best: Optional[Dict[str, float]]) -> bool:
    """Compare candidates by log-gap AUC, then iteration speed on a near tie."""
    if not np.isfinite(score):
        return False
    if best is None:
        return True
    best_score = float(best.get('score', float('inf')))
    # Keep log-gap AUC as the primary criterion.  If scores are within a small
    # numerical/relative band, prefer the one that reaches thresholds earlier.
    tol = max(1e-12, 0.01 * max(abs(best_score), 1e-14))
    if score < best_score - tol:
        return True
    if abs(score - best_score) <= tol:
        return float(speed_tie_score) < float(best.get('speed_tie_score', float('inf')))
    return False


def _boundary_report(params: Dict[str, object], grids: Dict[str, List[float]],
                     tol: float = 1e-14) -> Dict[str, object]:
    report: Dict[str, object] = {}
    for key, grid in grids.items():
        if key not in params or not grid:
            continue
        value = float(params[key])
        lo, hi = float(grid[0]), float(grid[-1])
        at_low = abs(value-lo) <= tol*max(1.0, abs(lo))
        at_high = abs(value-hi) <= tol*max(1.0, abs(hi))
        report[key] = {
            'value': value, 'grid_min': lo, 'grid_max': hi,
            'at_lower_boundary': bool(at_low),
            'at_upper_boundary': bool(at_high),
            'on_boundary': bool(at_low or at_high),
        }
    return report


def _finalize_boundary_audit(tuned: Dict[str, object], strict: bool) -> None:
    hits: List[Dict[str, object]] = []
    accepted: List[Dict[str, object]] = []
    for method in PLOT_ORDER:
        cfg = tuned.get(method, {})
        if not isinstance(cfg, dict):
            continue
        for parameter, info in cfg.get('boundary_report', {}).items():
            if method == 'Free-FISTA' and parameter in {'rho', 'delta'}:
                if info.get('on_boundary'):
                    accepted.append({'method': method, 'parameter': parameter,
                                     'reason': 'finite paper-compatible algorithm-constant set', **info})
                continue
            if method == 'Relativistic-CSPS' and parameter == 'mu_damp' and float(info.get('value', 1.0)) == 0.0:
                if info.get('on_boundary'):
                    accepted.append({'method': method, 'parameter': parameter,
                                     'reason': 'nu=0 is the gamma_0(t)=3/t convex-parameter limit, not zero damping', **info})
                continue
            if method == 'Relativistic-CSPS' and parameter == 'delta_rel' and bool(info.get('at_lower_boundary')):
                accepted.append({'method': method, 'parameter': parameter,
                                 'reason': 'predeclared numerical nonrelativistic limit delta_rel=1e-10', **info})
                continue
            if method in {'FISTA-BT', 'Free-FISTA'} and parameter == 'L0_over_L' and bool(info.get('at_lower_boundary')):
                accepted.append({'method': method, 'parameter': parameter,
                                 'reason': 'predeclared numerical initialization floor for an internally backtracking method', **info})
                continue
            if info.get('grid_min') == info.get('grid_max'):
                continue
            if info.get('on_boundary'):
                hits.append({'method': method, 'parameter': parameter, **info})
    tuned['boundary_audit'] = {
        'passed': not hits,
        'material_boundary_hits': hits,
        'accepted_nonmaterial_endpoints': accepted,
        'policy': 'Expanded-grid endpoint winners are rejected in formal mode.',
    }
    if hits:
        message = '; '.join(f"{h['method']}.{h['parameter']}={h['value']}" for h in hits)
        if strict:
            raise RuntimeError('Tuning boundary audit failed: ' + message)
        print('[boundary warning] ' + message, flush=True)


def tune_admm(problem: ExactCompositeProblem, scan_iters: int = 150) -> Dict[str, float]:
    """Expanded dimensionless grid for exact ADMM."""
    solver = ExactCompositeSolvers(problem)
    rho_over_L_grid = EXACT_ADMM_RHO_OVER_L_GRID
    best = None
    evaluated = 0
    for rho_over_L in rho_over_L_grid:
        rho = float(rho_over_L * problem.L)
        evaluated += 1
        rec = solver.admm(max_iter=scan_iters, rho=rho)
        score = record_score(problem, rec, horizon=scan_iters)
        payload = _candidate_payload(problem, rec, score)
        if _is_better_tuning_candidate(score, payload['speed_tie_score'], best):
            best = {
                'rho': float(rho),
                'rho_over_L': float(rho_over_L),
                **payload,
                'candidate_count': int(evaluated),
                'tune_method': 'expanded predeclared rho/L grid; unified fixed-horizon log-relative-gap AUC',
            }
    if best is None:
        raise RuntimeError('ADMM tuning failed.')
    best['candidate_count'] = int(evaluated)
    best['rho_over_L_grid'] = [float(v) for v in rho_over_L_grid]
    best['search_grid'] = {'rho_over_L': [float(v) for v in rho_over_L_grid]}
    best['boundary_report'] = _boundary_report(best, {'rho_over_L': rho_over_L_grid})
    best['admm_variant'] = 'Exact-ADMM (Woodbury linear solve)'
    best['stopping_rule'] = {
        'criterion': 'fixed iteration budget',
        'early_stopping': False,
    }
    return best


def tune_free_fista(problem: ExactCompositeProblem, scan_iters: int = 180) -> Dict[str, float]:
    """Expanded predeclared grid for exact Algorithm-3 Free-FISTA."""
    solver = ExactCompositeSolvers(problem)
    best = None
    for lo in FISTA_L0_OVER_L_GRID:
        for rho in FREE_RHO_GRID:
            for delta in FREE_DELTA_GRID:
                rec = solver.free_fista(scan_iters, L0=lo*problem.L,
                                        rho_bt=rho, delta=delta,
                                        Lmin=1e-12*problem.L)
                score = record_score(problem, rec, horizon=scan_iters)
                if np.isfinite(score) and (best is None or score < best['score']):
                    best = {'L0': float(lo*problem.L), 'L0_over_L': float(lo),
                            'rho': float(rho), 'delta': float(delta),
                            'C': float(6.38/math.sqrt(rho)),
                            'Lmin': float(1e-12*problem.L), 'score': float(score)}
    if best is None:
        raise RuntimeError('Free-FISTA tuning failed.')
    best.update({'candidate_count': len(FISTA_L0_OVER_L_GRID)*len(FREE_RHO_GRID)*len(FREE_DELTA_GRID),
                 'search_grid': {'L0_over_L': FISTA_L0_OVER_L_GRID,
                                 'rho': FREE_RHO_GRID,
                                 'delta': FREE_DELTA_GRID},
                 'algorithm': 'Aujol et al. (2024), Algorithm 3; extra FB-BT and Lmin included'})
    best['boundary_report'] = _boundary_report(
        best, {'L0_over_L': FISTA_L0_OVER_L_GRID,
               'rho': FREE_RHO_GRID, 'delta': FREE_DELTA_GRID})
    return best


def tune_fista_bt(problem: ExactCompositeProblem, scan_iters: int = 180) -> Dict[str, float]:
    """Tune only FISTA-adaBT's initial Lipschitz estimate."""
    solver = ExactCompositeSolvers(problem)
    L0_over_L = FISTA_L0_OVER_L_GRID
    rho_bt, delta = 0.8, 0.95
    best = None
    for lo in L0_over_L:
        rec = solver.fista_bt(scan_iters, L0=lo*problem.L,
                              rho_bt=rho_bt, delta=delta)
        score = record_score(problem, rec, horizon=scan_iters)
        payload = _candidate_payload(problem, rec, score)
        if _is_better_tuning_candidate(score, payload['speed_tie_score'], best):
            best = {'L0': float(lo*problem.L), 'L0_over_L': float(lo),
                    'rho_bt': float(rho_bt), 'delta': float(delta), **payload}
    if best is None:
        raise RuntimeError('FISTA-BT tuning failed.')
    best.update({'candidate_count': len(L0_over_L),
                 'search_grid': {'L0_over_L': L0_over_L,
                                 'rho_bt': [rho_bt], 'delta': [delta]},
                 'score_note': 'fixed-horizon log-relative-gap AUC'})
    best['boundary_report'] = _boundary_report(best, {'L0_over_L': L0_over_L})
    return best


def tune_adlr_fista(problem: ExactCompositeProblem, scan_iters: int = 180) -> Dict[str, float]:
    """Tune ADLR's initial growth-ratio estimate with paper constants fixed."""
    solver = ExactCompositeSolvers(problem)
    ratios = ADLR_RATIO_GRID
    C, alpha = 6.38, 3.0
    best = None
    for ratio in ratios:
        rec = solver.adaptive_restart_fista(
            scan_iters, step=1.0/problem.L, estimated_ratio=ratio,
            C=C, alpha=alpha)
        score = record_score(problem, rec, horizon=scan_iters)
        payload = _candidate_payload(problem, rec, score)
        if _is_better_tuning_candidate(score, payload['speed_tie_score'], best):
            best = {'step': float(1.0/problem.L),
                    'estimated_ratio': float(ratio), 'C': C, 'alpha': alpha,
                    **payload}
    if best is None:
        raise RuntimeError('ADLR-FISTA tuning failed.')
    best.update({'candidate_count': len(ratios),
                 'search_grid': {'estimated_ratio': ratios,
                                 'C': [C], 'alpha': [alpha]},
                 'algorithm': 'ADLR automatic restart with online growth-parameter estimation',
                 'score_note': 'fixed-horizon log-relative-gap AUC'})
    best['boundary_report'] = _boundary_report(best, {'estimated_ratio': ratios})
    return best




def tune_relativistic_csps(
    problem: ExactCompositeProblem,
    scan_iters: int = 180,
) -> Dict[str, float]:
    """Fair main-experiment tuning for KKT-consistent Relativistic-CSPS.

    For paper main experiments, the proposed method should not receive a much
    larger tuning budget than necessary.  Therefore this tuner uses one fixed,
    predeclared Cartesian grid and the same `scan_iters` horizon and
    `record_score` criterion as the baselines.  The sole post-audit extension
    is the upper delta_rel sentinel documented next to CSPS_DELTA_REL_GRID.

    The KKT-consistent prox coupling is fixed at prox_scale=1.0.  This avoids
    turning the nonsmooth coupling itself into an aggressively tuned extra
    degree of freedom and keeps the method easier to describe in the paper.
    """
    solver = ExactCompositeSolvers(problem)
    base_tau = 1.0 / math.sqrt(max(2.0 * problem.L, 1e-18))

    # Expanded grid: every former endpoint winner is now an interior point.
    tau_mults = CSPS_TAU_MULT_GRID
    prox_scales = [1.00]
    mu_damps = CSPS_MU_DAMP_GRID
    delta_rels = CSPS_DELTA_REL_GRID
    if not mu_damps or any(not np.isfinite(v) or v < 0 for v in mu_damps) or sorted(set(mu_damps)) != list(mu_damps):
        raise ValueError('A2 damping grid must be finite, nonnegative, strictly increasing.')

    # 13 * 1 * 8 * 10 = 1040 candidates in protocol V6.1.
    best = None
    evaluated = 0
    for tm in tau_mults:
        tau = tm * base_tau
        for ps in prox_scales:
            for md in mu_damps:
                for dr in delta_rels:
                    evaluated += 1
                    rec = solver.relativistic_csps(
                        max_iter=scan_iters,
                        tau=tau,
                        mu_damp=md,
                        prox_scale=ps,
                        delta_rel=dr,
                    )
                    score = record_score(problem, rec, horizon=scan_iters)
                    payload = _candidate_payload(problem, rec, score)
                    if _is_better_tuning_candidate(score, payload['speed_tie_score'], best):
                        best = {
                            'tau': float(tau),
                            'tau_mult': float(tm),
                            'prox_scale': float(ps),
                            'mu_damp': float(md),
                            'nu_damp': float(md),
                            'mu_F_cert': float(problem.metadata['mu_F_cert']),
                            'theory_regime': ('convex_limit' if md == 0.0 else
                                              'certified_curvature' if md <= problem.metadata['mu_F_cert']
                                              else 'empirical_mismatch'),
                            'delta_rel': float(dr),
                            **payload,
                            'base_tau': float(base_tau),
                            'tune_method': 'A2 fixed-grid search over tau, damping nu, delta; unified log-relative-gap AUC; prox_scale fixed to 1.0',
                            'candidate_count': int(evaluated),
                            'prox_scale_policy': 'fixed at 1.0 for KKT-consistent coupling',
                            'coupling': 'KKT-consistent: lambda=2*prox_scale*tau*tau_eff; p_hat=p_half-2*tau*u',
                        }
    if best is None:
        raise RuntimeError('Relativistic-CSPS tuning failed.')
    best['candidate_count'] = int(evaluated)
    best['search_grid'] = {
        'tau_mult': tau_mults, 'prox_scale': prox_scales,
        'mu_damp': mu_damps, 'delta_rel': delta_rels,
    }
    best['damping_audit'] = {
        'damping_symbol': 'nu', 'legacy_code_key': 'mu_damp',
        'candidate_grid': list(mu_damps), 'selected_nu': float(best['mu_damp']),
        'mu_F_cert': float(problem.metadata['mu_F_cert']),
        'mu_F_source': problem.metadata['mu_F_source'],
        'regime': best['theory_regime'],
        'certified_positive_candidates': [
            float(v) for v in mu_damps if 0.0 < v <= problem.metadata['mu_F_cert']],
        'selected_from_training_or_exact_objective_only': True,
        'curvature_parameter_compatible_with_strong_convexity_theorem': bool(
            0.0 < best['mu_damp'] <= problem.metadata['mu_F_cert']),
        'other_step_and_local_stability_hypotheses_still_required': True,
    }
    best['boundary_report'] = _boundary_report(
        best, {'tau_mult': tau_mults, 'mu_damp': mu_damps,
               'delta_rel': delta_rels})
    return best


def _unique_positive(values: List[float], floor: float = 1e-18) -> List[float]:
    out: List[float] = []
    seen = set()
    for v in values:
        vv = float(max(v, floor))
        key = f"{vv:.16e}"
        if key not in seen:
            seen.add(key)
            out.append(vv)
    return out





# plotting
# ---------------------------------------------------------------------


PLOT_ORDER = ['Relativistic-CSPS', 'FISTA', 'FISTA-BT', 'ADLR-FISTA', 'Free-FISTA', 'ADMM']
LEGEND_LABELS = {
    'Relativistic-CSPS': 'RCSPS',
    'CSPS': 'RCSPS',
    'CSPS-NS': 'RCSPS-NS',
}

# The paper's 2 x 2 summary figures use exactly the four retained conditions.
PAPER_PANEL_CONDITIONS = [30.0, 1e3, 1e4, 1e6]


def _ordered_record_items(records: Dict[str, RunRecord]):
    names = [n for n in PLOT_ORDER if n in records] + [n for n in records if n not in PLOT_ORDER]
    for name in names:
        yield name, records[name]


def _legend_label(name: str) -> str:
    """Return paper-facing legend text without changing internal method keys."""
    return LEGEND_LABELS.get(name, name)


def _stable_gap_values(rec: RunRecord, f_star: float) -> Array:
    """Return stable per-iterate gaps, with a legacy fallback for old records."""
    values = np.asarray(rec.stable_gap_hist, dtype=float)
    if values.size == len(rec.obj_hist):
        return np.maximum(values, 0.0)
    return np.maximum(
        np.asarray(rec.obj_hist, dtype=float) - float(f_star), 0.0
    )




def _apply_paper_log_yaxis(ax) -> None:
    """Apply the shared 1e-14 floor display with visible lower whitespace."""
    ax.set_ylim(bottom=DISPLAY_Y_MIN)
    ax.yaxis.set_major_locator(FixedLocator(DISPLAY_Y_TICKS))
    ax.yaxis.set_major_formatter(LogFormatterMathtext(base=10.0))
    # Do not let shared-axis defaults hide labels on right-hand subplots.
    ax.tick_params(axis='y', which='both', labelleft=True)










def save_condition_sweep_panel_plot(panel_cases, path, *, use_wallclock, metric="objective_gap"):
    """Figures 2--3: exactly the four manuscript conditions, in fixed order."""
    if metric != "objective_gap":
        raise ValueError("Only the objective-gap figures reported in Section 6.2 are exported.")
    selected = []
    for cond in PAPER_PANEL_CONDITIONS:
        matches = [c for c in panel_cases if math.isclose(float(c["cond"]), cond)]
        if len(matches) != 1:
            raise ValueError(f"Expected one case for kappa={cond:g}; got {len(matches)}")
        selected.append(matches[0])
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.6))
    for index, (ax, case) in enumerate(zip(axes.ravel(), selected)):
        for name, rec in _ordered_record_items(case["records"]):
            values = np.maximum(_stable_gap_values(rec, float(case["f_star"])), GAP_FLOOR)
            x = np.asarray(rec.time_hist) if use_wallclock else np.arange(1, len(values) + 1)
            ax.semilogy(x, values, label=_legend_label(name), **_paper_style(name, len(values)))
        cond = float(case["cond"])
        cond_text = "30" if math.isclose(cond, 30) else rf"10^{{{int(round(math.log10(cond)))}}}"
        ax.set_title(rf"({chr(97 + index)}) $\kappa={cond_text}$")
        ax.set_xlabel("Time (s)" if use_wallclock else "Iteration")
        ax.set_ylabel(r"$F(q_k)-F^\ast$")
        _paper_axis(ax, gap=True)
        _apply_paper_log_yaxis(ax)
    _paper_legend(fig, axes, ncol=3, top=0.88)
    _save_paper_figure(fig, path)


def replot_saved_results(source, out_root):
    from pathlib import Path
    from types import SimpleNamespace
    source = Path(source)
    paths = sorted(source.glob("data/*/raw_trajectories.npz"))
    if not paths:
        raise FileNotFoundError(f"No saved group-LASSO trajectories under {source / 'data'}")
    cases = []
    for path in paths:
        summaries = list(path.parent.glob("*_summary.json"))
        if len(summaries) != 1:
            raise ValueError(f"Expected one case summary next to {path}")
        payload = json.loads(summaries[0].read_text(encoding="utf-8"))
        cond = float(payload["nominal_cond"])
        if cond not in PAPER_PANEL_CONDITIONS:
            continue
        records = {}
        with np.load(path, allow_pickle=False) as data:
            for name in PLOT_ORDER:
                key = name.lower().replace("-", "_").replace(" ", "_")
                records[name] = SimpleNamespace(
                    obj_hist=data[f"{key}__objective"],
                    stable_gap_hist=data[f"{key}__stable_objective_gap"],
                    time_hist=data[f"{key}__time_sec"],
                )
        cases.append(dict(cond=cond, f_star=float(payload["true_objective_star"]), records=records))
    for filename, use_time in [("figure-06.pdf", False), ("figure-05.pdf", True)]:
        save_condition_sweep_panel_plot(cases, os.path.join(out_root, "assets", filename), use_wallclock=use_time)
    print("[replot] group-LASSO figures saved to", os.path.join(out_root, "assets"))












# ---------------------------------------------------------------------
# experiment runner
# ---------------------------------------------------------------------

def tune_all(problem: ExactCompositeProblem, scan_iters: int) -> Dict[str, object]:
    tuned: Dict[str, object] = {
        'Relativistic-CSPS': tune_relativistic_csps(problem, scan_iters=scan_iters),
        'FISTA-BT': tune_fista_bt(problem, scan_iters=scan_iters),
        'ADLR-FISTA': tune_adlr_fista(problem, scan_iters=scan_iters),
        'Free-FISTA': tune_free_fista(problem, scan_iters=scan_iters),
        'ADMM': tune_admm(problem, scan_iters=scan_iters),
        'fixed_baselines': {
            'FISTA': {'step': float(1.0 / problem.L), 'tuned': False},
        },
        'tuning_protocol': {
            'instance_wise': True,
            'scan_iters': int(scan_iters),
            'score': 'fixed-horizon log10 normalized true-gap AUC',
            'parameters_locked_before_timed_runs': True,
        },
    }
    return tuned






def run_with_median_timing(runner: Callable[[], RunRecord], repeats: int) -> RunRecord:
    """Return one deterministic trajectory with pointwise median and IQR time."""
    reps = [runner() for _ in range(max(1, int(repeats)))]
    n = min(len(r.time_hist) for r in reps)
    base = reps[0]
    base.obj_hist = base.obj_hist[:n]
    base.best_hist = base.best_hist[:n]
    base.stable_gap_hist = base.stable_gap_hist[:n]
    base.sol_err_hist = base.sol_err_hist[:n]
    base.task_metric_hist = base.task_metric_hist[:n]
    base.primal_residual_hist = base.primal_residual_hist[:n]
    base.dual_residual_hist = base.dual_residual_hist[:n]
    stacked = np.vstack([np.asarray(r.time_hist[:n], dtype=float) for r in reps])
    base.time_hist = np.median(stacked, axis=0).tolist()
    base.time_q1_hist = np.quantile(stacked, 0.25, axis=0).tolist()
    base.time_q3_hist = np.quantile(stacked, 0.75, axis=0).tolist()
    base.timing_total_samples = [float(r.time_hist[n-1]) for r in reps]
    return base


def save_raw_trajectories(records: Dict[str, RunRecord], out_dir: str) -> None:
    arrays: Dict[str, Array] = {}
    for method, rec in records.items():
        key = method.lower().replace('-', '_').replace(' ', '_')
        arrays[f'{key}__objective'] = np.asarray(rec.obj_hist, dtype=float)
        arrays[f'{key}__best_objective'] = np.asarray(rec.best_hist, dtype=float)
        arrays[f'{key}__stable_objective_gap'] = np.asarray(
            rec.stable_gap_hist, dtype=float)
        arrays[f'{key}__time_sec'] = np.asarray(rec.time_hist, dtype=float)
        arrays[f'{key}__time_q1_sec'] = np.asarray(rec.time_q1_hist, dtype=float)
        arrays[f'{key}__time_q3_sec'] = np.asarray(rec.time_q3_hist, dtype=float)
        arrays[f'{key}__timing_total_samples_sec'] = np.asarray(rec.timing_total_samples, dtype=float)
        arrays[f'{key}__solution_rel_error'] = np.asarray(rec.sol_err_hist, dtype=float)
        arrays[f'{key}__task_metric'] = np.asarray(rec.task_metric_hist, dtype=float)
        arrays[f'{key}__primal_residual'] = np.asarray(rec.primal_residual_hist, dtype=float)
        arrays[f'{key}__dual_residual'] = np.asarray(rec.dual_residual_hist, dtype=float)
    np.savez_compressed(os.path.join(out_dir, 'raw_trajectories.npz'), **arrays)


def run_problem(problem: ExactCompositeProblem, out_dir: str, max_iter: int = 700,
                scan_iters: int = 180,
                timing_repeats: int = 5,
                strict_boundary_audit: bool = True):
    os.makedirs(out_dir, exist_ok=True)
    solver = ExactCompositeSolvers(problem)

    tuned = tune_all(problem, scan_iters)
    csps_cfg = tuned['Relativistic-CSPS']
    nu_selected = float(csps_cfg['mu_damp'])
    mu_f_cert = float(problem.metadata['mu_F_cert'])
    csps_cfg.setdefault('nu_damp', nu_selected)
    csps_cfg.setdefault('mu_F_cert', mu_f_cert)
    csps_cfg.setdefault('theory_regime', 'convex_limit' if nu_selected == 0.0 else
                        'certified_curvature' if nu_selected <= mu_f_cert else 'empirical_mismatch')
    _finalize_boundary_audit(tuned, strict=False)
    # Persist the selected damping and endpoint audit even when the formal
    # boundary gate rejects this instance before locked benchmark runs.
    with open(os.path.join(out_dir, 'selected_parameters_and_boundary_audit.json'), 'w', encoding='utf-8') as f:
        json.dump({'problem': problem.name, 'mu_F_cert': mu_f_cert,
                   'RCSPS': csps_cfg, 'boundary_audit': tuned['boundary_audit']},
                  f, indent=2, ensure_ascii=False)
    if strict_boundary_audit and not tuned['boundary_audit']['passed']:
        raise RuntimeError('Tuning boundary audit failed; selected parameters and audit were saved in '
                           + out_dir)

    fixed_params = tuned['fixed_baselines']
    bt_params = tuned['FISTA-BT']
    adlr_params = tuned['ADLR-FISTA']
    free_params = tuned['Free-FISTA']

    methods = {
        'FISTA': lambda: solver.fista(max_iter=max_iter, step=fixed_params['FISTA']['step']),
        'FISTA-BT': lambda: solver.fista_bt(
            max_iter=max_iter, L0=bt_params['L0'],
            rho_bt=bt_params['rho_bt'], delta=bt_params['delta']),
        'ADLR-FISTA': lambda: solver.adaptive_restart_fista(
            max_iter=max_iter, step=adlr_params['step'],
            estimated_ratio=adlr_params['estimated_ratio'],
            C=adlr_params['C'], alpha=adlr_params['alpha']),
        'Free-FISTA': lambda: solver.free_fista(
            max_iter=max_iter,
            L0=free_params['L0'],
            rho_bt=free_params['rho'],
            delta=free_params['delta'],
            C=free_params['C'],
            Lmin=free_params['Lmin'],
        ),
        'Relativistic-CSPS': lambda: solver.relativistic_csps(
            max_iter=max_iter,
            tau=tuned['Relativistic-CSPS']['tau'],
            mu_damp=tuned['Relativistic-CSPS']['mu_damp'],
            prox_scale=tuned['Relativistic-CSPS']['prox_scale'],
            delta_rel=tuned['Relativistic-CSPS']['delta_rel'],
        ),
        'ADMM': lambda: solver.admm(max_iter=max_iter, rho=tuned['ADMM']['rho']),
    }

    records: Dict[str, RunRecord] = {}
    summary: Dict[str, Dict[str, float]] = {}
    thresholds = [1e-2, 1e-4, 1e-6]

    for name, runner in methods.items():
        rec = run_with_median_timing(runner, timing_repeats)
        records[name] = rec
        info = summarize_solution(problem, rec)
        for thr in thresholds:
            info[f'time_to_relative_gap_{thr:.0e}'] = gap_threshold_time(problem, rec, thr)
        summary[name] = info

    task_type = problem.metadata.get('task_type', '')

    payload = {
        'problem': problem.name,
        'mu_F_cert': float(problem.metadata['mu_F_cert']),
        'nu_damp_selected': float(tuned['Relativistic-CSPS']['mu_damp']),
        'damping_theory_regime': tuned['Relativistic-CSPS']['theory_regime'],
        'L_estimate': float(problem.L),
        'lambda_min_exact': float(problem.metadata.get('lambda_min_exact', float('nan'))),
        'lambda_max_exact': float(problem.metadata.get('lambda_max_exact', float('nan'))),
        'condition_number_exact': float(problem.metadata.get('condition_number_exact', float('nan'))),
        'nominal_cond': float(problem.metadata.get('nominal_cond', float('nan'))),
        'true_objective_star': float(problem.f_star),
        'fixed_params': fixed_params,
        'algorithm_references': ALGORITHM_REFERENCES,
        'tuned': tuned,
        'protocol': {
            'fixed_problem_seed': problem.metadata.get('seed'),
            'protocol_version': PROTOCOL_VERSION,
            'instance_wise_tuning': True,
            'shared_family_tuning': False,
            'timing_repeats': int(timing_repeats),
            'boundary_audit': tuned.get('boundary_audit', {}),
            'algorithms': PLOT_ORDER,
            'admm_stopping_rule': 'fixed iteration budget; no residual early stopping',
            'python': sys.version.split()[0],
            'platform': platform.platform(),
            'numpy': np.__version__,
            'plot_gap_floor': gap_floor_for_plot(problem.f_star),
            'plot_gap_floor_rule': (
                'fixed 1e-14 floor applied only after cancellation-free '
                'objective-gap evaluation; log-axis bottom is 3e-15 to retain '
                'whitespace below the clipped tails, with labeled major ticks '
                'at 1e-1, 1e-3, ..., 1e-13 on every subplot'
            ),
            'objective_gap_evaluation': (
                '0.5*(x-x_star)^T H (x-x_star) + '
                'D_h(x,x_star;s_star), with -grad g(x_star)=lambda*s_star'
            ),
            'raw_objective_values_preserved': True,
            'solution_error_metric': '||x_k-x_star||_2 / ||x_star||_2',
        },
        'tuning_fairness_note': (
            'FISTA uses canonical 1/L. FISTA-BT, ADLR-FISTA, Free-FISTA, Exact-ADMM '
            'and Relativistic-CSPS use predeclared grids and the same fixed-horizon log-relative-gap AUC. '
            'Each fixed-seed problem is tuned independently, then rerun after parameters are locked.'
        ),
        'summary': summary,
    }

    with open(os.path.join(out_dir, f'{problem.name}_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, f'{problem.name}_summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f'Problem: {problem.name}\n')
        f.write(f'Task type: {problem.metadata.get("task_type")}\n')
        f.write(f'L estimate: {problem.L:.8e}\n')
        f.write(f'Nominal cond parameter: {problem.metadata.get("nominal_cond", float("nan"))}\n')
        f.write(f'Exact lambda_min(H): {problem.metadata.get("lambda_min_exact", float("nan")):.8e}\n')
        f.write(f'Exact lambda_max(H): {problem.metadata.get("lambda_max_exact", float("nan")):.8e}\n')
        f.write(f'Exact condition number: {problem.metadata.get("condition_number_exact", float("nan")):.8e}\n')
        f.write(f'True objective f(x_star): {problem.f_star:.12e}\n')
        f.write(f'Known exact optimizer available: yes\n\n')
        f.write('Fixed baseline parameters\n')
        for k, v in fixed_params.items():
            f.write(f'{k}: {v}\n')
        f.write('\nTuned parameters\n')
        for k, v in tuned.items():
            f.write(f'{k}: {v}\n')
        f.write('\nFair tuning protocol\n')
        f.write(payload['tuning_fairness_note'] + '\n')
        f.write('\nMethod summaries\n')
        for name, vals in summary.items():
            f.write(name + '\n')
            for kk, vv in vals.items():
                f.write(f'  {kk}: {vv}\n')
            f.write('\n')

    save_raw_trajectories(records, out_dir)

    return payload, records


def make_group_problem_for_experiment(
    *,
    label: str,
    seed: int,
    cond: float,
    rank: int,
    beta: float,
    n: int = 800,
    group_size: int = 8,
    active_groups: int = 10,
    lam: float = 0.09,
    conditioning: str = 'stiff_pathological',
) -> ExactCompositeProblem:
    """Build one exact group-sparse quadratic problem and attach experiment metadata."""
    problem = make_exact_group_problem(
        seed=seed,
        n=n,
        group_size=group_size,
        active_groups=active_groups,
        lam=lam,
        cond=cond,
        rank=rank,
        beta=beta,
    )
    problem.name = f'exact_group_lasso_quadratic_{label}'
    problem.metadata['problem_conditioning'] = conditioning
    problem.metadata['experiment_label'] = label
    problem.metadata['nominal_stiffness_ratio_sqrt_cond'] = float(math.sqrt(cond))
    problem.metadata['lowrank_rank'] = int(rank)
    problem.metadata['lowrank_beta'] = float(beta)
    return problem


def cond_label(cond: float) -> str:
    """Readable tag for nominal condition number, e.g. 1e03, 1e04."""
    return f"kappa_{cond:.0e}".replace('+', '').replace('-', 'm')


def parse_args():
    import argparse
    ap = argparse.ArgumentParser(description='Paper-final deterministic group-sparse condition sweep.')
    ap.add_argument('--out-root', default='results_group_lasso_paper')
    ap.add_argument('--replot-from', metavar='RESULT_DIR', help='redraw saved trajectories without running solvers')
    ap.add_argument('--seed', type=int, default=1, help='Fixed benchmark-instance seed; not a repeated experimental factor.')
    ap.add_argument('--max-iter', type=int, default=700)
    ap.add_argument('--scan-iters', type=int, default=180)
    ap.add_argument('--timing-repeats', type=int, default=5,
                    help='Locked-run repetitions; median timing is plotted and IQR is saved.')
    ap.add_argument('--allow-boundary-winners', action='store_true',
                    help='Diagnostic only: retain results when an expanded-grid endpoint wins.')
    ap.add_argument('--quick', action='store_true')
    return ap.parse_args()


def main():
    args = parse_args()
    if args.replot_from:
        replot_saved_results(args.replot_from, args.out_root)
        return
    assert 'ADLR-FISTA' in PLOT_ORDER and 'ADR' not in PLOT_ORDER and 'MFISTA' not in PLOT_ORDER
    print(f'[release] RUNNING {RELEASE_SCRIPT}')
    print(
        f'[protocol] {PROTOCOL_VERSION}; objective-gap display floor is '
        f'{GAP_FLOOR:.0e} after cancellation-free gap evaluation'
    )
    if args.quick:
        args.max_iter = min(args.max_iter, 60)
        args.scan_iters = min(args.scan_iters, 20)
        args.timing_repeats = 1
        args.allow_boundary_winners = True
    out_root = args.out_root
    os.makedirs(out_root, exist_ok=True)

    # Problem setting is inherited from the condition-sweep file, but only
    # group sparse / group lasso is kept.  Fixed-step CSPS and backtracking
    # CSPS variants are removed; Relativistic-CSPS is added as the proposed method.
    experiment_specs = [
        {
            'family': 'group_lasso',
            'label': 'normal_group_sparse_cond30',
            'seed': args.seed,
            'cond': 30.0,
            'rank': 5,
            'beta': 0.02,
            'conditioning': 'normal_no_extra_pathology',
            'description': 'normal group-sparse problem without extra pathological/stiff coupling',
        },
    ]

    # Retained paper condition sweep: 1e3, 1e4 and 1e6. The 1e8 case is removed.
    for cond in [1e3, 1e4, 1e6]:
        experiment_specs.append({
            'family': 'group_lasso',
            'label': f'stiff_group_sparse_{cond_label(cond)}',
            'seed': args.seed,
            'cond': float(cond),
            'rank': 18,
            'beta': 0.18,
            'conditioning': 'pathological_stiff_group_sparse',
            'description': 'pathological/stiff group-sparse condition sweep with stronger low-rank coupling',
        })

    problems: List[Tuple[Dict[str, object], ExactCompositeProblem]] = []
    for spec in experiment_specs:
        problem = make_group_problem_for_experiment(
            label=spec['label'], seed=spec['seed'], cond=spec['cond'],
            rank=spec['rank'], beta=spec['beta'], conditioning=spec['conditioning'],
        )
        problems.append((spec, problem))

    print('[tuning] tuning every fixed-seed condition setting independently')

    all_summary, all_payloads, sweep_rows, panel_cases = {}, {}, [], []
    for spec, problem in problems:
        print(f"Running {problem.name}: fixed_seed={spec['seed']}, kappa={spec['cond']:.3e}")
        case_dir = os.path.join(out_root, 'data', spec['label'])
        payload, records = run_problem(
            problem, case_dir, max_iter=args.max_iter, scan_iters=args.scan_iters,
            timing_repeats=args.timing_repeats,
            strict_boundary_audit=not args.allow_boundary_winners,
        )
        panel_cases.append({
            'cond': float(spec['cond']),
            'f_star': float(problem.f_star),
            'records': records,
        })
        all_summary[problem.name] = payload['summary']
        all_payloads[problem.name] = payload
        for method_name, vals in payload['summary'].items():
            row = {'problem': problem.name, 'experiment_label': spec['label'],
                   'fixed_seed': spec['seed'], 'nominal_cond': float(spec['cond']),
                   'method': method_name,
                   'mu_F_cert': float(problem.metadata['mu_F_cert']),
                   'nu_damp_selected': float(payload['nu_damp_selected']),
                   'damping_theory_regime': payload['damping_theory_regime']}
            row.update(vals)
            sweep_rows.append(row)

    # File names match the existing manuscript includes, not figure order.
    save_condition_sweep_panel_plot(panel_cases, os.path.join(out_root, 'assets', 'figure-06.pdf'), use_wallclock=False)
    save_condition_sweep_panel_plot(panel_cases, os.path.join(out_root, 'assets', 'figure-05.pdf'), use_wallclock=True)

    with open(os.path.join(out_root, 'all_summary.json'), 'w', encoding='utf-8') as f:
        json.dump(all_summary, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_root, 'all_payloads.json'), 'w', encoding='utf-8') as f:
        json.dump(all_payloads, f, indent=2, ensure_ascii=False)

    # Compact CSV table for quick plotting/statistical analysis across settings.
    try:
        import csv
        csv_path = os.path.join(out_root, 'group_sparse_condition_sweep_summary.csv')
        if sweep_rows:
            keys = sorted({k for row in sweep_rows for k in row.keys()})
            with open(csv_path, 'w', newline='', encoding='utf-8') as cf:
                writer = csv.DictWriter(cf, fieldnames=keys)
                writer.writeheader()
                writer.writerows(sweep_rows)
    except Exception as exc:
        print('Warning: failed to write compact summary CSV:', exc)

    with open(os.path.join(out_root, 'readme.txt'), 'w', encoding='utf-8') as f:
        f.write('Group-sparse exact-solution benchmark for Relativistic-CSPS with FISTA-family baselines and ADMM.\n')
        f.write('Algorithms: FISTA, FISTA-BT, ADLR-FISTA, Free-FISTA, Exact-ADMM, Relativistic-CSPS.\n')
        f.write('Every tunable method is tuned independently for each fixed-seed problem using a predeclared grid, the same log-relative-gap AUC and the same scan horizon.\n')
        f.write('A2: mu_F_cert=min(diag(H)) is a problem lower bound; algorithmic damping nu is selected on the declared grid and audited separately.\n')
        f.write('KKT-consistent coupling: lambda=2*prox_scale*tau*tau_eff and p_hat=p_half-2*tau*u.\n')
        f.write('Only the group_lasso / group sparse problem family is kept.\n')
        f.write('Normal setting: cond=30, rank=5, beta=0.02.\n')
        f.write('Pathological/stiff sweep: cond in {1e3, 1e4, 1e6}, rank=18, beta=0.18. The 1e8 case is removed.\n')
        f.write('Paper figures: assets/figure-06.pdf (iterations) and assets/figure-05.pdf (time); four panels at kappa=30, 1e3, 1e4, 1e6.\n')
        f.write('All problems have known exact minimizer x_star by KKT construction.\n')
        f.write('Relative solution error: ||x_k-x_star||_2 / ||x_star||_2.\n')
        f.write(
            f'Objective-gap display floor: fixed {GAP_FLOOR}; this is applied '
            'only after cancellation-free quadratic-plus-Bregman gap '
            'evaluation and affects plots only.\n'
        )
        f.write(
            f'Log-axis display bottom: {DISPLAY_Y_MIN}; labeled major ticks: '
            + ', '.join(f'{tick:.0e}' for tick in DISPLAY_Y_TICKS)
            + '; every subplot shows its own y-axis tick labels.\n'
        )
        f.write('Raw objective values and stable objective gaps are both saved in raw_trajectories.npz.\n')
        f.write(f'Solution-error plotting floor: ERR_FLOOR={ERR_FLOOR}.\n')
        f.write(f'Max iterations per run: {args.max_iter}; tuning scan iterations: {args.scan_iters}.\n')
        f.write(f'Fixed benchmark-instance seed: {args.seed}; timing repeats: {args.timing_repeats}.\n')

    print('Done. Results saved to', out_root)


if __name__ == '__main__':
    main()
