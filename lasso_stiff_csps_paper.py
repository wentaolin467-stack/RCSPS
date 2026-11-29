# -*- coding: utf-8 -*-
"""Section 6.1: exact-solution stiff LASSO, seed 7, d=1200, kappa=1e4.
Only the moderate_ill_lasso_kappa_1e4_midcurv instance used in the manuscript is run.
The original formal solvers, fixed tuning grids, scores and timing protocol are retained.
Outputs: assets/figure-01.pdf (vector), figure-01.png (preview), raw NPZ and parameter audits.
Usage: python lasso_stiff_csps_paper.py
Replot: python lasso_stiff_csps_paper.py --replot-from OLD_RESULT_DIR
The legacy mu_damp parameter still defines gamma=3*sqrt(mu_damp)*coth(sqrt(mu_damp)*t).
For a manuscript using gamma=3*mu*coth(mu*t), mu_article=sqrt(mu_damp).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import tempfile
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "lasso_stiff_matplotlib"))
import matplotlib
matplotlib.use("Agg")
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
    "Relativistic-CSPS": dict(linewidth=2.6, linestyle="-", marker="^", zorder=22),
    "FISTA": dict(linewidth=1.7, linestyle="-", zorder=5),
    "FISTA-BT": dict(linewidth=1.7, linestyle="--", zorder=6),
    "ADLR-FISTA": dict(linewidth=1.7, linestyle="-.", zorder=8),
    "Free-FISTA": dict(linewidth=1.9, linestyle=":", zorder=7),
    "ADMM": dict(linewidth=1.7, linestyle="-", zorder=4),
}


def _plot_kwargs(name: str, n: int) -> Dict[str, Any]:
    """Match the companion group-sparse paper figure styling."""
    style = dict(PLOT_STYLE.get(name, {}))
    if style.get("marker") is not None:
        style["markevery"] = max(1, n // 14)
        style["markersize"] = 4.5
    return style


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


Array = np.ndarray
PROTOCOL_VERSION = "RELCSPS_PAPER_V6_LASSO_EXACT_ADMM_A2_INDEPENDENT_DAMPING"
GAP_FLOOR = 1e-14
TUNING_FLOOR = 1e-12
ERR_FLOOR = 1e-14

# Paper-final, predeclared grids.  These are shared with the companion
# group-sparse and real-data scripts wherever the parameter has the same
# meaning.  The old boundary winners are retained as interior points and one
# or more sentinel values are added beyond every previously active boundary.
CSPS_TAU_MULT_GRID = [0.50, 1.00, 1.50, 2.00, 3.00, 4.00, 5.00,
                      6.00, 8.00, 10.00, 12.00, 16.00, 20.00]
CSPS_MU_DAMP_GRID = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0]
# A2: this is the algorithmic nu grid; the objective's mu_F_cert is separate.
CSPS_DELTA_REL_GRID = [1e-10, 1e-8, 1e-6, 1e-2, 1.0, 100.0, 1e4]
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
    "FISTA": "Beck and Teboulle, SIAM J. Imaging Sci., 2009, doi:10.1137/080716542",
    "FISTA-BT": "Aujol et al., SIAM J. Optimization, 2024, FISTA-adaBT / Algorithm 1",
    "ADLR-FISTA": "Aujol, Dossal, Labarriere and Rondepierre, JOTA, 2025, FISTA Restart Using an Automatic Estimation of the Growth Parameter",
    "Free-FISTA": "Aujol et al., SIAM J. Optimization, 2024, doi:10.1137/23M158961X",
    "ADMM": "Boyd et al., Foundations and Trends in Machine Learning, 2011",
    "Relativistic-CSPS": "Proposed method in the accompanying paper",
}

PLOT_ORDER = ["Relativistic-CSPS", "FISTA", "FISTA-BT", "ADLR-FISTA", "Free-FISTA", "ADMM"]

LEGEND_LABELS = {
    "Relativistic-CSPS": "RCSPS",
}


def _legend_label(name: str) -> str:
    """Return the publication-facing legend label for an internal method name."""
    return LEGEND_LABELS.get(name, name)




def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    return obj


def soft_threshold(x: Array, th: float) -> Array:
    return np.sign(x) * np.maximum(np.abs(x) - th, 0.0)


def support_f1(x: Array, x_true: Array, tol: float = 1e-8) -> float:
    pred = set(np.flatnonzero(np.abs(x) > tol).tolist())
    truth = set(np.flatnonzero(np.abs(x_true) > tol).tolist())
    tp = len(pred & truth)
    fp = len(pred - truth)
    fn = len(truth - pred)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return float(2.0 * prec * rec / max(prec + rec, 1e-15))


def rel_error(x: Array, x_true: Array) -> float:
    return float(np.linalg.norm(x - x_true) / (np.linalg.norm(x_true) + 1e-15))


def rho_timevarying(mu_damp: float, t0: float, t1: float) -> float:
    t0 = max(float(t0), 1e-12)
    t1 = max(float(t1), t0 + 1e-15)
    if mu_damp <= 1e-15:
        return (t0 / t1) ** 3
    a = math.sqrt(mu_damp)
    def log_sinh_pos(x: float) -> float:
        if x < 20.0:
            return math.log(max(math.sinh(x), 1e-300))
        return x-math.log(2.0)+math.log1p(-math.exp(-2.0*x))
    return float(math.exp(3.0*(log_sinh_pos(a*t0)-log_sinh_pos(a*t1))))


class LowRankSPD:
    """H = diag(d) + beta U U^T with cheap matvec and Woodbury solve."""
    def __init__(self, diag: Array, U: Optional[Array] = None, beta: float = 0.0):
        self.diag = np.asarray(diag, dtype=float)
        self.U = np.asarray(U, dtype=float) if U is not None else np.zeros((self.diag.size, 0))
        self.beta = float(beta)
        self.n = int(self.diag.size)
        self.rank = int(self.U.shape[1]) if self.U.ndim == 2 else 0
        self._cache: Dict[float, Tuple[Array, Array]] = {}

    def matvec(self, x: Array) -> Array:
        y = self.diag * x
        if self.rank > 0 and abs(self.beta) > 0.0:
            y = y + self.beta * (self.U @ (self.U.T @ x))
        return y

    def solve(self, rhs: Array, shift: float = 0.0) -> Array:
        ds = self.diag + shift
        inv_ds = 1.0 / np.maximum(ds, 1e-300)
        if self.rank == 0 or abs(self.beta) <= 0.0:
            return inv_ds * rhs
        key = float(shift)
        if key not in self._cache:
            DinvU = inv_ds[:, None] * self.U
            small = (1.0 / max(self.beta, 1e-300)) * np.eye(self.rank) + self.U.T @ DinvU
            small_inv = np.linalg.inv(small)
            self._cache[key] = (DinvU, small_inv)
        DinvU, small_inv = self._cache[key]
        Dinv_rhs = inv_ds * rhs
        return Dinv_rhs - DinvU @ (small_inv @ (self.U.T @ Dinv_rhs))

    def power_L(self, seed: int = 0, iters: int = 80) -> float:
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

    def exact_eigs_small(self) -> Optional[Array]:
        if self.n > 2500:
            return None
        M = np.diag(self.diag)
        if self.rank > 0 and abs(self.beta) > 0.0:
            M += self.beta * (self.U @ self.U.T)
        return np.linalg.eigvalsh(M)


@dataclass
class LassoProblem:
    name: str
    H: LowRankSPD
    c: Array
    lam: float
    x_star: Array
    z_star: Array
    x0: Array
    metadata: Dict[str, Any] = field(default_factory=dict)

    def g(self, x: Array) -> float:
        d = x - self.c
        return 0.5 * float(d @ self.H.matvec(d))

    def grad_g(self, x: Array) -> Array:
        return self.H.matvec(x - self.c)

    def h(self, x: Array) -> float:
        return self.lam * float(np.sum(np.abs(x)))

    def obj(self, x: Array) -> float:
        return self.g(x) + self.h(x)

    def prox_h(self, x: Array, step: float) -> Array:
        return soft_threshold(x, step * self.lam)

    def true_gap(self, x: Array) -> float:
        """Compute F(x)-F(x*) directly from the KKT/Bregman identity.

        Directly subtracting obj(x)-obj(x_star) can suffer catastrophic
        cancellation on stiff exact-solution instances because f_star may be
        large while the true gap is small.  Since

            0 in H(x*-c) + lambda z*,

        we use

            F(x)-F(x*) = 0.5 (x-x*)^T H (x-x*)
                         + lambda (||x||_1-||x*||_1-z*^T(x-x*)).
        """
        d = x - self.x_star
        quad = 0.5 * float(d @ self.H.matvec(d))
        nonsmooth_breg = self.lam * (float(np.sum(np.abs(x))) - float(np.sum(np.abs(self.x_star))) - float(self.z_star @ d))
        return float(max(quad + nonsmooth_breg, 0.0))

    @property
    def L(self) -> float:
        return float(self.metadata["L"])

    @property
    def f_star(self) -> float:
        return float(self.metadata["f_star"])


def make_stiff_exact_lasso(
    *,
    scenario_name: Optional[str] = None,
    seed: int = 0,
    n: int = 1200,
    sparsity: int = 50,
    kappa: float = 1e6,
    lam: float = 1e-3,
    rank: int = 4,
    beta: float = 1e-4,
    active_low_frac: float = 0.15,
    active_curv_min: float = 1e-3,
    active_curv_max: float = 1e-1,
    target_initial_gap: float = 1.0,
) -> LassoProblem:
    """Create an exact-solution stiff LASSO instance.

    Most nonzeros of x_star are in the lowest-curvature coordinates.  This makes
    the informative sparse signal live in the stiff/slow subspace.
    """
    rng = np.random.default_rng(seed)
    diag_sorted = np.geomspace(1.0 / kappa, 1.0, num=n)
    # Earlier versions placed the support in the absolute smallest curvatures.
    # Then F(0)-F(x*) = 0.5*x*^T H x* became as small as 1e-6--1e-5,
    # so many methods looked "non-convergent" in x while already being
    # almost optimal in objective.  Here the support is sampled from a
    # low-to-medium curvature band and then the amplitude is normalized to a
    # target initial objective gap.
    band = np.flatnonzero((diag_sorted >= active_curv_min) & (diag_sorted <= active_curv_max))
    if band.size < sparsity:
        # Fallback: use the lowest active_low_frac portion but avoid the very
        # smallest 1% coordinates when possible.
        start = min(max(int(0.01 * n), 0), n - sparsity)
        stop = max(start + sparsity, max(sparsity * 4, int(active_low_frac * n)))
        band = np.arange(start, min(stop, n))
    active_sorted = rng.choice(band, size=sparsity, replace=False)
    perm = rng.permutation(n)
    diag = diag_sorted[perm]
    # map sorted indices to permuted coordinates
    inv_perm = np.empty(n, dtype=int)
    inv_perm[perm] = np.arange(n)
    active = inv_perm[active_sorted]

    if rank > 0 and beta > 0:
        U = rng.normal(size=(n, rank))
        # Make low-rank directions not exactly aligned with coordinate axes.
        U, _ = np.linalg.qr(U)
    else:
        U = np.zeros((n, 0))
        beta = 0.0
    H = LowRankSPD(diag=diag, U=U, beta=beta)

    x_star = np.zeros(n)
    signs = rng.choice([-1.0, 1.0], size=sparsity)
    x_star[active] = signs * rng.uniform(0.7, 1.5, size=sparsity)
    # Normalize the signal so that the raw true gap at x0=0 is informative.
    # For KKT-constructed LASSO, F(0)-F(x*) = 0.5*x*^T H x* when z*_S=sign(x*_S).
    init_quad = 0.5 * float(x_star @ H.matvec(x_star))
    if target_initial_gap > 0 and init_quad > 1e-300:
        x_star *= math.sqrt(float(target_initial_gap) / init_quad)

    z_star = np.zeros(n)
    z_star[active] = np.sign(x_star[active])
    # On inactive coordinates z=0 is a valid subgradient.  This avoids enormous
    # artificial c-components in ultra-flat inactive coordinates.
    inactive = np.setdiff1d(np.arange(n), active, assume_unique=False)
    z_star[inactive] = 0.0

    c = x_star + H.solve(lam * z_star, shift=0.0)
    x0 = np.zeros(n)
    tmp = LassoProblem("tmp", H, c, lam, x_star, z_star, x0, {})
    eigs = H.exact_eigs_small()
    if eigs is not None:
        L_est = float(np.max(eigs))
    else:
        # Rayleigh quotients from finite power iteration are not upper bounds.
        # lambda_max(D + beta U U.T) <= max(diag(D)) + max(beta, 0) ||U||_2^2.
        norm_u = np.linalg.norm(H.U, 2) if H.rank > 0 else 0.0
        L_est = float(np.max(H.diag)) + max(H.beta, 0.0) * norm_u**2
    L_est *= 1.0 + 1e-12  # Small margin for floating-point eigensolver error.
    meta = {
        "seed": seed,
        "n": n,
        "sparsity": sparsity,
        "nominal_kappa": float(kappa),
        "lambda": float(lam),
        "rank": int(rank),
        "beta": float(beta),
        "L": float(L_est),
        "mu_F_cert": float(np.min(diag)),
        "mu_F_source": "min(diag(H)); beta*U*U.T is positive semidefinite",
        "f_star": float(tmp.obj(x_star)),
        "active_low_frac": float(active_low_frac),
        "active_curv_min": float(active_curv_min),
        "active_curv_max": float(active_curv_max),
        "target_initial_gap": float(target_initial_gap),
        "actual_initial_gap": float(tmp.true_gap(x0)),
        "experiment_design": "support in low-to-medium curvature band; amplitude normalized so raw F(0)-F(x*) is informative",
        "scenario_name": scenario_name,
    }
    if eigs is not None:
        meta.update({
            "lambda_min_exact": float(np.min(eigs)),
            "lambda_max_exact": float(np.max(eigs)),
            "condition_number_exact": float(np.max(eigs) / max(np.min(eigs), 1e-300)),
        })
    name = scenario_name if scenario_name else f"stiff_exact_lasso_kappa_{kappa:.0e}"
    return LassoProblem(name, H, c, lam, x_star, z_star, x0, meta)


@dataclass
class RunRecord:
    x: Array
    obj_hist: List[float]
    gap_hist: List[float]
    best_hist: List[float]
    time_hist: List[float]
    err_hist: List[float]
    support_f1_hist: List[float]
    time_q1_hist: List[float] = field(default_factory=list)
    time_q3_hist: List[float] = field(default_factory=list)
    timing_total_samples: List[float] = field(default_factory=list)


class Solvers:
    def __init__(self, p: LassoProblem):
        self.p = p

    def _new_record(self):
        return [], [], [], [], [], []

    def _append(self, x, obj, gap, best, tm, err, sf1, best_val, t0):
        fx = self.p.obj(x)
        gtrue = self.p.true_gap(x)
        best_val = min(best_val, gtrue)
        obj.append(float(fx))
        gap.append(float(gtrue))
        best.append(float(best_val))
        tm.append(float(time.perf_counter() - t0))
        err.append(rel_error(x, self.p.x_star))
        sf1.append(support_f1(x, self.p.x_star))
        return best_val

    def ista(self, max_iter: int, step: Optional[float] = None) -> RunRecord:
        p = self.p
        x = p.x0.copy()
        step = 1.0 / p.L if step is None else float(step)
        obj, gap, best, tm, err, sf1 = self._new_record()
        best_val = float("inf")
        t0 = time.perf_counter()
        for _ in range(max_iter):
            x = p.prox_h(x - step * p.grad_g(x), step)
            best_val = self._append(x, obj, gap, best, tm, err, sf1, best_val, t0)
        return RunRecord(x, obj, gap, best, tm, err, sf1)

    def fista(self, max_iter: int, step: Optional[float] = None) -> RunRecord:
        p = self.p
        x = p.x0.copy()
        y = x.copy()
        t = 1.0
        step = 1.0 / p.L if step is None else float(step)
        obj, gap, best, tm, err, sf1 = self._new_record()
        best_val = float("inf")
        t0 = time.perf_counter()
        for _ in range(max_iter):
            x_old = x.copy()
            x = p.prox_h(y - step * p.grad_g(y), step)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = x + (t - 1.0) / t_next * (x - x_old)
            t = t_next
            best_val = self._append(x, obj, gap, best, tm, err, sf1, best_val, t0)
        return RunRecord(x, obj, gap, best, tm, err, sf1)

    def fista_bt(
        self,
        max_iter: int,
        L0: Optional[float] = None,
        rho_bt: float = 0.8,
        delta: float = 0.95,
        epsilon: float = 0.0,
        max_backtracks: int = 500,
    ) -> RunRecord:
        """Paper-style FISTA-adaBT baseline used in the group-sparse experiment."""
        p = self.p
        x = p.x0.copy(); x_prev = p.x0.copy()
        L0 = float(p.L if L0 is None else L0)
        tau = 1.0 / max(L0, 1e-18)
        t = 1.0; forward = True
        obj, gap, best, tm, err, sf1 = self._new_record()
        best_val = float("inf"); t0 = time.perf_counter()
        for _ in range(max_iter):
            if forward:
                tau = tau / max(delta, 1e-12)
            accepted = False
            j = 0
            while j < max_backtracks:
                tau_trial = max((rho_bt ** j) * tau, 1e-18)
                t_trial = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t * tau / tau_trial))
                y = x + (t - 1.0) / t_trial * (x - x_prev)
                gy = p.grad_g(y)
                z = p.prox_h(y - tau_trial * gy, tau_trial)
                diff = z - y
                breg = p.g(z) - p.g(y) - float(gy @ diff)
                dn2 = float(diff @ diff)
                if breg <= dn2 / (2.0 * tau_trial) + 1e-12:
                    accepted = True
                    break
                j += 1
            if not accepted:
                tau_trial = max((rho_bt ** max_backtracks) * tau, 1e-18)
                t_trial = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t * tau / tau_trial))
                y = x + (t - 1.0) / t_trial * (x - x_prev)
                gy = p.grad_g(y)
                z = p.prox_h(y - tau_trial * gy, tau_trial)
                diff = z - y
                breg = p.g(z) - p.g(y) - float(gy @ diff)
                dn2 = float(diff @ diff)
            forward = breg <= rho_bt * dn2 / (2.0 * tau_trial) + 1e-12
            x_prev = x.copy(); x = z.copy(); tau = tau_trial; t = t_trial
            best_val = self._append(x, obj, gap, best, tm, err, sf1, best_val, t0)
            if epsilon > 0.0 and math.sqrt(max(dn2, 0.0)) < epsilon:
                break
        return RunRecord(x, obj, gap, best, tm, err, sf1)

    def adaptive_restart_fista(
        self,
        max_iter: int,
        step: Optional[float] = None,
        estimated_ratio: float = 1.0,
        C: float = 6.38,
        alpha: float = 3.0,
        epsilon: float = 0.0,
    ) -> RunRecord:
        """Paper-style ADLR/FISTA automatic-restart baseline."""
        p = self.p
        step = 1.0 / p.L if step is None else float(step)
        x = p.x0.copy()
        nblock = max(1, int(2.0 * C * math.sqrt(max(estimated_ratio, 1e-18))))
        i_total = 0
        obj_estimate = [float(p.obj(x))]
        n_tab = [nblock]
        obj, gap, best, tm, err, sf1 = self._new_record()
        best_val = float("inf"); t0 = time.perf_counter()
        while i_total < max_iter:
            block_len = min(nblock, max_iter - i_total)
            y = x.copy()
            t_block = 1.0
            for i in range(1, block_len + 1):
                x_old = x.copy()
                x = p.prox_h(y - step * p.grad_g(y), step)
                diff = x - y
                t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t_block * t_block))
                y = x + (i - 1.0) / (i + alpha - 1.0) * (x - x_old)
                t_block = t_next
                i_total += 1
                best_val = self._append(x, obj, gap, best, tm, err, sf1, best_val, t0)
                if epsilon > 0.0 and np.linalg.norm(diff) < epsilon:
                    break
            obj_estimate.append(float(p.obj(x)))
            if len(obj_estimate) >= 3:
                oa = np.asarray(obj_estimate)
                na = np.asarray(n_tab, dtype=float)
                denom = oa[1:-1] - oa[-1]
                numer = oa[:-2] - oa[-1]
                valid = (denom > 1e-300) & (numer > 0)
                if np.any(valid):
                    tab_mu = (4.0 / (step * (na[:-1][valid] + 1.0) ** 2)) * (numer[valid] / denom[valid])
                    mu_est = float(np.min(tab_mu))
                    if mu_est > 0 and nblock <= C / math.sqrt(max(step * mu_est, 1e-300)):
                        nblock = min(2 * nblock, max_iter)
            n_tab.append(nblock)
            if i_total >= max_iter:
                break
        return RunRecord(x, obj, gap, best, tm, err, sf1)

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
        p = self.p
        if not (0.0 < rho_bt < 1.0 and 0.0 < delta <= 1.0):
            raise ValueError("Free-FISTA requires rho in (0,1), delta in (0,1].")
        C = float(6.38 / math.sqrt(rho_bt) if C is None else C)
        Lmin = float(1e-12 * p.L if Lmin is None else Lmin)
        L_plus = max(float(p.L if L0 is None else L0), Lmin)
        nblock = max(1, int(math.floor(2.0 * C)))
        x_plus = p.x0.copy()
        total = 0
        restart_values: List[float] = [float(p.obj(p.x0))]
        block_lengths: List[int] = []
        obj, gap, best, tm, err, sf1 = self._new_record()
        best_val = float("inf")
        t0 = time.perf_counter()

        def fista_adabt(x_start: Array, L_start: float, length: int) -> Tuple[Array, float]:
            nonlocal best_val
            x = x_start.copy(); x_prev = x.copy()
            tau = 1.0 / max(L_start, Lmin); tk = 1.0
            for _ in range(length):
                tau0 = min(tau / delta, 1.0 / Lmin)
                for j in range(max_backtracks + 1):
                    tau_trial = max((rho_bt ** j) * tau0, 1e-18)
                    t_trial = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * (tau / tau_trial) * tk * tk))
                    y = x + (tk - 1.0) / t_trial * (x - x_prev)
                    grad_y = p.grad_g(y)
                    x_trial = p.prox_h(y - tau_trial * grad_y, tau_trial)
                    diff = x_trial - y
                    diff_norm_sq = float(diff @ diff)
                    breg = float(p.g(x_trial) - p.g(y) - grad_y @ diff)
                    if breg <= diff_norm_sq / (2.0 * tau_trial) + 1e-12:
                        break
                else:
                    raise RuntimeError("Free-FISTA FISTA-adaBT failed.")
                x_prev, x = x, x_trial
                tau, tk = tau_trial, t_trial
                best_val = self._append(x, obj, gap, best, tm, err, sf1, best_val, t0)
            return x, max(1.0 / tau, Lmin)

        def fb_bt(r: Array, L_start: float) -> Tuple[Array, float]:
            nonlocal best_val
            grad_r = p.grad_g(r)
            for j in range(max_backtracks + 1):
                tau = max((rho_bt ** j) / max(L_start, Lmin), 1e-18)
                r_plus = p.prox_h(r - tau * grad_r, tau)
                diff = r_plus - r
                breg = float(p.g(r_plus) - p.g(r) - grad_r @ diff)
                if breg <= float(diff @ diff) / (2.0 * tau) + 1e-12:
                    break
            else:
                raise RuntimeError("Free-FISTA FB-BT failed.")
            best_val = self._append(r_plus, obj, gap, best, tm, err, sf1, best_val, t0)
            return r_plus, max(1.0 / tau, Lmin)

        while total < max_iter:
            block_len = min(nblock, max_iter - total)
            rj, Lj = fista_adabt(x_plus, L_plus, block_len)
            total += block_len
            restart_values.append(float(p.obj(rj)))
            block_lengths.append(int(nblock))
            if block_len < nblock or total >= max_iter:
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
                        4.0 * numer[valid] /
                        (rho_bt * (ns[:-1][valid] + 1.0) ** 2 * denom[valid])
                    ))
                    if kappa_est > 0 and nblock <= C / math.sqrt(kappa_est):
                        nblock *= 2
            if total < max_iter:
                x_plus, L_plus = fb_bt(rj, Lj)
                total += 1

        return RunRecord(x_plus, obj, gap, best, tm, err, sf1)

    def admm(self, max_iter: int, rho: float) -> RunRecord:
        """Exact scaled two-block ADMM used by the second experiment.

        With the split constraint ``x=z``, the quadratic subproblem is

            (H + rho I) x = H c + rho (z-u),

        and is solved exactly by ``LowRankSPD.solve`` (Woodbury for the
        diagonal-plus-low-rank operator).  No relaxation or inner-iteration
        parameter is introduced, so ADMM tunes only the dimensionless penalty
        ``rho/L``.
        """
        p = self.p
        rho = float(max(rho, 1e-18))
        x = p.x0.copy()
        z = x.copy()
        u = np.zeros_like(x)
        Hc = p.H.matvec(p.c)

        obj, gap, best, tm, err, sf1 = self._new_record()
        best_val = float("inf")
        t0 = time.perf_counter()
        for _ in range(max_iter):
            rhs = Hc + rho * (z - u)
            x = p.H.solve(rhs, shift=rho)
            z = p.prox_h(x + u, 1.0 / rho)
            u = u + x - z
            # Match the second experiment: report the quadratic-block iterate.
            best_val = self._append(x, obj, gap, best, tm, err, sf1, best_val, t0)
        return RunRecord(x, obj, gap, best, tm, err, sf1)

    def relativistic_csps(self, max_iter: int, tau: float, mu_damp: float,
                          delta_rel: float, prox_scale: float = 1.0,
                          t_init: float = 1e-3) -> RunRecord:
        p = self.p
        q = p.x0.copy(); mom = np.zeros_like(q)
        tau = float(max(tau, 1e-18)); delta_rel = float(max(delta_rel, 0.0))
        n_dim = max(q.size, 1); t_now = float(t_init)
        obj, gap, best, tm, err, sf1 = self._new_record()
        best_val = float("inf"); t0 = time.perf_counter()
        for _ in range(max_iter):
            t_next = t_now + tau
            r = math.sqrt(rho_timevarying(mu_damp, t_now, t_next))
            p_tilde = r * mom
            p_half = p_tilde - 2.0 * tau * p.grad_g(q)
            s = math.sqrt(1.0 + delta_rel * float(p_half @ p_half) / n_dim)
            tau_eff = tau / max(s, 1e-15)
            y = q + tau_eff * p_half
            lam_k = 2.0 * prox_scale * tau * tau_eff
            q_new = p.prox_h(y, lam_k)
            u = (y - q_new) / max(lam_k, 1e-15)
            p_hat = p_half - 2.0 * tau * u
            mom = r * p_hat
            q = q_new; t_now = t_next
            best_val = self._append(q, obj, gap, best, tm, err, sf1, best_val, t0)
        return RunRecord(q, obj, gap, best, tm, err, sf1)


# ----------------------------- tuning helpers -----------------------------

def _deterministic_budget_select(candidates: List[Tuple], budget: int, anchors: Optional[List[Tuple]] = None) -> List[Tuple]:
    """Select a deterministic, reproducible subset while preserving anchors and boundaries."""
    # Deduplicate while preserving order.
    seen = set()
    uniq = []
    for c in candidates:
        key = tuple(c)
        if key not in seen:
            uniq.append(c); seen.add(key)
    candidates = uniq
    if budget <= 0 or len(candidates) <= budget:
        return candidates
    selected: List[Tuple] = []
    seen = set()
    for c in (anchors or []):
        key = tuple(c)
        if key in {tuple(x) for x in candidates} and key not in seen:
            selected.append(c); seen.add(key)
    # Uniform deterministic slice over the remaining list.
    remaining = [c for c in candidates if tuple(c) not in seen]
    need = max(budget - len(selected), 0)
    if need > 0 and remaining:
        idx = np.linspace(0, len(remaining) - 1, num=min(need, len(remaining)), dtype=int)
        for i in idx:
            c = remaining[int(i)]
            if tuple(c) not in seen:
                selected.append(c); seen.add(tuple(c))
    return selected[:budget]


def _boundary_report(params: Dict[str, Any], grids: Dict[str, List[Any]], tol: float = 1e-14) -> Dict[str, Any]:
    """Report whether tuned parameters are at current search-grid boundaries."""
    out: Dict[str, Any] = {}
    for key, grid in grids.items():
        if key not in params or not grid:
            continue
        val = params[key]
        lo, hi = grid[0], grid[-1]
        try:
            v = float(val); flo = float(lo); fhi = float(hi)
            at_low = abs(v - flo) <= tol * max(1.0, abs(flo))
            at_high = abs(v - fhi) <= tol * max(1.0, abs(fhi))
        except Exception:
            at_low = (val == lo); at_high = (val == hi)
        out[key] = {
            "value": json_safe(val),
            "grid_min": json_safe(lo),
            "grid_max": json_safe(hi),
            "at_lower_boundary": bool(at_low),
            "at_upper_boundary": bool(at_high),
            "on_boundary": bool(at_low or at_high),
        }
    return out


def _material_boundary_hits(tuned: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Collect selected endpoints of genuinely tuned (non-singleton) grids."""
    hits: List[Dict[str, Any]] = []
    for method in PLOT_ORDER:
        report = tuned.get(method, {}).get("boundary_report", {})
        for parameter, info in report.items():
            if method == "Free-FISTA" and parameter in {"rho", "delta"}:
                continue
            if method == "Relativistic-CSPS" and parameter == "mu_damp" and float(info.get("value", 1.0)) == 0.0:
                continue
            if method == "Relativistic-CSPS" and parameter == "delta_rel" and bool(info.get("at_lower_boundary")):
                continue
            if method in {"FISTA-BT", "Free-FISTA"} and parameter == "L0_over_L" and bool(info.get("at_lower_boundary")):
                continue
            if info.get("grid_min") == info.get("grid_max"):
                continue
            if bool(info.get("on_boundary", False)):
                hits.append({"method": method, "parameter": parameter, **info})
    return hits


def _finalize_boundary_audit(tuned: Dict[str, Any], strict: bool) -> None:
    hits = _material_boundary_hits(tuned)
    accepted: List[Dict[str, Any]] = []
    for method in PLOT_ORDER:
        for parameter, info in tuned.get(method, {}).get("boundary_report", {}).items():
            if not info.get("on_boundary"):
                continue
            reason = None
            if method == "Free-FISTA" and parameter in {"rho", "delta"}:
                reason = "finite paper-compatible algorithm-constant set"
            elif method == "Relativistic-CSPS" and parameter == "mu_damp" and float(info.get("value", 1.0)) == 0.0:
                reason = "nu=0 gives gamma_0(t)=3/t, not zero damping"
            elif method == "Relativistic-CSPS" and parameter == "delta_rel" and info.get("at_lower_boundary"):
                reason = "predeclared numerical nonrelativistic limit delta_rel=1e-10"
            elif method in {"FISTA-BT", "Free-FISTA"} and parameter == "L0_over_L" and info.get("at_lower_boundary"):
                reason = "predeclared numerical initialization floor for an internally backtracking method"
            if reason:
                accepted.append({"method": method, "parameter": parameter,
                                 "reason": reason, **info})
    tuned["boundary_audit"] = {
        "passed": not hits,
        "material_boundary_hits": hits,
        "accepted_nonmaterial_endpoints": accepted,
        "policy": (
            "All formerly selected endpoints were moved into the interior of expanded "
            "predeclared grids. A formal run must not silently accept a new endpoint winner."
        ),
    }
    if hits:
        msg = "Tuning boundary audit failed: " + "; ".join(
            f"{h['method']}.{h['parameter']}={h['value']}" for h in hits
        )
        if strict:
            raise RuntimeError(msg + ". Expand that grid before using the result in the paper.")
        print("[boundary warning] " + msg, flush=True)


def record_score(problem: LassoProblem, rec: RunRecord, horizon: Optional[int] = None) -> float:
    """Fixed-horizon log-relative-true-gap AUC; lower is better.

    This is the common primary selection criterion for every tuned method.
    It measures the whole short-run convergence trajectory instead of only a
    final or lucky best iterate.  Because these instances have an exact KKT-
    constructed optimizer, ``gap_hist`` is the cancellation-safe true gap.
    """
    gaps = np.asarray(rec.gap_hist, dtype=float)
    if gaps.size == 0 or not np.all(np.isfinite(gaps)):
        return float("inf")
    if horizon is not None and gaps.size < int(horizon):
        gaps = np.pad(gaps, (0, int(horizon) - gaps.size), mode="edge")
    initial_gap = max(float(problem.true_gap(problem.x0)), TUNING_FLOOR)
    relative_gap = np.maximum(gaps / initial_gap, TUNING_FLOOR)
    return float(np.mean(np.log10(relative_gap)))


def _time_to_gap_iter(problem: LassoProblem, rec: RunRecord, threshold: float) -> int:
    """Iteration-to-relative-gap threshold, used only as a tie-breaker."""
    gaps = np.asarray(rec.gap_hist, dtype=float)
    if gaps.size == 0 or not np.all(np.isfinite(gaps)):
        return 10**9
    initial_gap = max(float(problem.true_gap(problem.x0)), TUNING_FLOOR)
    relative_gap = gaps / initial_gap
    hit = np.flatnonzero(relative_gap <= float(threshold))
    return int(hit[0] + 1) if hit.size else int(10 * gaps.size)


def _speed_tie_score(problem: LassoProblem, rec: RunRecord) -> float:
    """Speed diagnostic used only for near-ties in the common AUC score."""
    n = max(len(rec.gap_hist), 1)
    return float(sum(_time_to_gap_iter(problem, rec, t) / n
                     for t in (1e-2, 1e-4, 1e-6, 1e-8)))


def _candidate_payload(problem: LassoProblem, rec: RunRecord, score: float) -> Dict[str, Any]:
    gaps = np.asarray(rec.gap_hist, dtype=float)
    initial_gap = max(float(problem.true_gap(problem.x0)), TUNING_FLOOR)
    return {
        "score": float(score),
        "final_gap_scan": float(gaps[-1]) if gaps.size else float("inf"),
        "best_gap_scan": float(np.min(gaps)) if gaps.size else float("inf"),
        "solution_rel_err_scan": float(rec.err_hist[-1]) if rec.err_hist else float("inf"),
        "speed_tie_score": float(_speed_tie_score(problem, rec)),
        "iter_to_relative_gap_1e-2_scan": int(_time_to_gap_iter(problem, rec, 1e-2)),
        "iter_to_relative_gap_1e-4_scan": int(_time_to_gap_iter(problem, rec, 1e-4)),
        "iter_to_relative_gap_1e-6_scan": int(_time_to_gap_iter(problem, rec, 1e-6)),
        "iter_to_relative_gap_1e-8_scan": int(_time_to_gap_iter(problem, rec, 1e-8)),
        "initial_true_gap": float(initial_gap),
    }


def _is_better_tuning_candidate(score: float, speed_tie_score: float,
                                best: Optional[Dict[str, Any]]) -> bool:
    """Use AUC as primary score and iteration speed only on a 1% near-tie."""
    if not np.isfinite(score):
        return False
    if best is None:
        return True
    best_score = float(best.get("score", float("inf")))
    tol = max(1e-12, 0.01 * max(abs(best_score), 1e-14))
    if score < best_score - tol:
        return True
    if abs(score - best_score) <= tol:
        return float(speed_tie_score) < float(best.get("speed_tie_score", float("inf")))
    return False


def tune_csps(problem: LassoProblem, scan_iters: int, budget: int) -> Dict[str, Any]:
    """Expanded predeclared grid for KKT-consistent Relativistic-CSPS."""
    solver = Solvers(problem)
    base_tau = 1.0 / math.sqrt(max(2.0 * problem.L, 1e-18))

    # prox_scale remains fixed, so the proposed method does not gain an extra
    # tuned KKT-coupling degree of freedom.
    tau_mults = CSPS_TAU_MULT_GRID
    mu_damps = CSPS_MU_DAMP_GRID
    delta_rels = CSPS_DELTA_REL_GRID
    if not mu_damps or any(not np.isfinite(v) or v < 0 for v in mu_damps) or sorted(set(mu_damps)) != list(mu_damps):
        raise ValueError("A2 damping grid must be finite, nonnegative, strictly increasing")
    raw_candidates = [(tm, md, dr)
                      for tm in tau_mults for md in mu_damps for dr in delta_rels]
    candidates = _deterministic_budget_select(raw_candidates, budget)

    best = None
    for evaluated, (tm, md, dr) in enumerate(candidates, start=1):
        rec = solver.relativistic_csps(
            scan_iters, tau=tm * base_tau, mu_damp=md,
            delta_rel=dr, prox_scale=1.0)
        score = record_score(problem, rec, horizon=scan_iters)
        payload = _candidate_payload(problem, rec, score)
        if _is_better_tuning_candidate(score, payload["speed_tie_score"], best):
            best = {
                "tau": float(tm * base_tau), "tau_mult": float(tm), "base_tau": float(base_tau),
                "prox_scale": 1.0, "mu_damp": float(md), "delta_rel": float(dr),
                "nu_damp": float(md),
                "mu_F_cert": float(problem.metadata["mu_F_cert"]),
                "theory_regime": ("convex_limit" if md == 0.0 else
                                  "certified_curvature" if md <= problem.metadata["mu_F_cert"]
                                  else "empirical_mismatch"),
                **payload,
                "candidate_count": int(evaluated),
                "tune_method": "A2 fixed-grid search over tau, damping nu, delta; unified log-relative-true-gap AUC; prox_scale fixed to 1.0",
            }
    if best is None:
        raise RuntimeError("CSPS tuning failed")
    best["candidate_count"] = len(candidates)
    best["candidate_count_total"] = len(candidates)
    best["candidate_count_raw_grid"] = len(raw_candidates)
    best["search_grid"] = {
        "tau_mults": tau_mults,
        "mu_damps": mu_damps,
        "delta_rels": delta_rels,
        "prox_scale": [1.0],
    }
    evaluated = {
        "tau_mult": sorted({float(c[0]) for c in candidates}),
        "mu_damp": sorted({float(c[1]) for c in candidates}),
        "delta_rel": sorted({float(c[2]) for c in candidates}),
    }
    best["evaluated_grid"] = evaluated
    best["boundary_report"] = _boundary_report(best, {
        **evaluated,
    })
    best["damping_audit"] = {
        "damping_symbol": "nu", "legacy_code_key": "mu_damp",
        "declared_grid": list(mu_damps), "evaluated_values": evaluated["mu_damp"],
        "selected_nu": float(best["mu_damp"]),
        "mu_F_cert": float(problem.metadata["mu_F_cert"]),
        "mu_F_source": problem.metadata["mu_F_source"],
        "regime": best["theory_regime"],
        "certified_positive_candidates": [
            float(v) for v in evaluated["mu_damp"] if 0.0 < v <= problem.metadata["mu_F_cert"]],
        "curvature_parameter_compatible_with_strong_convexity_theorem": bool(
            0.0 < best["mu_damp"] <= problem.metadata["mu_F_cert"]),
        "other_step_and_local_stability_hypotheses_still_required": True,
    }
    return best


def tune_fista_family(problem: LassoProblem, scan_iters: int, fista_budget: int = 0) -> Dict[str, Dict[str, Any]]:
    """Reference-paper algorithm-specific grids under one common criterion."""
    solver = Solvers(problem)
    L = problem.L
    tuned: Dict[str, Dict[str, Any]] = {}

    # FISTA-adaBT: tune only its initial Lipschitz estimate; keep published
    # backtracking constants fixed.
    L0_over = FISTA_L0_OVER_L_GRID
    rho_bt, delta_bt = 0.8, 0.95
    bt_candidates = _deterministic_budget_select(
        [(lo, rho_bt, delta_bt) for lo in L0_over], fista_budget)
    best = None
    for lo, rho, delta in bt_candidates:
        rec = solver.fista_bt(scan_iters, L0=lo * L, rho_bt=rho, delta=delta)
        score = record_score(problem, rec, horizon=scan_iters)
        payload = _candidate_payload(problem, rec, score)
        if _is_better_tuning_candidate(score, payload["speed_tie_score"], best):
            best = {"L0": float(lo * L), "L0_over_L": float(lo),
                    "rho_bt": float(rho), "delta": float(delta), **payload}
    if best is None:
        raise RuntimeError("FISTA-BT tuning failed")
    best["candidate_count"] = len(bt_candidates)
    best["candidate_count_raw_grid"] = len(L0_over)
    best["search_grid"] = {"L0_over_L": L0_over, "rho_bt": [rho_bt], "delta": [delta_bt]}
    best["tune_method"] = "predeclared paper grid; unified fixed-horizon log-relative-true-gap AUC"
    best["score_note"] = "fixed-horizon log-relative-gap AUC"
    best["boundary_report"] = _boundary_report(best, {"L0_over_L": L0_over,
                                                       "rho_bt": [rho_bt],
                                                       "delta": [delta_bt]})
    tuned["FISTA-BT"] = best

    # ADLR: tune the initial growth-ratio estimate; keep paper constants fixed.
    ratio_grid = ADLR_RATIO_GRID
    C_adlr, alpha_adlr = 6.38, 3.0
    ar_candidates = _deterministic_budget_select(
        [(er, C_adlr) for er in ratio_grid], fista_budget)
    best = None
    for er, C in ar_candidates:
        rec = solver.adaptive_restart_fista(
            scan_iters, step=1.0 / L, estimated_ratio=er,
            C=C, alpha=alpha_adlr)
        score = record_score(problem, rec, horizon=scan_iters)
        payload = _candidate_payload(problem, rec, score)
        if _is_better_tuning_candidate(score, payload["speed_tie_score"], best):
            best = {"step": float(1.0 / L),
                    "estimated_ratio": float(er), "C": float(C),
                    "alpha": float(alpha_adlr), **payload}
    if best is None:
        raise RuntimeError("ADLR-FISTA tuning failed")
    best["candidate_count"] = len(ar_candidates)
    best["candidate_count_raw_grid"] = len(ratio_grid)
    best["search_grid"] = {"estimated_ratio": ratio_grid, "C": [C_adlr], "alpha": [alpha_adlr]}
    best["tune_method"] = "predeclared paper grid; unified fixed-horizon log-relative-true-gap AUC"
    best["algorithm"] = "ADLR automatic restart with online growth-parameter estimation"
    best["score_note"] = "fixed-horizon log-relative-gap AUC"
    best["boundary_report"] = _boundary_report(best, {"estimated_ratio": ratio_grid})
    tuned["ADLR-FISTA"] = best

    # Free-FISTA: expanded paper-compatible grid.  Its initial growth ratio is
    # fixed to one because the implementation estimates it online thereafter.
    free_L0 = FISTA_L0_OVER_L_GRID
    free_rhos = FREE_RHO_GRID
    free_deltas = FREE_DELTA_GRID
    free_candidates = [(lo, rho, delta)
                       for lo in free_L0 for rho in free_rhos for delta in free_deltas]
    free_candidates = _deterministic_budget_select(free_candidates, fista_budget)
    best = None
    for lo, rho, delta in free_candidates:
        rec = solver.free_fista(scan_iters, L0=lo * L, rho_bt=rho,
                                delta=delta, Lmin=1e-12 * L)
        score = record_score(problem, rec, horizon=scan_iters)
        if np.isfinite(score) and (best is None or score < best["score"]):
            best = {"L0": float(lo * L), "L0_over_L": float(lo),
                    "rho": float(rho), "delta": float(delta),
                    "C": float(6.38 / math.sqrt(rho)),
                    "Lmin": float(1e-12 * L), "score": float(score)}
    if best is None:
        raise RuntimeError("Free-FISTA tuning failed")
    best["candidate_count"] = len(free_candidates)
    best["candidate_count_raw_grid"] = len(free_L0) * len(free_rhos) * len(free_deltas)
    best["search_grid"] = {"L0_over_L": free_L0, "rho": free_rhos,
                           "delta": free_deltas}
    best["tune_method"] = "expanded predeclared paper grid; unified fixed-horizon log-relative-true-gap AUC"
    best["algorithm"] = "Aujol et al. (2024), Algorithm 3; extra FB-BT and Lmin included"
    best["boundary_report"] = _boundary_report(best, {"L0_over_L": free_L0,
                                                       "rho": free_rhos,
                                                       "delta": free_deltas})
    tuned["Free-FISTA"] = best
    return tuned


def tune_admm(problem: LassoProblem, scan_iters: int, admm_budget: int = 0) -> Dict[str, Any]:
    """Expanded dimensionless penalty grid for exact ADMM."""
    solver = Solvers(problem)
    L = problem.L
    rho_over = EXACT_ADMM_RHO_OVER_L_GRID
    candidates = _deterministic_budget_select([(ro,) for ro in rho_over], admm_budget)
    best = None
    for (ro,) in candidates:
        rho = float(ro * L)
        rec = solver.admm(scan_iters, rho=rho)
        score = record_score(problem, rec, horizon=scan_iters)
        payload = _candidate_payload(problem, rec, score)
        if _is_better_tuning_candidate(score, payload["speed_tie_score"], best):
            best = {"rho": rho, "rho_over_L": float(ro), **payload}
    if best is None:
        raise RuntimeError("ADMM tuning failed")
    best["candidate_count"] = len(candidates)
    best["candidate_count_raw_grid"] = len(rho_over)
    best["rho_over_L_grid"] = rho_over
    best["search_grid"] = {"rho_over_L": rho_over}
    best["boundary_report"] = _boundary_report(best, {"rho_over_L": rho_over})
    best["tune_method"] = "expanded predeclared rho/L grid; unified fixed-horizon log-relative-gap AUC"
    best["admm_variant"] = "Exact-ADMM (Woodbury linear solve)"
    best["stopping_rule"] = {
        "criterion": "fixed iteration budget",
        "early_stopping": False,
    }
    return best


def run_with_median_timing(runner, repeats: int) -> RunRecord:
    """Rerun a locked deterministic method and retain median and IQR timing."""
    reps = [runner() for _ in range(max(1, int(repeats)))]
    n = min(len(r.time_hist) for r in reps)
    base = reps[0]
    for attr in ("obj_hist", "gap_hist", "best_hist", "err_hist", "support_f1_hist"):
        setattr(base, attr, getattr(base, attr)[:n])
    stacked = np.vstack([np.asarray(r.time_hist[:n], dtype=float) for r in reps])
    base.time_hist = np.median(stacked, axis=0).tolist()
    base.time_q1_hist = np.quantile(stacked, 0.25, axis=0).tolist()
    base.time_q3_hist = np.quantile(stacked, 0.75, axis=0).tolist()
    base.timing_total_samples = [float(r.time_hist[n - 1]) for r in reps]
    return base


def save_raw_trajectories(records: Dict[str, RunRecord], out_dir: str) -> None:
    arrays: Dict[str, Array] = {}
    for method, rec in records.items():
        key = method.lower().replace("-", "_").replace(" ", "_")
        arrays[f"{key}__objective"] = np.asarray(rec.obj_hist, dtype=float)
        arrays[f"{key}__true_gap"] = np.asarray(rec.gap_hist, dtype=float)
        arrays[f"{key}__best_true_gap"] = np.asarray(rec.best_hist, dtype=float)
        arrays[f"{key}__time_median_sec"] = np.asarray(rec.time_hist, dtype=float)
        arrays[f"{key}__time_q1_sec"] = np.asarray(rec.time_q1_hist, dtype=float)
        arrays[f"{key}__time_q3_sec"] = np.asarray(rec.time_q3_hist, dtype=float)
        arrays[f"{key}__solution_rel_error"] = np.asarray(rec.err_hist, dtype=float)
        arrays[f"{key}__support_f1"] = np.asarray(rec.support_f1_hist, dtype=float)
        arrays[f"{key}__timing_total_samples_sec"] = np.asarray(
            rec.timing_total_samples, dtype=float
        )
    np.savez_compressed(os.path.join(out_dir, "raw_trajectories.npz"), **arrays)


def summarize(problem: LassoProblem, records: Dict[str, RunRecord], tuned: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "problem": json_safe(problem.metadata),
        "tuned": json_safe(tuned),
        "tuning_protocol": {
            "instance_wise": True,
            "common_scan_iters": True,
            "common_primary_score": "fixed-horizon mean log10 normalized true-gap AUC",
            "tie_break": "same as group-sparse protocol: threshold speed for near-ties where used; Free-FISTA selects the minimum AUC directly",
            "parameters_locked_before_final_timed_runs": True,
            "fixed_baselines": "FISTA uses canonical step 1/L",
            "admm_variant": "exact scaled ADMM with Woodbury quadratic solve",
            "baseline_set": PLOT_ORDER,
            "protocol_version": PROTOCOL_VERSION,
            "boundary_audit": json_safe(tuned.get("boundary_audit", {})),
        },
        "algorithm_references": ALGORITHM_REFERENCES,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "methods": {},
    }
    f_ref = min(float(np.min(r.obj_hist)) for r in records.values())
    out["f_ref_best_known"] = float(f_ref)
    out["f_star_true"] = float(problem.f_star)
    for name, rec in records.items():
        vals = np.asarray(rec.obj_hist, dtype=float)
        gaps = np.asarray(rec.gap_hist, dtype=float)
        out["methods"][name] = {
            "final_obj": float(vals[-1]),
            "final_true_gap": float(gaps[-1]),
            "best_true_gap": float(np.min(gaps)),
            "final_gap_to_best_known": float(max(vals[-1] - f_ref, 0.0)),
            "runtime_sec": float(rec.time_hist[-1]),
            "runtime_q1_sec": float(rec.time_q1_hist[-1]) if rec.time_q1_hist else float(rec.time_hist[-1]),
            "runtime_q3_sec": float(rec.time_q3_hist[-1]) if rec.time_q3_hist else float(rec.time_hist[-1]),
            "runtime_samples_sec": [float(v) for v in rec.timing_total_samples],
            "final_rel_error": float(rec.err_hist[-1]),
            "final_support_f1": float(rec.support_f1_hist[-1]),
            "iterations": int(len(vals)),
        }
    return out






def save_moderate_ill_iteration_time_panel(problem, records, out_root):
    """Figure 1: the single LASSO instance retained in Section 6.1."""
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.15))
    for panel, (ax, use_time) in enumerate(zip(axes, (False, True))):
        for name in PLOT_ORDER:
            if name not in records:
                continue
            rec = records[name]
            values = np.maximum(np.asarray(rec.gap_hist, dtype=float), GAP_FLOOR)
            x = np.asarray(rec.time_hist) if use_time else np.arange(1, len(values) + 1)
            ax.semilogy(x, values, label=_legend_label(name), **_paper_style(name, len(values)))
        ax.set_xlabel("Time (s)" if use_time else "Iteration")
        ax.set_ylabel(r"$F(q_k)-F^\ast$")
        ax.set_title(f"({chr(97 + panel)})")
        _paper_axis(ax, gap=True)
    _paper_legend(fig, axes, ncol=3, top=0.82)
    return _save_paper_figure(fig, os.path.join(out_root, "assets", "figure-01.pdf"))


def replot_saved_results(source, out_root):
    """Read the original saved arrays; do not rerun tuning or solvers."""
    from pathlib import Path
    from types import SimpleNamespace
    source = Path(source)
    if not (source / "raw_trajectories.npz").is_file():
        source = source / "moderate_ill_lasso_kappa_1e4_midcurv"
    path = source / "raw_trajectories.npz"
    records = {}
    with np.load(path, allow_pickle=False) as data:
        for name in PLOT_ORDER:
            key = name.lower().replace("-", "_").replace(" ", "_")
            if f"{key}__true_gap" not in data:
                raise ValueError(f"Missing raw true-gap array for {name}: {path}")
            records[name] = SimpleNamespace(
                gap_hist=data[f"{key}__true_gap"],
                time_hist=data[f"{key}__time_median_sec"],
            )
    result = save_moderate_ill_iteration_time_panel(None, records, out_root)
    print(f"[replot] {result}")



def save_best_params(out_dir: str, problem: LassoProblem, tuned: Dict[str, Any]) -> Dict[str, Any]:
    """Write compact best-parameter files for this problem."""
    compact = {
        "problem": json_safe(problem.metadata),
        "Relativistic-CSPS": json_safe(tuned.get("Relativistic-CSPS", {})),
        "FISTA-BT": json_safe(tuned.get("FISTA-BT", {})),
        "ADLR-FISTA": json_safe(tuned.get("ADLR-FISTA", {})),
        "Free-FISTA": json_safe(tuned.get("Free-FISTA", {})),
        "ADMM": json_safe(tuned.get("ADMM", {})),
        "fixed_baselines": json_safe(tuned.get("fixed_baselines", {})),
        "boundary_audit": json_safe(tuned.get("boundary_audit", {})),
        "algorithm_references": ALGORITHM_REFERENCES,
        "score_rule": "fixed-horizon mean log10 normalized true-gap AUC; same method-specific tie handling as the group-sparse experiment",
        "tuning_protocol": {
            "instance_wise": True,
            "same_scan_iters_for_all_candidates": True,
            "parameters_locked_before_final_timed_runs": True,
            "dimensionless_parameters_used_where_applicable": True,
        },
    }
    for fname in ["best_params.json", "tuning_settings.json"]:
        with open(os.path.join(out_dir, fname), "w", encoding="utf-8") as f:
            json.dump(json_safe(compact), f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "best_params.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(json_safe(compact), ensure_ascii=False, indent=2))
    return compact


def run_problem(problem: LassoProblem, out_root: str, max_iter: int, scan_iters: int,
                csps_budget: int, fista_budget: int, admm_budget: int,
                timing_repeats: int = 5,
                strict_boundary_audit: bool = True) -> Tuple[Dict[str, Any], Dict[str, RunRecord]]:
    out_dir = ensure_dir(os.path.join(out_root, problem.name))
    print(f"\n=== Running {problem.name} ===")
    print(f"n={problem.H.n}, L={problem.L:.3e}, lambda={problem.lam:.3e}, f_star={problem.f_star:.6e}")
    solver = Solvers(problem)
    tuned: Dict[str, Any] = {}
    tuned["Relativistic-CSPS"] = tune_csps(problem, scan_iters=scan_iters, budget=csps_budget)
    print("[tuned] Relativistic-CSPS:", tuned["Relativistic-CSPS"])
    tuned.update(tune_fista_family(
        problem, scan_iters=scan_iters, fista_budget=fista_budget))
    print("[tuned] FISTA-family:", {
        name: tuned[name] for name in ("FISTA-BT", "ADLR-FISTA", "Free-FISTA")
    })
    tuned["ADMM"] = tune_admm(problem, scan_iters=scan_iters, admm_budget=admm_budget)
    print("[tuned] ADMM:", tuned["ADMM"])
    tuned["fixed_baselines"] = {
        "FISTA": {"step": float(1.0 / problem.L), "tuned": False},
    }
    tuned["tuning_protocol"] = {
        "instance_wise": True,
        "scan_iters": int(scan_iters),
        "score": "fixed-horizon log10 normalized true-gap AUC",
        "parameters_locked_before_final_runs": True,
    }
    _finalize_boundary_audit(tuned, strict=False)
    best_param_record = save_best_params(out_dir, problem, tuned)
    if strict_boundary_audit and not tuned["boundary_audit"]["passed"]:
        raise RuntimeError("Tuning boundary audit failed; selected parameters and audit were saved in "
                           + out_dir)

    tb = tuned["FISTA-BT"]
    ta = tuned["ADLR-FISTA"]
    tf = tuned["Free-FISTA"]
    td = tuned["ADMM"]
    tc = tuned["Relativistic-CSPS"]
    runners = {
        "FISTA": lambda: solver.fista(
            max_iter=max_iter, step=tuned["fixed_baselines"]["FISTA"]["step"]),
        "FISTA-BT": lambda: solver.fista_bt(
            max_iter=max_iter, L0=tb["L0"], rho_bt=tb["rho_bt"], delta=tb["delta"]),
        "ADLR-FISTA": lambda: solver.adaptive_restart_fista(
            max_iter=max_iter, step=ta["step"], estimated_ratio=ta["estimated_ratio"],
            C=ta["C"], alpha=ta["alpha"]),
        "Free-FISTA": lambda: solver.free_fista(
            max_iter=max_iter, L0=tf["L0"], rho_bt=tf["rho"], delta=tf["delta"],
            C=tf["C"], Lmin=tf["Lmin"]),
        "ADMM": lambda: solver.admm(max_iter=max_iter, rho=td["rho"]),
        "Relativistic-CSPS": lambda: solver.relativistic_csps(
            max_iter=max_iter, tau=tc["tau"], mu_damp=tc["mu_damp"],
            delta_rel=tc["delta_rel"], prox_scale=tc["prox_scale"]),
    }
    records = {
        name: run_with_median_timing(runner, timing_repeats)
        for name, runner in runners.items()
    }

    summ = summarize(problem, records, tuned)
    summ["timing_repeats"] = int(timing_repeats)
    summ["best_params_file"] = os.path.join(out_dir, "best_params.json")
    save_raw_trajectories(records, out_dir)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(summ), f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(json.dumps(json_safe(summ), ensure_ascii=False, indent=2))
    print(f"[done] {problem.name} -> {out_dir}")
    for name in PLOT_ORDER:
        m = summ["methods"][name]
        print(f"  {name:14s} best_gap={m['best_true_gap']:.3e} final_gap={m['final_true_gap']:.3e} time={m['runtime_sec']:.2f}s suppF1={m['final_support_f1']:.3f}")
    return summ, records



def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Section 6.1: the paper's kappa=1e4 LASSO instance.")
    ap.add_argument("--out-dir", default="results_lasso_paper")
    ap.add_argument("--replot-from", metavar="RESULT_DIR", help="redraw from an existing result directory without rerunning experiments")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--sparsity", type=int, default=50)
    ap.add_argument("--lambda", dest="lam", type=float, default=1e-3)
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--beta", type=float, default=1e-4)
    ap.add_argument("--target-initial-gap", type=float, default=1.0)
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--scan-iters", type=int, default=180)
    ap.add_argument("--csps-budget", type=int, default=0)
    ap.add_argument("--fista-budget", type=int, default=0)
    ap.add_argument("--admm-budget", type=int, default=0)
    ap.add_argument("--timing-repeats", type=int, default=5)
    ap.add_argument("--allow-boundary-winners", action="store_true", help="diagnostic only")
    ap.add_argument("--quick", action="store_true", help="reduced installation check; not a paper result")
    return ap.parse_args()




def main() -> None:
    args = parse_args()
    if args.replot_from:
        replot_saved_results(args.replot_from, args.out_dir)
        return
    if args.quick:
        args.n = min(args.n, 600)
        args.sparsity = min(args.sparsity, 30)
        args.max_iter = min(args.max_iter, 100)
        args.scan_iters = min(args.scan_iters, 30)
        args.csps_budget = min(args.csps_budget, 12) if args.csps_budget else 12
        args.fista_budget = min(args.fista_budget, 10) if args.fista_budget else 10
        args.admm_budget = min(args.admm_budget, 10) if args.admm_budget else 10
        args.timing_repeats = 1
        args.allow_boundary_winners = True
    ensure_dir(args.out_dir)
    problem = make_stiff_exact_lasso(
        scenario_name="moderate_ill_lasso_kappa_1e4_midcurv",
        seed=args.seed, n=args.n, sparsity=args.sparsity,
        kappa=1e4, lam=args.lam, rank=max(args.rank, 4), beta=args.beta,
        active_curv_min=1e-2, active_curv_max=1e-1,
        target_initial_gap=args.target_initial_gap,
    )
    summary, records = run_problem(
        problem, args.out_dir, max_iter=args.max_iter, scan_iters=args.scan_iters,
        csps_budget=args.csps_budget, fista_budget=args.fista_budget,
        admm_budget=args.admm_budget, timing_repeats=args.timing_repeats,
        strict_boundary_audit=not args.allow_boundary_winners,
    )
    save_moderate_ill_iteration_time_panel(problem, records, args.out_dir)
    with open(os.path.join(args.out_dir, "all_summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe({problem.name: summary}), f, ensure_ascii=False, indent=2)
    print("[done]", os.path.abspath(args.out_dir))


if __name__ == "__main__":
    main()
