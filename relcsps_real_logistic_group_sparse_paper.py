# -*- coding: utf-8 -*-
"""Section 6.3: local news20.binary row-group sparse logistic learning.
Only the paper's news20.binary data path is retained. No downloads are performed.
The uploaded baseline is 12-inner-step Inexact-ADMM, relaxation=1.3; it is NOT
the one-gradient-step LADMM described in the current manuscript. Its numerical
implementation is retained and the artwork explicitly says Inexact-ADMM.
Output: assets/figure-04.pdf (gap versus iteration and elapsed time),
a matching PNG preview, and original raw data/audits.
Usage: python relcsps_real_logistic_group_sparse_paper.py --experiments news20bin
Replot: python relcsps_real_logistic_group_sparse_paper.py --replot-from OLD_RESULT_DIR
Legacy damping is retained: mu_article=sqrt(mu_damp).
"""

from __future__ import annotations

import os
import sys
import time
import json
import csv
import math
import itertools
import tempfile
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple, Any

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "relcsps_matplotlib"))


# =============================================================================
# Environment bootstrap: fix common NumPy 2.x / compiled extension ABI issues
# =============================================================================

def _major_version(v: str) -> int:
    try:
        return int(str(v).split(".")[0])
    except Exception:
        return 0


def _check_numpy_stack() -> Tuple[bool, str]:
    try:
        import numpy as _np
    except Exception as e:
        return False, f"NumPy import failed: {e}"

    try:
        import matplotlib as _mpl
        _mpl.use("Agg")
        import matplotlib.pyplot as _plt  # noqa
    except Exception as e:
        return False, f"matplotlib import failed: {e}"

    try:
        import scipy  # noqa
        import sklearn  # noqa
    except Exception as e:
        return False, f"scipy/sklearn import failed: {e}"

    return True, "ok"


def _bootstrap_environment() -> None:
    if os.environ.get("RELCSPS_NO_AUTO_FIX_ENV", "").strip() == "1":
        return
    ok, reason = _check_numpy_stack()
    if ok:
        return
    raise RuntimeError(
        "Incompatible numerical Python environment: " + reason +
        " Install the pinned dependencies in a separate virtual environment; "
        "the benchmark intentionally never mutates its runtime environment."
    )


_bootstrap_environment()


# =============================================================================
# Imports after environment bootstrap
# =============================================================================

import numpy as np
import numpy.linalg as npl
import scipy
import scipy.sparse as sp
from scipy.special import logsumexp, expit
from scipy.sparse.linalg import LinearOperator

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
    "RCSPS": {"linestyle": "-", "marker": "^", "linewidth": 2.6},
    "FISTA": {"linestyle": "-", "marker": None, "linewidth": 1.7},
    "FISTA-BT": {"linestyle": "--", "marker": None, "linewidth": 1.7},
    "ADLR-FISTA": {"linestyle": "-.", "marker": None, "linewidth": 1.7},
    "Free-FISTA": {"linestyle": ":", "marker": None, "linewidth": 1.9},
    "ADMM": {"linestyle": "--", "marker": None, "linewidth": 1.7},
}


def _kwargs(name, n):
    st = PLOT_STYLE.get(name, {})
    return {
        "linestyle": st.get("linestyle", "-"),
        "marker": st.get("marker", None),
        "markevery": max(1, n//12) if st.get("marker", None) else None,
        "markersize": 4.5 if st.get("marker", None) else None,
        "linewidth": st.get("linewidth", 1.7),
    }


def _paper_style(name, n=0):
    """Preserve the uploaded script's original colors, lines and markers."""
    return _kwargs(name, n)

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


from sklearn.datasets import load_svmlight_file
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import normalize
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
import sklearn


Array = np.ndarray


# =============================================================================
# Paper-original Free-FISTA algorithms, copied from free_fista_original_algorithms_clean.py
# =============================================================================
# These global functions are intentionally used by the solver wrappers below.
# They are not re-engineered into OC restart / SGB full-BT / practical Free-FISTA.

ScalarProduct = Callable[[Array, Array], float]
Function = Callable[[Array], float]
Gradient = Callable[[Array], Array]
Prox = Callable[[Array, float], Array]
ExitCrit = Callable[[Array, Array], float]


def _dot_default(x: Array, y: Array) -> float:
    return float(np.dot(np.ravel(x), np.ravel(y)))


def _norm_default(x: Array, y: Array) -> float:
    return float(npl.norm(np.ravel(x - y), 2))


def forward_backward_step(x: Array, step: float, prox_h: Prox, grad_f: Gradient) -> Array:
    """One proximal-gradient / forward-backward step."""
    return prox_h(x - step * grad_f(x), step)


def bregman(x: Array, y: Array, f: Function, grad_f: Gradient,
            sp: Optional[ScalarProduct] = None) -> float:
    """Bregman divergence D_f(x,y)=f(x)-f(y)-<grad f(y),x-y>."""
    sp = _dot_default if sp is None else sp
    return float(f(x) - f(y) - sp(grad_f(y), x - y))


def FISTA(
    x0: Array,
    step: float,
    max_iter: int,
    epsilon: float,
    grad_f: Gradient,
    prox_h: Prox,
    alpha: float = 3.0,
    F: Optional[Function] = None,
    exit_crit: Optional[ExitCrit] = None,
    restarted: bool = False,
    extra_function: Optional[Function] = None,
    track_ctime: bool = False,
):
    """Vanilla FISTA baseline used in the paper notebooks.

    Inertia follows the ADLR/Composite_optimization convention

        y_k = x_k + k/(k+alpha) * (x_k - x_{k-1}),

    implemented in the official code as (i-1)/(i+alpha-1) after the i-th step.
    With alpha=3 this is the standard FISTA-like inertial schedule used in the
    authors' reproduction scripts.
    """
    x = np.array(x0, copy=True)
    y = np.array(x0, copy=True)
    exit_crit = _norm_default if exit_crit is None else exit_crit

    cost: List[float] = [] if (F is not None and restarted) else ([float(F(x))] if F is not None else [])
    extra_cost: List[float] = [float(extra_function(x))] if extra_function is not None else []
    ctime: List[float] = [0.0] if track_ctime else []
    t0 = time.perf_counter()
    extra_time = 0.0

    out = False
    i = 0
    while i < max_iter and not out:
        i += 1
        x_old = np.array(x, copy=True)
        x = forward_backward_step(y, step, prox_h, grad_f)
        out = bool(exit_crit(x, y) < epsilon)
        y = x + (i - 1.0) / (i + alpha - 1.0) * (x - x_old)

        if track_ctime:
            now = time.perf_counter()
            ctime.append(now - extra_time - t0)
        if F is not None:
            cost.append(float(F(x)))
        if extra_function is not None:
            extra_cost.append(float(extra_function(x)))
        if track_ctime:
            extra_time += time.perf_counter() - now

    output = [x]
    if F is not None:
        output.append(np.asarray(cost))
    if track_ctime:
        output.append(np.asarray(ctime))
    if extra_function is not None:
        output.append(np.asarray(extra_cost))
    if restarted:
        output.append(out)
    return output[0] if len(output) == 1 else tuple(output)


def FISTA_automatic_restart(
    x0: Array,
    step: float,
    max_iter: int,
    epsilon: float,
    grad_f: Gradient,
    prox_h: Prox,
    F: Function,
    alpha: float = 3.0,
    C: float = 6.38,
    exit_crit: Optional[ExitCrit] = None,
    out_cost: bool = True,
    estimated_ratio: float = 1.0,
    out_mu: bool = False,
    extra_function: Optional[Function] = None,
    track_ctime: bool = False,
    track_restart: bool = False,
):
    """ADLR FISTA restart baseline.

    This is the FISTA restart method used as "FISTA with restart [8]" in the
    Free-FISTA paper notebooks. It automatically estimates the growth parameter
    from restart values and doubles the restart period when the current period
    appears too short.
    """
    x = np.array(x0, copy=True)
    exit_crit = _norm_default if exit_crit is None else exit_crit
    objective = F if out_cost else None

    n = max(1, int(2.0 * C * np.sqrt(estimated_ratio)))
    i_total = 0
    out = False

    obj_estimate: List[float] = [float(F(x))]
    n_tab: List[int] = [n]
    cost: List[float] = [obj_estimate[0]] if out_cost else []
    growth_estimates: List[float] = []
    extra_cost: List[float] = [float(extra_function(x))] if extra_function is not None else []
    restart_index: List[int] = [0] if track_restart else []
    ctime: List[float] = []

    if track_ctime:
        t0 = time.perf_counter()
        ctime = [time.perf_counter() - t0]

    # First restart block.
    outputs = FISTA(
        x, step, min(n, max_iter), epsilon, grad_f, prox_h, alpha,
        F=objective, exit_crit=exit_crit, restarted=True,
        extra_function=extra_function, track_ctime=track_ctime,
    )
    x = outputs[0]
    pos = 1
    if out_cost:
        cost = list(np.concatenate((np.asarray(cost), outputs[pos])))
        pos += 1
    if track_ctime:
        block_time = outputs[pos]
        ctime = list(np.concatenate((np.asarray(ctime), block_time[1:] + ctime[-1])))
        pos += 1
    if extra_function is not None:
        extra_cost = list(np.concatenate((np.asarray(extra_cost), outputs[pos][1:])))
        pos += 1
    out = bool(outputs[pos])
    i_total += min(n, max_iter)
    obj_estimate.append(float(F(x)))
    n_tab.append(n)

    t_temp = time.perf_counter() if track_ctime else None

    while i_total < max_iter and not out:
        if track_restart:
            restart_index.append(i_total)
        block_len = min(n, max_iter - i_total)
        if track_ctime and t_temp is not None:
            ctime[-1] += time.perf_counter() - t_temp

        outputs = FISTA(
            x, step, block_len, epsilon, grad_f, prox_h, alpha,
            F=objective, exit_crit=exit_crit, restarted=True,
            extra_function=extra_function, track_ctime=track_ctime,
        )
        x = outputs[0]
        pos = 1
        if out_cost:
            cost = list(np.concatenate((np.asarray(cost), outputs[pos])))
            pos += 1
        if track_ctime:
            block_time = outputs[pos]
            ctime = list(np.concatenate((np.asarray(ctime), block_time[1:] + ctime[-1])))
            pos += 1
        if extra_function is not None:
            extra_cost = list(np.concatenate((np.asarray(extra_cost), outputs[pos][1:])))
            pos += 1
        out = bool(outputs[pos])
        t_temp = time.perf_counter() if track_ctime else None

        i_total += block_len
        obj_estimate.append(float(F(x)))

        if len(obj_estimate) >= 3:
            obj_arr = np.asarray(obj_estimate, dtype=float)
            n_arr = np.asarray(n_tab, dtype=float)
            denom = obj_arr[1:-1] - obj_arr[-1]
            numer = obj_arr[:-2] - obj_arr[-1]
            valid = (denom > 1e-300) & (numer > 0)
            if np.any(valid):
                tab_mu = (4.0 / (step * (n_arr[:-1][valid] + 1.0) ** 2)) * (numer[valid] / denom[valid])
                mu_est = float(np.min(tab_mu))
                if out_mu:
                    growth_estimates.append(mu_est)
                if mu_est > 0 and n <= C / np.sqrt(step * mu_est):
                    n = 2 * n
        n_tab.append(n)

    output = [x]
    if out_cost:
        output.append(np.asarray(cost))
    if track_ctime:
        output.append(np.asarray(ctime))
    if extra_function is not None:
        output.append(np.asarray(extra_cost))
    if out_mu:
        output.append(np.asarray(growth_estimates))
    if track_restart:
        output.append(np.asarray(restart_index))
    return output[0] if len(output) == 1 else tuple(output)


def FISTA_BT(
    x0: Array,
    L0: float,
    rho: float,
    delta: float,
    max_iter: int,
    epsilon: float,
    f: Function,
    grad_f: Gradient,
    prox_h: Prox,
    h: Optional[Function] = None,
    exit_crit: Optional[ExitCrit] = None,
    sp: Optional[ScalarProduct] = None,
    out_L: bool = False,
    out_ite: bool = False,
    restarted: bool = False,
    exit_norm: bool = False,
    extra_function: Optional[Function] = None,
    track_ctime: bool = False,
):
    """FISTA with adaptive backtracking, i.e. FISTA adaBT.

    This is the paper's Algorithm 1 style baseline. It first tries to increase
    the step size by dividing by delta, then shrinks by rho^j until the Bregman
    descent test is satisfied:

        D_f(x_{k+1}, y_{k+1}) <= ||x_{k+1}-y_{k+1}||^2/(2 tau_{k+1}).

    The FISTA t-update uses tau_k/tau_{k+1}, as in the paper.
    """
    x = np.array(x0, copy=True)
    x_prev = np.array(x0, copy=True)
    sp = _dot_default if sp is None else sp
    if exit_crit is None:
        exit_crit = lambda x, y: np.sqrt(sp(x - y, x - y))
        exit_norm = True

    cost: List[float] = []
    if h is not None and not restarted:
        cost = [float(f(x) + h(x))]
    elif h is not None and restarted:
        cost = []

    tab_L: List[float] = [float(L0)] if out_L else []
    if restarted:
        tab_L = []
    tab_j: List[int] = [0] if (out_ite and not restarted) else ([] if out_ite else [])
    extra_cost: List[float] = [float(extra_function(x))] if extra_function is not None else []
    ctime: List[float] = [0.0] if track_ctime else []

    t0 = time.perf_counter()
    extra_time = 0.0

    tau = 1.0 / float(L0)
    t = 1.0
    out = False
    i = 0
    forward = True
    fx_last = float(f(x))

    while i < max_iter and not out:
        if forward:
            tau = tau / delta

        cond = False
        j = 0
        # Official code uses an unbounded while; here this remains mathematically
        # equivalent for normal use, with no artificial max-backtracking cap.
        while not cond:
            tau_trial = (rho ** j) * tau
            t_trial = (1.0 + np.sqrt(1.0 + 4.0 * t * t * tau / tau_trial)) / 2.0
            beta_trial = (t - 1.0) / t_trial
            y_trial = x + beta_trial * (x - x_prev)
            x_trial = forward_backward_step(y_trial, tau_trial, prox_h, grad_f)
            diff = x_trial - y_trial
            diff_norm_sq = sp(diff, diff)
            breg = float(f(x_trial) - f(y_trial) - sp(grad_f(y_trial), diff))
            fx_last = float(f(x_trial))
            cond = breg <= diff_norm_sq / (2.0 * tau_trial)
            j += 1

        if out_ite:
            tab_j.append(j)
        # This line matches the official implementation's logic for deciding
        # whether to try increasing the step at the next iteration.
        forward = breg <= rho * diff_norm_sq / (2.0 * tau_trial)

        tau = tau_trial
        t = t_trial
        x_prev = np.array(x, copy=True)
        x = np.array(x_trial, copy=True)

        if exit_norm:
            out = bool(np.sqrt(diff_norm_sq) < epsilon)
        else:
            out = bool(exit_crit(x, y_trial) < epsilon)

        if track_ctime:
            now = time.perf_counter()
            ctime.append(now - extra_time - t0)
        if h is not None:
            cost.append(float(fx_last + h(x)))
        if extra_function is not None:
            extra_cost.append(float(extra_function(x)))
        if out_L or restarted:
            tab_L.append(float(1.0 / tau))
        if track_ctime:
            extra_time += time.perf_counter() - now
        i += 1

    output = [x]
    if h is not None:
        output.append(np.asarray(cost))
    if track_ctime:
        output.append(np.asarray(ctime))
    if extra_function is not None:
        output.append(np.asarray(extra_cost))
    if out_L or restarted:
        output.append(np.asarray(tab_L))
    if out_ite:
        output.append(np.asarray(tab_j))
    if restarted:
        output.extend([fx_last, out])
    return output[0] if len(output) == 1 else tuple(output)


def Free_FISTA(
    x0: Array,
    L0: float,
    rho: float,
    delta: float,
    max_iter: int,
    epsilon: float,
    f: Function,
    h: Function,
    grad_f: Gradient,
    prox_h: Prox,
    C: Optional[float] = None,
    exit_crit: Optional[ExitCrit] = None,
    sp: Optional[ScalarProduct] = None,
    out_cost: bool = True,
    out_L: bool = False,
    out_condition: bool = False,
    out_ite: bool = False,
    estimated_ratio: float = 1.0,
    exit_norm: bool = False,
    extra_function: Optional[Function] = None,
    track_ctime: bool = False,
    track_restart: bool = False,
):
    """Free-FISTA reproduction algorithm.

    This matches the official reproduction implementation: each restart block
    calls FISTA_BT, stores the last Lipschitz estimate, estimates the inverse
    condition parameter q=mu/L from restart objective values, and doubles the
    restart length when n <= C/sqrt(q). The default C is 6.38/sqrt(rho).
    """
    x = np.array(x0, copy=True)
    sp = _dot_default if sp is None else sp
    if exit_crit is None:
        exit_crit = lambda x, y: np.sqrt(sp(x - y, x - y))
        exit_norm = True
    if C is None:
        C = 6.38 / np.sqrt(rho)

    objective_h = h if out_cost else None
    tab_L: List[float] = [float(L0)] if out_L else []
    tab_ite: List[int] = [0] if out_ite else []
    condition_estimates: List[float] = []
    extra_cost: List[float] = [float(extra_function(x))] if extra_function is not None else []
    restart_index: List[int] = [0] if track_restart else []
    ctime: List[float] = []

    t0 = time.perf_counter()
    if track_ctime:
        ctime = [time.perf_counter() - t0]

    i_total = 0
    n = max(1, int(2.0 * C * np.sqrt(estimated_ratio)))
    obj_estimate: List[float] = [float(f(x) + h(x))]
    n_tab: List[int] = [n]
    cost: List[float] = [obj_estimate[0]] if out_cost else []
    L_tilde = float(L0)
    out = False

    # First block.
    block_len = min(n, max_iter - i_total)
    outputs = FISTA_BT(
        x, L_tilde, rho, delta, block_len, epsilon, f, grad_f, prox_h,
        h=objective_h, exit_crit=exit_crit, sp=sp, out_L=out_L,
        out_ite=out_ite, restarted=True, exit_norm=exit_norm,
        extra_function=extra_function, track_ctime=track_ctime,
    )
    x = outputs[0]
    pos = 1
    if out_cost:
        cost = list(np.concatenate((np.asarray(cost), outputs[pos])))
        pos += 1
    if track_ctime:
        block_time = outputs[pos]
        ctime = list(np.concatenate((np.asarray(ctime), block_time[1:] + ctime[-1])))
        pos += 1
    if extra_function is not None:
        extra_cost = list(np.concatenate((np.asarray(extra_cost), outputs[pos][1:])))
        pos += 1
    tab_L_temp = outputs[pos]
    pos += 1
    if out_L:
        tab_L = list(np.concatenate((np.asarray(tab_L), tab_L_temp)))
    if out_ite:
        tab_ite_temp = outputs[pos]
        tab_ite = list(np.concatenate((np.asarray(tab_ite), tab_ite_temp)))
    fx_last, out = outputs[-2:]
    L_tilde = float(tab_L_temp[-1]) if len(tab_L_temp) else L_tilde
    i_total += block_len
    obj_estimate.append(float(fx_last + h(x)))
    n_tab.append(n)
    t_temp = time.perf_counter() if track_ctime else None

    while i_total < max_iter and not out:
        if track_restart:
            restart_index.append(i_total)
        if track_ctime and t_temp is not None:
            ctime[-1] += time.perf_counter() - t_temp

        block_len = min(n, max_iter - i_total)
        outputs = FISTA_BT(
            x, L_tilde, rho, delta, block_len, epsilon, f, grad_f, prox_h,
            h=objective_h, exit_crit=exit_crit, sp=sp, out_L=out_L,
            out_ite=out_ite, restarted=True, exit_norm=exit_norm,
            extra_function=extra_function, track_ctime=track_ctime,
        )
        x = outputs[0]
        pos = 1
        if out_cost:
            cost = list(np.concatenate((np.asarray(cost), outputs[pos])))
            pos += 1
        if track_ctime:
            block_time = outputs[pos]
            ctime = list(np.concatenate((np.asarray(ctime), block_time[1:] + ctime[-1])))
            pos += 1
        if extra_function is not None:
            extra_cost = list(np.concatenate((np.asarray(extra_cost), outputs[pos][1:])))
            pos += 1
        tab_L_temp = outputs[pos]
        pos += 1
        if out_L:
            tab_L = list(np.concatenate((np.asarray(tab_L), tab_L_temp)))
        if out_ite:
            tab_ite_temp = outputs[pos]
            tab_ite = list(np.concatenate((np.asarray(tab_ite), tab_ite_temp)))
        fx_last, out = outputs[-2:]
        L_tilde = float(tab_L_temp[-1]) if len(tab_L_temp) else L_tilde
        t_temp = time.perf_counter() if track_ctime else None

        i_total += block_len
        obj_estimate.append(float(fx_last + h(x)))

        if len(obj_estimate) >= 3:
            obj_arr = np.asarray(obj_estimate, dtype=float)
            n_arr = np.asarray(n_tab, dtype=float)
            denom = obj_arr[1:-1] - obj_arr[-1]
            numer = obj_arr[:-2] - obj_arr[-1]
            valid = (denom > 1e-300) & (numer > 0)
            if np.any(valid):
                tab_q = (4.0 / (rho * (n_arr[:-1][valid] + 1.0) ** 2)) * (numer[valid] / denom[valid])
                q_est = float(np.min(tab_q))
                if q_est > 0 and n <= C / np.sqrt(q_est):
                    n = 2 * n
                if out_condition:
                    condition_estimates.append(q_est)
        n_tab.append(n)

    output = [x]
    if out_cost:
        output.append(np.asarray(cost))
    if track_ctime:
        output.append(np.asarray(ctime))
    if extra_function is not None:
        output.append(np.asarray(extra_cost))
    if out_L:
        output.append(np.asarray(tab_L))
    if out_condition:
        output.append(np.asarray(condition_estimates))
    if out_ite:
        output.append(np.asarray(tab_ite))
    if track_restart:
        output.append(np.asarray(restart_index))
    return output[0] if len(output) == 1 else tuple(output)

PROTOCOL_VERSION = "RCSPS_PAPER_FINAL_NEWS20_INEXACT_ADMM_A2_INDEPENDENT_DAMPING"
RELEASE_SCRIPT = "relcsps_real_logistic_group_sparse_paper.py"
GAP_FLOOR = 1e-14
TUNING_FLOOR = 1e-12
ERR_FLOOR = 1e-14
# Curves are clipped at GAP_FLOOR, while the axis extends one decade lower so
# the truncated tails do not sit on the bottom frame of the paper figures.
PLOT_YMIN = GAP_FLOOR / 10.0
ADMM_ABS_TOL = 1e-6
ADMM_REL_TOL = 1e-5
ADMM_INNER_STEPS = 12
ADMM_RELAXATION = 1.3

# Predeclared paper-final grids, aligned with the companion synthetic scripts.
# They are immutable during and after an experiment: boundary winners are
# recorded for audit and never cause post-hoc extension of any grid.
CSPS_TAU_MULT_GRID = [0.50, 1.00, 1.50, 2.00, 3.00, 4.00, 5.00,
                      6.00, 8.00, 10.00, 12.00, 16.00, 20.00]
CSPS_MU_DAMP_GRID = [0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0]
# A2: this grid selects damping nu; objective strong convexity mu_F_cert=rho
# is fixed by the instance and is never chosen using the tuning score.
# The final delta grid retains the synthetic-protocol interior checkpoints and
# the terminal audit endpoint. It is never enlarged after seeing a result.
CSPS_DELTA_REL_GRID = [1e-10, 1e-8, 1e-6, 1e-2, 1.0, 100.0,
                       1e4, 3e4, 1e5, 3e5]
FISTA_L0_OVER_L_GRID = [1e-5, 1e-4, 1e-3, 0.003, 0.01, 0.03,
                        0.10, 0.30, 1.0, 3.0, 10.0, 30.0, 100.0]
ADLR_RATIO_GRID = [0.0625, 0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0,
                   16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0]
FREE_RHO_GRID = [0.75, 0.80, 0.85, 0.90]
FREE_DELTA_GRID = [0.90, 0.95, 0.99, 0.995, 0.999]
ADMM_RHO_OVER_L_GRID = [
    1e-6, 3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3,
    1e-2, 2e-2, 3e-2, 5e-2, 7.5e-2, 1e-1, 1.5e-1,
    2e-1, 3e-1, 5e-1, 7.5e-1, 1.0, 1.5, 2.0, 5.0, 10.0, 30.0,
]

ALGORITHM_REFERENCES = {
    "FISTA": "Beck and Teboulle, SIAM J. Imaging Sci., 2009, doi:10.1137/080716542",
    "FISTA-BT": "Aujol et al., SIAM J. Optimization, 2024, FISTA-adaBT / Algorithm 1",
    "ADLR-FISTA": "Aujol, Dossal, Labarriere and Rondepierre, JOTA, 2025, FISTA Restart Using an Automatic Estimation of the Growth Parameter",
    "Free-FISTA": "Aujol et al., SIAM J. Optimization, 2024, doi:10.1137/23M158961X",
    "ADMM": "Inexact scaled ADMM; Boyd et al. (2011) framework with a fixed 12-step accelerated-gradient inner solve",
    "RCSPS": "Relativistic-CSPS; proposed method in the accompanying paper",
}


# =============================================================================
# Utilities
# =============================================================================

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


def row_group_norm(W: Array) -> float:
    return float(np.sum(np.linalg.norm(W, axis=1)))


def prox_l21_rows(W: Array, thresh: float) -> Array:
    """prox_{thresh * ||.||_{2,1}} row-wise block soft threshold."""
    norms = np.linalg.norm(W, axis=1, keepdims=True)
    scale = np.maximum(0.0, 1.0 - thresh / np.maximum(norms, 1e-15))
    return scale * W


def selected_group_count(W: Array, tol: float = 1e-9) -> int:
    return int(np.sum(np.linalg.norm(W, axis=1) > tol))


def selected_groups(W: Array, tol: float = 1e-9) -> set:
    return set(np.flatnonzero(np.linalg.norm(W, axis=1) > tol).tolist())


def support_jaccard(W1: Array, W2: Array, tol: float = 1e-9) -> float:
    a = selected_groups(W1, tol)
    b = selected_groups(W2, tol)
    if not a and not b:
        return 1.0
    return float(len(a & b) / max(len(a | b), 1))


def stable_softmax(Z: Array) -> Array:
    Zs = Z - np.max(Z, axis=1, keepdims=True)
    E = np.exp(Zs)
    return E / np.maximum(np.sum(E, axis=1, keepdims=True), 1e-15)


def spectral_norm_sq_sparse(X: sp.spmatrix, iters: int = 60, seed: int = 0) -> float:
    """Power iteration estimate of ||X||_2^2."""
    rng = np.random.default_rng(seed)
    p = X.shape[1]
    v = rng.normal(size=p)
    v /= np.linalg.norm(v) + 1e-15
    for _ in range(iters):
        w = X.T @ (X @ v)
        nw = np.linalg.norm(w)
        if nw <= 1e-15:
            return 0.0
        v = w / nw
    return float(v @ (X.T @ (X @ v)))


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


def train_test_metrics_multiclass(problem, W: Array) -> Dict[str, float]:
    pred_train = np.argmax(problem.X_train @ W, axis=1)
    pred_test = np.argmax(problem.X_test @ W, axis=1)
    return {
        "train_acc": float(accuracy_score(problem.y_train, pred_train)),
        "test_acc": float(accuracy_score(problem.y_test, pred_test)),
        "test_bal_acc": float(balanced_accuracy_score(problem.y_test, pred_test)),
        "test_macro_f1": float(f1_score(problem.y_test, pred_test, average="macro")),
    }


def train_test_metrics_multilabel(problem, W: Array) -> Dict[str, float]:
    P_train = expit(problem.X_train @ W)
    P_test = expit(problem.X_test @ W)
    Yhat_train = (P_train >= 0.5).astype(int)
    Yhat_test = (P_test >= 0.5).astype(int)
    return {
        "train_micro_f1": float(f1_score(problem.Y_train, Yhat_train, average="micro", zero_division=0)),
        "test_micro_f1": float(f1_score(problem.Y_test, Yhat_test, average="micro", zero_division=0)),
        "test_macro_f1": float(f1_score(problem.Y_test, Yhat_test, average="macro", zero_division=0)),
    }


# =============================================================================
# Problem class
# =============================================================================

@dataclass
class RowGroupProblem:
    name: str
    task: str  # "multiclass" or "multilabel"
    X_train: sp.csr_matrix
    X_test: sp.csr_matrix
    y_train: Optional[Array] = None
    y_test: Optional[Array] = None
    Y_train: Optional[Array] = None
    Y_test: Optional[Array] = None
    n_classes: int = 0
    lam: float = 1e-3
    rho: float = 1e-4
    L: float = 1.0
    feature_names: Optional[List[str]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def mu_F_cert(self) -> float:
        """The full ridge term (rho/2)||W||_F^2 certifies this lower bound."""
        if not np.isfinite(self.rho) or self.rho < 0.0:
            raise ValueError("A2 requires a finite nonnegative objective ridge coefficient rho")
        return float(self.rho)

    @property
    def p(self) -> int:
        return int(self.X_train.shape[1])

    @property
    def C(self) -> int:
        return int(self.n_classes)

    @property
    def shape(self) -> Tuple[int, int]:
        return (self.p, self.C)

    @property
    def dim(self) -> int:
        return self.p * self.C

    def zeros(self) -> Array:
        return np.zeros(self.shape, dtype=float)

    def smooth_loss(self, W: Array) -> float:
        n = self.X_train.shape[0]
        if self.task == "multiclass":
            Z = self.X_train @ W
            loss = float(np.mean(logsumexp(Z, axis=1) - Z[np.arange(n), self.y_train]))
        elif self.task == "multilabel":
            Z = self.X_train @ W
            # BCE averaged by n*C for stable scale.
            loss = float(np.mean(np.logaddexp(0.0, Z) - self.Y_train * Z))
        else:
            raise ValueError(self.task)
        return loss + 0.5 * self.rho * float(np.sum(W * W))

    def grad_smooth(self, W: Array) -> Array:
        n = self.X_train.shape[0]
        if self.task == "multiclass":
            Z = self.X_train @ W
            P = stable_softmax(np.asarray(Z))
            P[np.arange(n), self.y_train] -= 1.0
            G = (self.X_train.T @ P) / n + self.rho * W
            return np.asarray(G)
        elif self.task == "multilabel":
            Z = self.X_train @ W
            P = expit(np.asarray(Z))
            G = (self.X_train.T @ (P - self.Y_train)) / (n * self.C) + self.rho * W
            return np.asarray(G)
        else:
            raise ValueError(self.task)

    def nonsmooth(self, W: Array) -> float:
        return self.lam * row_group_norm(W)

    def obj(self, W: Array) -> float:
        return self.smooth_loss(W) + self.nonsmooth(W)

    def prox_h(self, W: Array, step: float) -> Array:
        return prox_l21_rows(W, step * self.lam)

    def metrics(self, W: Array) -> Dict[str, float]:
        if self.task == "multiclass":
            out = train_test_metrics_multiclass(self, W)
        else:
            out = train_test_metrics_multilabel(self, W)
        out["selected_groups"] = selected_group_count(W)
        out["selected_group_ratio"] = float(selected_group_count(W) / max(self.p, 1))
        return out


# =============================================================================
# Dataset builders
# =============================================================================












# =============================================================================
# Direct high-dimensional text datasets from LIBSVM
# =============================================================================





def get_libsvm_file(data_home, key):
    """Resolve the manuscript's local data file; never download."""
    if key != "news20_binary":
        raise ValueError("Only news20.binary is retained")
    path = os.path.join(data_home, "libsvm_text", "news20.binary.bz2")
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise FileNotFoundError(f"Place news20.binary.bz2 at {os.path.abspath(path)}")
    return path

def select_top_sparse_features(X_train, X_test, max_features: int, seed: int = 0):
    """Keep top columns by document frequency to make huge text datasets manageable."""
    if max_features is None or max_features <= 0 or X_train.shape[1] <= max_features:
        return X_train.tocsr(), X_test.tocsr(), np.arange(X_train.shape[1])
    df = np.asarray((X_train != 0).sum(axis=0)).ravel()
    idx = np.argsort(-df)[:max_features]
    idx = np.sort(idx)
    return X_train[:, idx].tocsr(), X_test[:, idx].tocsr(), idx


def make_libsvm_binary_problem(
    *,
    name: str,
    train_path: str,
    test_path: Optional[str] = None,
    seed: int = 0,
    max_samples: int = 12000,
    max_features: int = 30000,
    lam_frac: float = 1.0e-3,
    rho: float = 1e-4,
) -> RowGroupProblem:
    """Binary high-dimensional text -> two-class row-group softmax lasso.

    Although the label is binary, the variable is W in R^{p x 2}, so each text
    feature still forms one row group W[j, :]. This is a real high-dimensional
    group-sparse problem and is much closer to the synthetic group-lasso setting
    than digits/wine/breast.
    """
    print(f"[data] loading LIBSVM file: {train_path}", flush=True)
    X, y = load_svmlight_file(train_path)
    X = X.tocsr().astype(float)
    y = np.asarray(y)

    if test_path:
        print(f"[data] loading LIBSVM test file: {test_path}", flush=True)
        Xte, yte = load_svmlight_file(test_path, n_features=X.shape[1])
        Xte = Xte.tocsr().astype(float)
        yte = np.asarray(yte)
    else:
        Xte = None
        yte = None

    # Reindex labels to 0/1.
    labels = np.unique(y)
    y = np.asarray([0 if v == labels[0] else 1 for v in y], dtype=int)
    if yte is not None:
        yte = np.asarray([0 if v == labels[0] else 1 for v in yte], dtype=int)

    # Subsample training for speed if needed.
    if max_samples and X.shape[0] > max_samples:
        rng = np.random.default_rng(seed)
        idx = rng.choice(X.shape[0], size=max_samples, replace=False)
        X = X[idx]
        y = y[idx]

    if Xte is None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.30, random_state=seed, stratify=y
        )
    else:
        X_train, y_train = X, y
        X_test, y_test = Xte, yte

    # L2-normalize rows; LIBSVM text files are often already normalized, but this is safe.
    X_train = normalize(X_train, norm="l2", axis=1, copy=False).tocsr()
    X_test = normalize(X_test, norm="l2", axis=1, copy=False).tocsr()

    X_train, X_test, feat_idx = select_top_sparse_features(X_train, X_test, max_features=max_features, seed=seed)

    n_classes = 2
    spec2 = spectral_norm_sq_sparse(X_train, iters=80, seed=seed)
    L = spec2 / X_train.shape[0] + rho

    P0 = np.ones((X_train.shape[0], n_classes)) / n_classes
    P0[np.arange(X_train.shape[0]), y_train] -= 1.0
    G0 = np.asarray((X_train.T @ P0) / X_train.shape[0])
    lam_max = float(np.max(np.linalg.norm(G0, axis=1)))
    lam = lam_frac * lam_max

    return RowGroupProblem(
        name=name,
        task="multiclass",
        X_train=X_train.tocsr(),
        X_test=X_test.tocsr(),
        y_train=y_train,
        y_test=y_test,
        n_classes=n_classes,
        lam=lam,
        rho=rho,
        L=float(L),
        feature_names=[f"feature_{int(j)}" for j in feat_idx],
        metadata={
            "dataset": name,
            "source": "LIBSVM binary text dataset",
            "train_path": train_path,
            "test_path": test_path,
            "lambda_max": lam_max,
            "lam_frac": lam_frac,
            "spectral_norm_sq": spec2,
            "max_samples": max_samples,
            "max_features": max_features,
            "original_features_kept": int(len(feat_idx)),
            "note": "binary labels but row-group variable W has two columns/classes",
        },
    )


def make_news20_binary_problem(data_home: str, seed: int, max_samples: int, max_features: int, lam_frac: float, rho: float) -> RowGroupProblem:
    path = get_libsvm_file(data_home, "news20_binary")
    return make_libsvm_binary_problem(
        name="news20_binary_row_group_highdim",
        train_path=path,
        test_path=None,
        seed=seed,
        max_samples=max_samples,
        max_features=max_features,
        lam_frac=lam_frac,
        rho=rho,
    )











# =============================================================================
# Solvers
# =============================================================================

@dataclass
class RunRecord:
    W: Array
    obj_hist: List[float]
    best_hist: List[float]
    time_hist: List[float]
    selected_hist: List[int]
    support_stability_hist: List[float]
    converged: bool = False
    stop_reason: str = "max_iter"
    primal_residual_hist: List[float] = field(default_factory=list)
    dual_residual_hist: List[float] = field(default_factory=list)
    convergence_iteration: Optional[int] = None
    time_q1_hist: List[float] = field(default_factory=list)
    time_q3_hist: List[float] = field(default_factory=list)
    timing_total_samples: List[float] = field(default_factory=list)


class Solvers:
    def __init__(self, problem: RowGroupProblem):
        self.p = problem

    def _new_record(self):
        return [], [], [], [], []

    def _append(self, W, obj_hist, best_hist, time_hist, selected_hist, stability_hist, best_val, t0, W_prev_support=None):
        fx = self.p.obj(W)
        best_val = min(best_val, fx)
        obj_hist.append(float(fx))
        best_hist.append(float(best_val))
        time_hist.append(float(time.perf_counter() - t0))
        selected_hist.append(selected_group_count(W))
        if W_prev_support is None:
            stability_hist.append(1.0)
        else:
            stability_hist.append(support_jaccard(W, W_prev_support))
        return best_val


    def fista(self, max_iter: int, step: float) -> RunRecord:
        W = self.p.zeros()
        Y = W.copy()
        t = 1.0
        obj, best, tm, sel, stab = self._new_record()
        best_val = float("inf")
        t0 = time.perf_counter()
        W_prev_support = None
        for _ in range(max_iter):
            W_old = W.copy()
            W = self.p.prox_h(Y - step * self.p.grad_smooth(Y), step)
            t_new = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            beta = (t - 1.0) / t_new
            Y = W + beta * (W - W_old)
            t = t_new
            best_val = self._append(W, obj, best, tm, sel, stab, best_val, t0, W_prev_support)
            W_prev_support = W_old
        return RunRecord(W, obj, best, tm, sel, stab)


    def _paper_sp(self, X: Array, Y: Array) -> float:
        return float(np.dot(np.ravel(X), np.ravel(Y)))

    def _paper_exit(self, X: Array, Y: Array) -> float:
        return float(np.linalg.norm(np.ravel(X - Y), 2))

    def _record_from_paper_outputs(self, W: Array, cost, ctime, selected=None) -> RunRecord:
        """Convert official paper-code outputs into this benchmark's RunRecord.

        The official routines return objective and time histories but not the
        whole iterate sequence. Therefore support-stability is filled with 1.0.
        This avoids modifying the original algorithms just to record extra data.
        """
        obj_hist = [float(v) for v in np.asarray(cost, dtype=float).ravel().tolist()]
        best_hist = np.minimum.accumulate(np.asarray(obj_hist, dtype=float)).tolist()
        if ctime is None:
            time_hist = np.arange(len(obj_hist), dtype=float).tolist()
        else:
            time_hist = [float(v) for v in np.asarray(ctime, dtype=float).ravel().tolist()]
            if len(time_hist) < len(obj_hist):
                if not time_hist:
                    time_hist = [0.0]
                time_hist = time_hist + [time_hist[-1]] * (len(obj_hist) - len(time_hist))
            elif len(time_hist) > len(obj_hist):
                time_hist = time_hist[:len(obj_hist)]
        if selected is None:
            selected_hist = [selected_group_count(W)] * len(obj_hist)
        else:
            selected_hist = [int(v) for v in np.asarray(selected).ravel().tolist()]
            if len(selected_hist) < len(obj_hist):
                selected_hist = selected_hist + [selected_hist[-1] if selected_hist else selected_group_count(W)] * (len(obj_hist) - len(selected_hist))
            elif len(selected_hist) > len(obj_hist):
                selected_hist = selected_hist[:len(obj_hist)]
        # The original paper routines expose objective/time/group-count but not
        # the iterate sequence, so Jaccard stability cannot be reconstructed.
        # Keep it missing instead of reporting the misleading value 1.0.
        stability_hist: List[float] = []
        # Official routines include the initial point.  Remove it so max_iter
        # means the same number of updates for all six algorithms.
        if len(obj_hist) > 1:
            obj_hist = obj_hist[1:]
            best_hist = np.minimum.accumulate(np.asarray(obj_hist, dtype=float)).tolist()
            time_hist = time_hist[1:]
            selected_hist = selected_hist[1:]
        return RunRecord(W, obj_hist, best_hist, time_hist, selected_hist, stability_hist)

    def fista_bt(self, max_iter: int, L0: float, rho: float = 0.8,
                 delta: float = 0.95, epsilon: float = 1e-8) -> RunRecord:
        """Paper FISTA_BT / FISTA adaBT baseline.

        This is a direct wrapper around the paper-code FISTA_BT function from
        free_fista_original_algorithms_clean.py.  No SGB full-backtracking,
        no gradient restart, and no objective-restart engineering is added.
        """
        W0 = self.p.zeros()
        outputs = FISTA_BT(
            W0,
            float(L0),
            float(rho),
            float(delta),
            int(max_iter),
            float(epsilon),
            self.p.smooth_loss,
            self.p.grad_smooth,
            self.p.prox_h,
            h=self.p.nonsmooth,
            exit_crit=self._paper_exit,
            sp=self._paper_sp,
            out_L=True,
            out_ite=False,
            restarted=False,
            exit_norm=True,
            extra_function=selected_group_count,
            track_ctime=True,
        )
        # order: W, cost, ctime, selected, tab_L
        W = outputs[0]
        cost = outputs[1]
        ctime = outputs[2]
        selected = outputs[3]
        return self._record_from_paper_outputs(W, cost, ctime, selected)

    def fista_automatic_restart(self, max_iter: int, step: float,
                                epsilon: float = 1e-8,
                                alpha: float = 3.0,
                                C: float = 6.38,
                                estimated_ratio: float = 1.0) -> RunRecord:
        """Paper ADLR FISTA_automatic_restart baseline.

        This is a direct wrapper around the paper-code
        FISTA_automatic_restart function. It replaces the previous
        O'Donoghue--Candès gradient-restart baseline.
        """
        W0 = self.p.zeros()
        outputs = FISTA_automatic_restart(
            W0,
            float(step),
            int(max_iter),
            float(epsilon),
            self.p.grad_smooth,
            self.p.prox_h,
            self.p.obj,
            alpha=float(alpha),
            C=float(C),
            exit_crit=self._paper_exit,
            out_cost=True,
            estimated_ratio=float(estimated_ratio),
            out_mu=False,
            extra_function=selected_group_count,
            track_ctime=True,
            track_restart=False,
        )
        # order: W, cost, ctime, selected
        W = outputs[0]
        cost = outputs[1]
        ctime = outputs[2]
        selected = outputs[3]
        return self._record_from_paper_outputs(W, cost, ctime, selected)

    # Legacy ADLR wrapper retained only for reproducing older result files.

    def free_fista(self, max_iter: int, L0: float, rho: float = 0.8,
                   delta: float = 0.95, C: Optional[float] = None,
                   Lmin: Optional[float] = None,
                   max_backtracks: int = 500) -> RunRecord:
        """Free-FISTA, full Algorithm 3 of Aujol et al. (2024)."""
        p = self.p
        if not (0.0 < rho < 1.0 and 0.0 < delta <= 1.0):
            raise ValueError("Free-FISTA requires rho in (0,1), delta in (0,1].")
        C = float(6.38/math.sqrt(rho) if C is None else C)
        Lmin = float(1e-12*p.L if Lmin is None else Lmin)
        L_plus = max(float(L0), Lmin)
        nblock = max(1, int(math.floor(2.0*C)))
        W_plus = p.zeros(); total = 0
        restart_values: List[float] = [float(p.obj(W_plus))]
        block_lengths: List[int] = []
        obj, best, tm, sel, stab = self._new_record()
        best_val = float("inf"); t0 = time.perf_counter(); W_prev_support = None

        def append(Wnew: Array, Wold: Array) -> None:
            nonlocal best_val, W_prev_support
            best_val = self._append(Wnew, obj, best, tm, sel, stab,
                                    best_val, t0, W_prev_support)
            W_prev_support = Wold

        def fista_adabt(W_start: Array, L_start: float, length: int) -> Tuple[Array, float]:
            W = W_start.copy(); W_prev = W.copy()
            tau = 1.0/max(L_start, Lmin); tk = 1.0
            for _ in range(length):
                tau0 = min(tau/delta, 1.0/Lmin)
                for j in range(max_backtracks+1):
                    tau_trial = max((rho**j)*tau0, 1e-18)
                    t_trial = 0.5*(1.0+math.sqrt(1.0+4.0*(tau/tau_trial)*tk*tk))
                    Y = W + (tk-1.0)/t_trial*(W-W_prev)
                    gradY = p.grad_smooth(Y)
                    W_trial = p.prox_h(Y-tau_trial*gradY, tau_trial)
                    D = W_trial-Y
                    breg = p.smooth_loss(W_trial)-p.smooth_loss(Y)-float(np.sum(gradY*D))
                    if breg <= float(np.sum(D*D))/(2.0*tau_trial)+1e-12:
                        break
                else:
                    raise RuntimeError("Free-FISTA FISTA-adaBT failed.")
                W_old = W
                W_prev, W = W, W_trial
                tau, tk = tau_trial, t_trial
                append(W, W_old)
            return W, max(1.0/tau, Lmin)

        def fb_bt(R: Array, L_start: float) -> Tuple[Array, float]:
            gradR = p.grad_smooth(R)
            for j in range(max_backtracks+1):
                tau = max((rho**j)/max(L_start, Lmin), 1e-18)
                R_plus = p.prox_h(R-tau*gradR, tau)
                D = R_plus-R
                breg = p.smooth_loss(R_plus)-p.smooth_loss(R)-float(np.sum(gradR*D))
                if breg <= float(np.sum(D*D))/(2.0*tau)+1e-12:
                    break
            else:
                raise RuntimeError("Free-FISTA FB-BT failed.")
            append(R_plus, R)
            return R_plus, max(1.0/tau, Lmin)

        while total < max_iter:
            block_len = min(nblock, max_iter-total)
            Rj, Lj = fista_adabt(W_plus, L_plus, block_len)
            total += block_len
            restart_values.append(float(p.obj(Rj)))
            block_lengths.append(int(nblock))
            if block_len < nblock or total >= max_iter:
                W_plus = Rj
                break
            if len(restart_values) >= 3:
                vals = np.asarray(restart_values)
                ns = np.asarray(block_lengths, dtype=float)
                denom = vals[1:-1]-vals[-1]
                numer = vals[:-2]-vals[-1]
                valid = (denom > 1e-300) & (numer > 0.0)
                if np.any(valid):
                    kappa_est = float(np.min(
                        4.0*numer[valid]/(rho*(ns[:-1][valid]+1.0)**2*denom[valid])
                    ))
                    if kappa_est > 0.0 and nblock <= C/math.sqrt(kappa_est):
                        nblock *= 2
            if total < max_iter:
                W_plus, L_plus = fb_bt(Rj, Lj)
                total += 1
        return RunRecord(W_plus, obj, best, tm, sel, stab)

    # Backward-compatible alias used by older code paths.

    def relativistic_csps(
        self,
        max_iter: int,
        tau: float,
        prox_scale: float,
        mu_damp: float,
        delta_rel: float,
        t_init: float = 1e-3,
    ) -> RunRecord:
        W = self.p.zeros()
        Pmom = np.zeros_like(W)
        tau = float(max(tau, 1e-18))
        delta_rel = float(max(delta_rel, 0.0))
        n_dim = max(W.size, 1)
        t_now = t_init

        obj, best, tm, sel, stab = self._new_record()
        best_val = float("inf")
        t0 = time.perf_counter()
        W_prev_support = None

        for _ in range(max_iter):
            t_next = t_now + tau
            r = math.sqrt(rho_timevarying(mu_damp, t_now, t_next))

            P_tilde = r * Pmom
            P_half = P_tilde - 2.0 * tau * self.p.grad_smooth(W)

            s = math.sqrt(1.0 + delta_rel * float(np.sum(P_half * P_half)) / n_dim)
            tau_eff = tau / max(s, 1e-15)

            Y = W + tau_eff * P_half

            # KKT-consistent coupling
            lam_k = 2.0 * prox_scale * tau * tau_eff
            W_new = self.p.prox_h(Y, lam_k)
            U = (Y - W_new) / max(lam_k, 1e-15)

            P_hat = P_half - 2.0 * tau * U
            Pmom = r * P_hat
            W_old = W
            W = W_new
            t_now = t_next

            best_val = self._append(W, obj, best, tm, sel, stab, best_val, t0, W_prev_support)
            W_prev_support = W_old

        return RunRecord(W, obj, best, tm, sel, stab)

    def inexact_admm(
        self,
        max_iter: int,
        rho_admm: float,
        inner_steps: int = ADMM_INNER_STEPS,
        relaxation: float = ADMM_RELAXATION,
        abs_tol: float = ADMM_ABS_TOL,
        rel_tol: float = ADMM_REL_TOL,
    ) -> RunRecord:
        """Nonlinear/inexact ADMM for the row-group logistic objective.

        With the splitting ``W = Z``, the smooth W-subproblem

            g(W) + (rho/2) ||W-(Z-U)||_F^2

        is approximated by a fixed number of accelerated-gradient steps using
        the safe step ``1/(L+rho)``.  The Z-subproblem remains the exact row-
        group proximal map.  The formal protocol fixes ``inner_steps=12`` and
        ``relaxation=1.3`` before tuning; only ``rho/L`` is selected by the
        same fixed-horizon log-gap AUC used for every tunable method.  Residual
        tolerances are recorded diagnostically, and locked trajectories retain
        the common fixed outer-iteration budget.  Wall-clock timing includes
        all inner gradient evaluations.
        """
        p = self.p
        rho_admm = float(max(rho_admm, 1e-18))
        inner_steps = int(max(inner_steps, 1))
        relaxation = float(min(max(relaxation, 1.0), 1.8))
        W = p.zeros()
        Z = W.copy()
        U = np.zeros_like(W)
        obj, best, tm, sel, stab = self._new_record()
        best_val = float("inf")
        t0 = time.perf_counter()
        Z_prev_support = None
        step_w = 1.0 / max(float(p.L) + rho_admm, 1e-18)
        primal_hist: List[float] = []
        dual_hist: List[float] = []
        converged = False
        convergence_iteration: Optional[int] = None

        for iteration in range(1, max_iter + 1):
            V = Z - U
            Y = W.copy()
            W_inner = W.copy()
            t_inner = 1.0
            for _ in range(inner_steps):
                W_old_inner = W_inner.copy()
                grad = p.grad_smooth(Y) + rho_admm * (Y - V)
                W_inner = Y - step_w * grad
                t_next = 0.5 * (
                    1.0 + math.sqrt(1.0 + 4.0 * t_inner * t_inner)
                )
                Y = W_inner + (t_inner - 1.0) / t_next * (
                    W_inner - W_old_inner
                )
                t_inner = t_next
            W = W_inner
            W_hat = relaxation * W + (1.0 - relaxation) * Z
            Z_old = Z.copy()
            Z = p.prox_h(W_hat + U, 1.0 / rho_admm)
            U = U + W_hat - Z

            r_norm = float(np.linalg.norm(W - Z))
            s_norm = float(rho_admm * np.linalg.norm(Z - Z_old))
            eps_pri = math.sqrt(Z.size) * abs_tol + rel_tol * max(
                np.linalg.norm(W), np.linalg.norm(Z)
            )
            eps_dual = (
                math.sqrt(Z.size) * abs_tol
                + rel_tol * rho_admm * np.linalg.norm(U)
            )
            primal_hist.append(r_norm)
            dual_hist.append(s_norm)
            best_val = self._append(
                Z, obj, best, tm, sel, stab, best_val, t0, Z_prev_support
            )
            Z_prev_support = Z_old
            if (not converged) and r_norm <= eps_pri and s_norm <= eps_dual:
                converged = True
                convergence_iteration = iteration

        return RunRecord(
            Z, obj, best, tm, sel, stab, converged,
            "residual_tolerance_recorded_continued_to_budget"
            if converged else "max_iter",
            primal_hist, dual_hist, convergence_iteration,
        )

    # Public alias used by the formal experiment and retained for clarity in
    # result metadata: this is the fixed-inner-budget inexact ADMM, not LADMM.
    def admm(
        self,
        max_iter: int,
        rho_admm: float,
        inner_steps: int = ADMM_INNER_STEPS,
        relaxation: float = ADMM_RELAXATION,
    ) -> RunRecord:
        return self.inexact_admm(
            max_iter=max_iter,
            rho_admm=rho_admm,
            inner_steps=inner_steps,
            relaxation=relaxation,
        )


# =============================================================================
# Tuning and experiment runner
# =============================================================================

def _boundary_report(params: Dict[str, Any], grids: Dict[str, List[float]],
                     tol: float = 1e-14) -> Dict[str, Any]:
    report: Dict[str, Any] = {}
    for key, grid in grids.items():
        if key not in params or not grid:
            continue
        value = float(params[key]); lo = float(grid[0]); hi = float(grid[-1])
        at_low = abs(value-lo) <= tol*max(1.0, abs(lo))
        at_high = abs(value-hi) <= tol*max(1.0, abs(hi))
        report[key] = {
            "value": value, "grid_min": lo, "grid_max": hi,
            "at_lower_boundary": bool(at_low),
            "at_upper_boundary": bool(at_high),
            "on_boundary": bool(at_low or at_high),
        }
    return report


def _finalize_boundary_audit(tuned: Dict[str, Any]) -> None:
    """Record endpoint winners without changing the predeclared final grids."""
    hits: List[Dict[str, Any]] = []
    accepted: List[Dict[str, Any]] = []
    for method in PLOT_ORDER:
        cfg = tuned.get(method, {})
        for parameter, info in cfg.get("boundary_report", {}).items():
            if method == "Free-FISTA" and parameter in {"rho", "delta"}:
                if info.get("on_boundary"):
                    accepted.append({"method": method, "parameter": parameter,
                                     "reason": "finite paper-compatible algorithm-constant set", **info})
                continue
            if method == "RCSPS" and parameter == "mu_damp" and float(info.get("value", 1.0)) == 0.0:
                if info.get("on_boundary"):
                    accepted.append({"method": method, "parameter": parameter,
                                     "reason": "nu=0 gives gamma_0(t)=3/t, not zero damping", **info})
                continue
            if method == "RCSPS" and parameter == "delta_rel" and bool(info.get("at_lower_boundary")):
                accepted.append({"method": method, "parameter": parameter,
                                 "reason": "predeclared numerical nonrelativistic limit delta_rel=1e-10", **info})
                continue
            if method in {"FISTA-BT", "Free-FISTA"} and parameter == "L0_over_L" and bool(info.get("at_lower_boundary")):
                accepted.append({"method": method, "parameter": parameter,
                                 "reason": "predeclared numerical initialization floor for an internally backtracking method", **info})
                continue
            if info.get("grid_min") == info.get("grid_max"):
                continue
            if info.get("on_boundary"):
                hits.append({"method": method, "parameter": parameter, **info})
    tuned["boundary_audit"] = {
        "passed": not hits,
        "material_boundary_hits": hits,
        "accepted_nonmaterial_endpoints": accepted,
        "policy": (
            "The final grids are predeclared and immutable. Endpoint winners "
            "are reported and saved; they never trigger post-hoc grid expansion."
        ),
        "post_hoc_grid_expansion": False,
    }
    if hits:
        message = "; ".join(f"{h['method']}.{h['parameter']}={h['value']}" for h in hits)
        print("[boundary warning; fixed grid retained] " + message, flush=True)


def proximal_gradient_residual(problem: RowGroupProblem, W: Array) -> float:
    step = 1.0 / max(problem.L, 1e-18)
    prox = problem.prox_h(W-step*problem.grad_smooth(W), step)
    return float(np.linalg.norm((W-prox)/step))


def compute_high_accuracy_reference(
    problem: RowGroupProblem, max_iter: int = 5000, tol: float = 1e-10
) -> Dict[str, Any]:
    """Independent monotone accelerated proximal-gradient reference solve.

    This trajectory is never plotted or treated as a competing method.  It
    uses training data only and supplies one common high-accuracy objective for
    all tuning scores and reported gaps.
    """
    W = problem.zeros(); Y = W.copy(); t = 1.0
    fW = float(problem.obj(W)); start = time.perf_counter()
    residual = proximal_gradient_residual(problem, W)
    scaled_residual = residual / max(1.0, float(np.linalg.norm(W)))
    completed = 0
    step = 1.0 / max(problem.L, 1e-18)
    restart_period = max(20, int(math.ceil(math.sqrt(
        max(problem.L, 1e-18)/max(problem.rho, 1e-18)
    ))))
    for k in range(1, int(max_iter)+1):
        candidate = problem.prox_h(Y-step*problem.grad_smooth(Y), step)
        f_candidate = float(problem.obj(candidate))
        if not np.isfinite(f_candidate) or f_candidate > fW + 1e-13*max(1.0, abs(fW)):
            # Monotone restart from the accepted point.
            Y = W.copy(); t = 1.0
            candidate = problem.prox_h(W-step*problem.grad_smooth(W), step)
            f_candidate = float(problem.obj(candidate))
        W_old = W
        if f_candidate <= fW:
            W = candidate; fW = f_candidate
        t_next = 0.5*(1.0+math.sqrt(1.0+4.0*t*t))
        Y = W + ((t-1.0)/t_next)*(W-W_old)
        t = t_next
        if k % restart_period == 0:
            Y = W.copy(); t = 1.0
        completed = k
        if k == 1 or k % 25 == 0 or k == int(max_iter):
            residual = proximal_gradient_residual(problem, W)
            scaled_residual = residual / max(1.0, float(np.linalg.norm(W)))
            if scaled_residual <= float(tol):
                break
    return {
        "method": "independent monotone accelerated proximal-gradient reference",
        "objective": float(fW),
        "prox_gradient_residual": float(residual),
        "scaled_prox_gradient_residual": scaled_residual,
        "iterations": int(completed),
        "max_iterations": int(max_iter),
        "tolerance": float(tol),
        "periodic_restart_interval": int(restart_period),
        "converged": bool(scaled_residual <= float(tol)),
        "runtime_sec_excluded_from_benchmark": float(time.perf_counter()-start),
        "used_for_tuning": True,
        "uses_test_metrics": False,
        "extra_reference_solver_run": True,
    }


def record_score(rec: RunRecord, f0: Optional[float] = None,
                 f_ref: Optional[float] = None,
                 horizon: Optional[int] = None) -> float:
    """Fixed-horizon trapezoidal log10 normalized-gap AUC; lower is better."""
    vals = np.asarray(rec.obj_hist, dtype=float)
    if vals.size == 0 or not np.all(np.isfinite(vals)):
        return float("inf")
    if horizon is not None and vals.size < int(horizon):
        vals = np.pad(vals, (0, int(horizon)-vals.size), mode="edge")
    if f0 is None or f_ref is None or not np.isfinite(f0) or not np.isfinite(f_ref):
        raise ValueError("The formal real-data score requires f0 and an independent f_ref")
    denom = max(float(f0)-float(f_ref), TUNING_FLOOR)
    relative_gap = np.maximum((vals-float(f_ref))/denom, TUNING_FLOOR)
    log_gap = np.log10(relative_gap)
    if log_gap.size == 1:
        return float(log_gap[0])
    trapezoid = getattr(np, "trapezoid", np.trapz)
    return float(trapezoid(log_gap, dx=1.0) / (log_gap.size - 1))




def tune_relcsps(problem: RowGroupProblem, scan_iters: int, tune_budget: int,
                 f0: float, f_ref: float, seed: int = 0) -> Dict[str, float]:
    """Tune RCSPS on the predeclared, immutable paper-final grid."""
    del seed  # the main tuner is deterministic
    solver = Solvers(problem)
    base_tau = 1.0 / math.sqrt(max(2.0 * problem.L, 1e-18))
    tau_mults = CSPS_TAU_MULT_GRID
    mu_damps = CSPS_MU_DAMP_GRID
    delta_rels = CSPS_DELTA_REL_GRID
    if not mu_damps or any(not np.isfinite(v) or v < 0 for v in mu_damps) or sorted(set(mu_damps)) != list(mu_damps):
        raise ValueError("A2 damping grid must be finite, nonnegative, strictly increasing")
    configs = list(itertools.product(tau_mults, mu_damps, delta_rels))
    if 0 < int(tune_budget) < len(configs):
        idx = np.linspace(0, len(configs)-1, int(tune_budget), dtype=int)
        configs = [configs[int(i)] for i in idx]
    best = None
    for tm, md, dr in configs:
        rec = solver.relativistic_csps(
            max_iter=int(scan_iters), tau=float(tm)*base_tau,
            prox_scale=1.0, mu_damp=float(md), delta_rel=float(dr),
        )
        score = record_score(rec, f0=f0, f_ref=f_ref, horizon=scan_iters)
        if _is_better_score(score, best):
            best = {"tau": float(tm*base_tau), "tau_mult": float(tm),
                    "base_tau": float(base_tau), "prox_scale": 1.0,
                    "mu_damp": float(md), "delta_rel": float(dr),
                    "nu_damp": float(md), "mu_F_cert": problem.mu_F_cert,
                    "theory_regime": ("convex_limit" if md == 0.0 else
                                      "certified_curvature" if md <= problem.mu_F_cert
                                      else "empirical_mismatch"),
                    "score": float(score)}
    if best is None:
        raise RuntimeError("RCSPS tuning failed")
    best.update({
        "candidate_count_total": int(len(configs)),
        "full_grid_size": int(len(tau_mults)*len(mu_damps)*len(delta_rels)),
        "search_grid": {"tau_mult": tau_mults, "prox_scale": [1.0],
                        "mu_damp": mu_damps, "delta_rel": delta_rels},
        "score_note": "fixed-horizon trapezoidal log10 normalized-gap AUC to an independent high-accuracy reference",
        "coupling": "lambda_k=2*tau*tau_eff; prox_scale fixed at 1.0",
    })
    evaluated = {
        "tau_mult": sorted({float(c[0]) for c in configs}),
        "mu_damp": sorted({float(c[1]) for c in configs}),
        "delta_rel": sorted({float(c[2]) for c in configs}),
    }
    best["evaluated_grid"] = evaluated
    best["boundary_report"] = _boundary_report(
        best, evaluated)
    best["damping_audit"] = {
        "damping_symbol": "nu", "legacy_code_key": "mu_damp",
        "declared_grid": list(mu_damps), "evaluated_values": evaluated["mu_damp"],
        "selected_nu": float(best["mu_damp"]),
        "mu_F_cert": problem.mu_F_cert,
        "mu_F_source": "rho from the objective's full quadratic ridge term",
        "regime": best["theory_regime"],
        "certified_positive_candidates": [
            float(v) for v in evaluated["mu_damp"] if 0.0 < v <= problem.mu_F_cert],
        "curvature_parameter_compatible_with_strong_convexity_theorem": bool(
            0.0 < best["mu_damp"] <= problem.mu_F_cert),
        "other_step_and_local_stability_hypotheses_still_required": True,
    }
    return best


def tune_free_fista(problem: RowGroupProblem, scan_iters: int,
                    f0: float, f_ref: float) -> Dict[str, Any]:
    """Expanded paper-compatible grid for Algorithm-3 Free-FISTA."""
    solver = Solvers(problem); best = None
    for lo in FISTA_L0_OVER_L_GRID:
        for rho in FREE_RHO_GRID:
            for delta in FREE_DELTA_GRID:
                rec = solver.free_fista(scan_iters, lo*problem.L, rho, delta,
                                        C=6.38/math.sqrt(rho),
                                        Lmin=1e-12*problem.L)
                score = record_score(rec, f0=f0, f_ref=f_ref, horizon=scan_iters)
                if _is_better_score(score, best):
                    best = {"L0": float(lo*problem.L), "L0_over_L": float(lo),
                            "rho": float(rho), "delta": float(delta),
                            "C": float(6.38/math.sqrt(rho)),
                            "Lmin": float(1e-12*problem.L), "score": float(score)}
    if best is None:
        raise RuntimeError("Free-FISTA tuning failed.")
    best.update({"candidate_count": len(FISTA_L0_OVER_L_GRID)*len(FREE_RHO_GRID)*len(FREE_DELTA_GRID),
                 "search_grid": {"L0_over_L": FISTA_L0_OVER_L_GRID,
                                 "rho": FREE_RHO_GRID,
                                 "delta": FREE_DELTA_GRID},
                 "algorithm": "Aujol et al. (2024), Algorithm 3; extra FB-BT and Lmin included",
                 "score_note": "fixed-horizon trapezoidal log10 normalized-gap AUC"})
    best["boundary_report"] = _boundary_report(
        best, {"L0_over_L": FISTA_L0_OVER_L_GRID,
               "rho": FREE_RHO_GRID, "delta": FREE_DELTA_GRID})
    return best


def tune_fista_bt(problem: RowGroupProblem, scan_iters: int,
                  f0: float, f_ref: float) -> Dict[str, Any]:
    """Tune only the initial Lipschitz estimate of paper FISTA-adaBT."""
    solver = Solvers(problem)
    ratios = FISTA_L0_OVER_L_GRID
    rho, delta = 0.8, 0.95
    best = None
    for ratio in ratios:
        rec = solver.fista_bt(scan_iters, L0=ratio*problem.L,
                              rho=rho, delta=delta, epsilon=0.0)
        score = record_score(rec, f0=f0, f_ref=f_ref, horizon=scan_iters)
        info = {"L0": float(ratio*problem.L), "L0_over_L": float(ratio),
                "rho": rho, "delta": delta, "score": float(score)}
        if _is_better_score(score, best):
            best = info
    if best is None:
        raise RuntimeError("FISTA-BT tuning failed")
    best.update({"candidate_count": len(ratios),
                 "search_grid": {"L0_over_L": ratios, "rho": [rho], "delta": [delta]},
                 "score_note": "fixed-horizon trapezoidal log10 normalized-gap AUC"})
    best["boundary_report"] = _boundary_report(best, {"L0_over_L": ratios})
    return best


def tune_adlr_fista(problem: RowGroupProblem, scan_iters: int,
                    f0: float, f_ref: float) -> Dict[str, Any]:
    """Tune ADLR's initial growth-ratio estimate with paper constants fixed."""
    solver = Solvers(problem)
    ratios = ADLR_RATIO_GRID
    C, alpha = 6.38, 3.0
    best = None
    for ratio in ratios:
        rec = solver.fista_automatic_restart(
            scan_iters, step=1.0/problem.L, epsilon=0.0,
            alpha=alpha, C=C, estimated_ratio=ratio)
        score = record_score(rec, f0=f0, f_ref=f_ref, horizon=scan_iters)
        info = {"step": float(1.0/problem.L),
                "estimated_ratio": float(ratio), "C": C, "alpha": alpha,
                "score": float(score)}
        if _is_better_score(score, best):
            best = info
    if best is None:
        raise RuntimeError("ADLR-FISTA tuning failed")
    best.update({"candidate_count": len(ratios),
                 "search_grid": {"estimated_ratio": ratios, "C": [C], "alpha": [alpha]},
                 "algorithm": "ADLR automatic restart with online growth-parameter estimation",
                 "score_note": "fixed-horizon trapezoidal log10 normalized-gap AUC"})
    best["boundary_report"] = _boundary_report(best, {"estimated_ratio": ratios})
    return best


def _dedup_specs(specs):
    """Deduplicate tuple specs while preserving order."""
    seen = set()
    out = []
    for spec in specs:
        key = tuple(round(float(x), 14) for x in spec)
        if key not in seen:
            seen.add(key)
            out.append(tuple(float(x) for x in spec))
    return out


def _uniq_float(vals, *, rel_tol=1e-10):
    out = []
    for v in vals:
        v = float(max(v, 1e-18))
        if not any(abs(v-u) <= rel_tol * max(1.0, abs(u), abs(v)) for u in out):
            out.append(v)
    return out


def _is_better_score(score: float, best: Optional[Dict[str, Any]]) -> bool:
    return np.isfinite(score) and (best is None or score < float(best.get("score", float("inf"))))




def tune_admm(
    problem: RowGroupProblem,
    scan_iters: int,
    f0: float,
    f_ref: float,
) -> Dict[str, Any]:
    """Tune fixed-inner-budget inexact ADMM on the formal ``rho/L`` grid."""
    L = float(max(problem.L, 1e-18))
    solver = Solvers(problem)
    rho_over_L_grid = ADMM_RHO_OVER_L_GRID
    inner_steps = ADMM_INNER_STEPS
    relaxation = ADMM_RELAXATION
    best = None
    for rho_over_L in rho_over_L_grid:
        rho_admm = float(rho_over_L * L)
        try:
            rec = solver.inexact_admm(
                max_iter=int(scan_iters),
                rho_admm=float(rho_admm),
                inner_steps=int(inner_steps),
                relaxation=float(relaxation),
            )
            sc = record_score(rec, f0=f0, f_ref=f_ref, horizon=scan_iters)
        except Exception:
            sc = float("inf")
        info = {
            "rho_admm": float(rho_admm),
            "rho_over_L": float(rho_over_L),
            "inner_step": float(1.0 / (L + rho_admm)),
            "inner_steps": int(inner_steps),
            "relaxation": float(relaxation),
            "score": float(sc),
        }
        if _is_better_score(sc, best):
            best = info
    if best is None:
        best = {"rho_admm": float(1e-2*L), "rho_over_L": 1e-2,
                "inner_step": float(1.0/(L+1e-2*L)),
                "inner_steps": int(inner_steps),
                "relaxation": float(relaxation),
                "score": float("inf")}
    best.update({
        "candidate_count": int(len(rho_over_L_grid)),
        "eval_iters": int(scan_iters),
        "admm_variant": "Nonlinear/Inexact-ADMM with 12 fixed inner accelerated-gradient steps",
        "search_grid": {"rho_over_L": [float(v) for v in rho_over_L_grid],
                        "inner_steps": [int(inner_steps)],
                        "relaxation": [float(relaxation)]},
        "cost_accounting": "one ADMM outer iteration contains 12 smooth-gradient evaluations; wall-clock timing includes all inner work",
        "stopping_rule": {"abs_tol": ADMM_ABS_TOL, "rel_tol": ADMM_REL_TOL,
                          "criterion": "residual tolerance recorded; fixed budget used for reported trajectories"},
        "score": float(best.get("score", float("inf"))),
        "score_note": "fixed-horizon trapezoidal log10 normalized-gap AUC to an independent reference",
    })
    best["boundary_report"] = _boundary_report(
        best, {"rho_over_L": rho_over_L_grid})
    return best


def run_with_median_timing(runner, repeats: int) -> RunRecord:
    reps = [runner() for _ in range(max(1, int(repeats)))]
    n = min(len(r.time_hist) for r in reps)
    base = reps[0]
    for attr in ["obj_hist", "best_hist", "selected_hist", "support_stability_hist",
                 "primal_residual_hist", "dual_residual_hist"]:
        setattr(base, attr, getattr(base, attr)[:n])
    stacked = np.vstack([np.asarray(r.time_hist[:n], dtype=float) for r in reps])
    base.time_hist = np.median(stacked, axis=0).tolist()
    base.time_q1_hist = np.quantile(stacked, 0.25, axis=0).tolist()
    base.time_q3_hist = np.quantile(stacked, 0.75, axis=0).tolist()
    base.timing_total_samples = [float(r.time_hist[n-1]) for r in reps]
    return base


def run_methods(
    problem: RowGroupProblem,
    max_iter: int,
    scan_iters: int,
    tune_budget: int,
    seed: int,
    timing_repeats: int = 5,
    reference_max_iter: int = 5000,
    reference_tol: float = 1e-10,
    formal_validation: bool = True,
) -> Tuple[Dict[str, RunRecord], Dict[str, Any]]:
    print(f"\n=== Running {problem.name} ===")
    print(f"n_train={problem.X_train.shape[0]}, p={problem.p}, C={problem.C}, L={problem.L:.4e}, lambda={problem.lam:.4e}, rho={problem.rho:.1e}")
    solver = Solvers(problem)

    step = 1.0 / max(problem.L, 1e-18)
    f0 = float(problem.obj(problem.zeros()))
    reference = compute_high_accuracy_reference(
        problem, max_iter=reference_max_iter, tol=reference_tol)
    if formal_validation and not bool(reference.get("converged", False)):
        raise RuntimeError(
            "Independent reference did not reach --reference-tol; increase "
            "--reference-max-iter before a formal run."
        )
    f_ref = float(reference["objective"])
    print("[reference]", reference, flush=True)

    tuning_start = time.perf_counter()
    tuned = {
        "RCSPS": tune_relcsps(problem, scan_iters=scan_iters,
                              tune_budget=tune_budget, f0=f0,
                              f_ref=f_ref, seed=seed),
        "FISTA-BT": tune_fista_bt(problem, scan_iters=scan_iters,
                                    f0=f0, f_ref=f_ref),
        "ADLR-FISTA": tune_adlr_fista(problem, scan_iters=scan_iters,
                                        f0=f0, f_ref=f_ref),
        "Free-FISTA": tune_free_fista(problem, scan_iters=scan_iters,
                                       f0=f0, f_ref=f_ref),
        "ADMM": tune_admm(problem, scan_iters=scan_iters, f0=f0, f_ref=f_ref),
        "reference": reference,
        "fixed_baselines": {
            "FISTA": {"step": step, "tuned": False},
        },
        "tuning_protocol": {
            "score": "fixed-horizon trapezoidal log10 normalized objective-gap AUC",
            "scan_iters": int(scan_iters),
            "principle": "per-problem predeclared fixed final grids; common independent training-only reference; test metrics excluded",
            "instance_wise": True,
            "parameters_locked_before_timed_runs": True,
            "reference_used_for_tuning": True,
            "post_hoc_grid_expansion": False,
        },
    }
    tuned["tuning_protocol"]["tuning_time_sec"] = float(time.perf_counter()-tuning_start)
    _finalize_boundary_audit(tuned)
    print("[tuned] RCSPS:", tuned["RCSPS"])
    print("[tuned] ADMM:", tuned["ADMM"])

    bt_cfg = tuned["FISTA-BT"]
    adlr_cfg = tuned["ADLR-FISTA"]
    free_cfg = tuned["Free-FISTA"]
    admm_cfg = tuned["ADMM"]
    runners = {
        "FISTA": lambda: solver.fista(max_iter=max_iter, step=step),
        "FISTA-BT": lambda: solver.fista_bt(
            max_iter=max_iter, L0=bt_cfg["L0"], rho=bt_cfg["rho"],
            delta=bt_cfg["delta"], epsilon=0.0),
        "ADLR-FISTA": lambda: solver.fista_automatic_restart(
            max_iter=max_iter, step=adlr_cfg["step"], epsilon=0.0,
            alpha=adlr_cfg["alpha"], C=adlr_cfg["C"],
            estimated_ratio=adlr_cfg["estimated_ratio"]),
        "Free-FISTA": lambda: solver.free_fista(
            max_iter=max_iter,
            L0=free_cfg.get("L0", problem.L),
            rho=free_cfg.get("rho", 0.8),
            delta=free_cfg.get("delta", 0.95),
            C=free_cfg["C"],
            Lmin=free_cfg["Lmin"],
        ),
        "ADMM": lambda: solver.inexact_admm(
            max_iter=max_iter,
            rho_admm=admm_cfg.get("rho_admm", problem.L),
            inner_steps=admm_cfg.get("inner_steps", ADMM_INNER_STEPS),
            relaxation=admm_cfg.get("relaxation", ADMM_RELAXATION),
        ),
        "RCSPS": lambda: solver.relativistic_csps(
            max_iter=max_iter,
            tau=tuned["RCSPS"]["tau"],
            prox_scale=tuned["RCSPS"]["prox_scale"],
            mu_damp=tuned["RCSPS"]["mu_damp"],
            delta_rel=tuned["RCSPS"]["delta_rel"],
        ),
    }
    records = {name: run_with_median_timing(runner, timing_repeats)
               for name, runner in runners.items()}
    # Verify that the independent reference is at least as accurate as the
    # locked formal trajectories.  A materially lower formal value means the
    # reference budget must be increased before the result is publishable.
    reference_method = None
    reference_iteration = None
    empirical_ref = float("inf")
    for name, rec in records.items():
        vals = np.asarray(rec.obj_hist, dtype=float)
        if vals.size == 0:
            continue
        idx = int(np.argmin(vals))
        value = float(vals[idx])
        if value < empirical_ref:
            empirical_ref = value
            reference_method = name
            reference_iteration = idx + 1
    if not np.isfinite(empirical_ref):
        raise RuntimeError("No finite formal objective was available for the empirical reference")
    reference_slack = 1e-10*max(1.0, abs(f_ref))
    reference_under_resolved = empirical_ref < f_ref-reference_slack
    if formal_validation and reference_under_resolved:
        raise RuntimeError(
            f"Independent reference is under-resolved: formal best {empirical_ref:.12e} "
            f"is below f_ref {f_ref:.12e}. Increase --reference-max-iter."
        )
    tuned["reference"].update({
        "formal_best_objective": float(empirical_ref),
        "formal_best_source_method": reference_method,
        "formal_best_source_iteration": int(reference_iteration),
        "formal_best_minus_reference": float(empirical_ref-f_ref),
        "validation_tolerance": float(reference_slack),
        "validated_against_locked_formal_runs": bool(not reference_under_resolved),
    })
    return records, tuned


def summarize_records(problem: RowGroupProblem, records: Dict[str, RunRecord], tuned: Dict[str, Any]) -> Dict[str, Any]:
    f_ref = float(tuned["reference"]["objective"])
    summary = {}
    for name, rec in records.items():
        final_obj = float(rec.obj_hist[-1])
        best_obj = float(np.min(rec.obj_hist))
        final_gap = max(final_obj - f_ref, 0.0)
        best_gap = max(best_obj - f_ref, 0.0)
        tail = np.asarray(rec.obj_hist[max(0, len(rec.obj_hist)-max(10, len(rec.obj_hist)//5)):])
        support_stab = (float(np.mean(rec.support_stability_hist[-min(len(rec.support_stability_hist), 30):]))
                        if rec.support_stability_hist else None)
        info = {
            "final_obj": final_obj,
            "best_obj": best_obj,
            "final_gap_to_ref": float(final_gap),
            "best_gap_to_ref": float(best_gap),
            "tail_mean_gap_to_ref": float(max(np.mean(tail) - f_ref, 0.0)),
            "late_stage_oscillation": float(max(final_obj - best_obj, 0.0)),
            "runtime_sec": float(rec.time_hist[-1]),
            "runtime_q1_sec": float(rec.time_q1_hist[-1]) if rec.time_q1_hist else float(rec.time_hist[-1]),
            "runtime_q3_sec": float(rec.time_q3_hist[-1]) if rec.time_q3_hist else float(rec.time_hist[-1]),
            "runtime_samples_sec": [float(v) for v in rec.timing_total_samples],
            "selected_groups": int(selected_group_count(rec.W)),
            "tail_support_jaccard": support_stab,
            "iterations": int(len(rec.obj_hist)),
            "converged": bool(rec.converged),
            "stop_reason": rec.stop_reason,
            "final_primal_residual": float(rec.primal_residual_hist[-1]) if rec.primal_residual_hist else None,
            "final_dual_residual": float(rec.dual_residual_hist[-1]) if rec.dual_residual_hist else None,
            "convergence_iteration": rec.convergence_iteration,
            "prox_gradient_residual": proximal_gradient_residual(problem, rec.W),
        }
        if name == "ADMM":
            inner = int(tuned["ADMM"].get("inner_steps", ADMM_INNER_STEPS))
            info["inner_gradient_steps_per_outer_iteration"] = inner
            info["smooth_gradient_evaluations"] = int(len(rec.obj_hist) * inner)
        denom = max(float(problem.obj(problem.zeros()))-f_ref, TUNING_FLOOR)
        rel_gap = np.maximum(np.asarray(rec.obj_hist)-f_ref, 0.0)/denom
        for thr in (1e-2, 1e-4, 1e-6):
            hit = np.where(rel_gap <= thr)[0]
            info[f"time_to_relative_gap_{thr:.0e}"] = (
                float(rec.time_hist[int(hit[0])]) if hit.size else float("inf")
            )
        info.update(problem.metrics(rec.W))
        summary[name] = info
    return {
        "problem": problem.name,
        "task": problem.task,
        "shape": {"n_train": problem.X_train.shape[0], "n_test": problem.X_test.shape[0], "p": problem.p, "C": problem.C},
        "lambda": float(problem.lam),
        "rho": float(problem.rho),
        "mu_F_cert": problem.mu_F_cert,
        "nu_damp_selected": float(tuned["RCSPS"]["mu_damp"]),
        "damping_theory_regime": tuned["RCSPS"]["theory_regime"],
        "L": float(problem.L),
        "f_ref": float(f_ref),
        "reference_kind": "independent high-accuracy monotone accelerated proximal-gradient reference",
        "metadata": problem.metadata,
        "algorithm_references": ALGORITHM_REFERENCES,
        "tuned": tuned,
        "protocol": {
            "algorithms": PLOT_ORDER,
            "admm_display_name": "Inexact-ADMM",
            "admm_variant": "Nonlinear/Inexact-ADMM with 12 inner accelerated-gradient steps and fixed alpha=1.3",
            "admm_inner_steps": ADMM_INNER_STEPS,
            "admm_relaxation": ADMM_RELAXATION,
            "admm_abs_tol": ADMM_ABS_TOL,
            "admm_rel_tol": ADMM_REL_TOL,
            "tuning_data": "training objective only; test metrics excluded",
            "tuning_score": "fixed-horizon trapezoidal log10 normalized objective-gap AUC",
            "reference_used_for_tuning": True,
            "extra_reference_solver_run": True,
            "python": sys.version.split()[0],
            "platform": sys.platform,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "scikit_learn": sklearn.__version__,
            "protocol_version": PROTOCOL_VERSION,
            "plot_gap_floor": GAP_FLOOR,
            "plot_ymin": PLOT_YMIN,
            "post_hoc_grid_expansion": False,
        },
        "summary": summary,
    }


# =============================================================================
# Plotting
# =============================================================================

PLOT_ORDER = ["RCSPS", "FISTA", "FISTA-BT", "ADLR-FISTA", "Free-FISTA", "ADMM"]


def _ordered(records):
    names = [n for n in PLOT_ORDER if n in records] + [n for n in records if n not in PLOT_ORDER]
    for n in names:
        yield n, records[n]




def _legend_label(name):
    return "Inexact-ADMM" if name == "ADMM" else name


def save_plots(problem, records, payload, out_dir):
    """Figure 4: iteration and median-time views of the same raw gaps."""
    f_ref = float(payload["f_ref"])
    curves = []
    for name, rec in _ordered(records):
        raw_gap = np.asarray(rec.obj_hist, dtype=float) - f_ref
        elapsed = np.asarray(rec.time_hist, dtype=float)
        if raw_gap.ndim != 1 or elapsed.shape != raw_gap.shape or not len(raw_gap):
            raise ValueError(f"{name}: objective and cumulative-time histories must have equal nonzero lengths")
        if not np.all(np.isfinite(elapsed)) or np.any(elapsed < 0) or np.any(np.diff(elapsed) < 0):
            raise ValueError(f"{name}: cumulative times must be finite, nonnegative and nondecreasing")
        values = np.maximum(raw_gap, GAP_FLOOR)
        curves.append((name, values, elapsed))

    fig, axes = plt.subplots(1, 2, figsize=(6.8, 3.3))
    for name, values, elapsed in curves:
        style = _paper_style(name, len(values))
        label = _legend_label(name)
        axes[0].semilogy(np.arange(1, len(values)+1), values, label=label, **style)
        # time_hist is the per-iteration median of the locked timing runs;
        # replotting reads the exact same saved times without interpolation.
        axes[1].semilogy(elapsed, values, label=label, **style)
    for ax, title, xlabel in zip(axes, ("(a)", "(b)"), ("Iteration", "Time (s)")):
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(r"$F(W_k)-F_{\mathrm{ref}}$")
        _paper_axis(ax, gap=True)
    _paper_legend(fig, axes, ncol=3, top=0.82)
    _save_paper_figure(fig, os.path.join(out_dir, "assets", "figure-04.pdf"))


def replot_saved_results(source, out_root):
    from pathlib import Path
    from types import SimpleNamespace
    source = Path(source)
    paths = [source / "raw_trajectories.npz"] if (source / "raw_trajectories.npz").is_file() else sorted(source.glob("*/raw_trajectories.npz"))
    matches = []
    for path in paths:
        summary = path.parent / "summary.json"
        if summary.is_file():
            payload = json.loads(summary.read_text(encoding="utf-8"))
            if "news20" in str(payload.get("problem", "")).lower():
                matches.append((path, payload))
    if len(matches) != 1:
        raise ValueError("Expected exactly one saved news20.binary result with summary.json")
    path, payload = matches[0]
    # Refuse to silently relabel trajectories from a different ADMM implementation.
    protocol = payload.get("protocol", {})
    inner = protocol.get("admm_inner_steps")
    if inner is not None and int(inner) != ADMM_INNER_STEPS:
        raise ValueError("Saved ADMM inner-step count differs from this script's 12-step Inexact-ADMM")
    records = {}
    with np.load(path, allow_pickle=False) as data:
        for name in PLOT_ORDER:
            key = name.lower().replace("-", "_").replace(" ", "_")
            time_key = f"{key}__time_sec"
            if time_key not in data:
                raise ValueError(f"Saved {name} trajectory has no per-iteration timing array: {time_key}")
            records[name] = SimpleNamespace(
                obj_hist=data[f"{key}__objective"],
                time_hist=data[time_key],
            )
    save_plots(None, records, payload, out_root)
    print("[replot]", os.path.join(out_root, "assets", "figure-04.pdf"))






def save_raw_trajectories(records: Dict[str, RunRecord], out_dir: str) -> None:
    """Save un-clipped per-iteration arrays for tables and independent plots."""
    arrays: Dict[str, Array] = {}
    for method, rec in records.items():
        key = method.lower().replace("-", "_").replace(" ", "_")
        arrays[f"{key}__objective"] = np.asarray(rec.obj_hist, dtype=float)
        arrays[f"{key}__best_objective"] = np.asarray(rec.best_hist, dtype=float)
        arrays[f"{key}__time_sec"] = np.asarray(rec.time_hist, dtype=float)
        arrays[f"{key}__time_q1_sec"] = np.asarray(rec.time_q1_hist, dtype=float)
        arrays[f"{key}__time_q3_sec"] = np.asarray(rec.time_q3_hist, dtype=float)
        arrays[f"{key}__timing_total_samples_sec"] = np.asarray(rec.timing_total_samples, dtype=float)
        arrays[f"{key}__selected_groups"] = np.asarray(rec.selected_hist, dtype=int)
        arrays[f"{key}__support_stability"] = np.asarray(rec.support_stability_hist, dtype=float)
        arrays[f"{key}__primal_residual"] = np.asarray(rec.primal_residual_hist, dtype=float)
        arrays[f"{key}__dual_residual"] = np.asarray(rec.dual_residual_hist, dtype=float)
    np.savez_compressed(os.path.join(out_dir, "raw_trajectories.npz"), **arrays)


def save_parameter_and_boundary_audit(
    problem: RowGroupProblem, tuned: Dict[str, Any], out_dir: str
) -> None:
    """Save compact selected parameters and the complete boundary audit."""
    selected_fields = {
        "RCSPS": ["tau", "tau_mult", "base_tau", "prox_scale", "mu_damp", "nu_damp", "mu_F_cert", "theory_regime", "delta_rel"],
        "FISTA-BT": ["L0", "L0_over_L", "rho", "delta"],
        "ADLR-FISTA": ["step", "estimated_ratio", "C", "alpha"],
        "Free-FISTA": ["L0", "L0_over_L", "rho", "delta", "C", "Lmin"],
        "ADMM": ["rho_admm", "rho_over_L", "inner_step", "inner_steps", "relaxation"],
    }
    methods: Dict[str, Any] = {
        "FISTA": {
            "selected": json_safe(tuned["fixed_baselines"]["FISTA"]),
            "tuned": False,
        }
    }
    per_method_boundary: Dict[str, Any] = {}
    for method, fields in selected_fields.items():
        cfg = tuned[method]
        methods[method] = {
            "selected": {key: json_safe(cfg[key]) for key in fields if key in cfg},
            "score": json_safe(cfg.get("score")),
            "candidate_count": json_safe(
                cfg.get("candidate_count", cfg.get("candidate_count_total"))
            ),
            "search_grid": json_safe(cfg.get("search_grid", {})),
        }
        per_method_boundary[method] = json_safe(cfg.get("boundary_report", {}))

    selected_payload = {
        "problem": problem.name,
        "protocol_version": PROTOCOL_VERSION,
        "score_rule": "fixed-horizon trapezoidal log10 normalized objective-gap AUC",
        "grid_policy": "predeclared immutable final grids; no post-hoc expansion",
        "methods": methods,
    }
    boundary_payload = {
        "problem": problem.name,
        "protocol_version": PROTOCOL_VERSION,
        "per_method": per_method_boundary,
        "summary": json_safe(tuned.get("boundary_audit", {})),
    }
    with open(os.path.join(out_dir, "selected_parameters.json"), "w", encoding="utf-8") as f:
        json.dump(selected_payload, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "boundary_audit.json"), "w", encoding="utf-8") as f:
        json.dump(boundary_payload, f, ensure_ascii=False, indent=2)



def write_experiment_formulations(out_root: str) -> None:
    """Write a concise mathematical description of the real high-dimensional experiments."""
    ensure_dir(out_root)
    txt = r"""Real high-dimensional row-group sparse experiments
====================================================

For news20.binary, the model is a row-group sparse multinomial logistic problem:

    min_W  (1/n) sum_i CE(softmax(x_i^T W), y_i)
           + (rho/2) ||W||_F^2
           + lambda sum_{j=1}^p ||W[j, :]||_2.

For binary LIBSVM datasets, W has two columns/classes, so each text feature j is still
a row group:

    G_j = { W[j, 0], W[j, 1] }.

The nonsmooth term is exactly the group lasso penalty, and its proximal operator is
row-wise block soft-thresholding:

    prox(V)[j, :] = max(0, 1 - alpha*lambda / ||V[j, :]||_2) V[j, :].

Compared methods:
    FISTA, FISTA-BT, ADLR-FISTA, paper-original Free-FISTA,
    nonlinear/inexact ADMM with 12 fixed inner accelerated-gradient steps,
    and RCSPS (Relativistic-CSPS).

RCSPS uses the KKT-consistent coupling.  In the formal protocol
prox_scale is fixed at 1.0, so it is not used as an extra tuning freedom:

    s_k = sqrt(1 + delta_rel ||p_half||^2 / dim),
    tau_eff,k = tau / s_k,
    lambda_k = 2 * tau * tau_eff,k.

Primary metrics:
    objective gap to an independent high-accuracy training-objective reference,
    wall-clock gap,
    raw per-iteration objective gaps; diagnostic metrics remain in summary files.

Tuning and timing protocol:
    A2: mu_F_cert=rho is the objective's fixed certified lower bound.
    The algorithmic damping nu (legacy key mu_damp) is selected independently
    on the declared grid, using training objective values only. An outcome
    nu>rho is empirical and does not inherit a matched-parameter rate theorem.
    Every tunable method uses the same fixed scan horizon and the same
    trapezoidal log10 normalized objective-gap AUC.  The reference is computed by an
    independent monotone accelerated proximal-gradient solve using training
    data only.  Parameters are locked before benchmark timing.  The iteration
    figure uses outer iterations; one ADMM outer iteration contains 12 smooth
    gradient evaluations.  Wall-clock timing includes all inner work
    and is reported as the median of repeated locked runs with IQR retained.
    All tuning grids are predeclared and fixed. Boundary winners are saved for
    audit and never trigger post-hoc grid expansion.

Dataset:
    Local news20.binary from the LIBSVM high-dimensional sparse text collection.
    This local-only version never downloads data; it reads files from data_home/libsvm_text.
"""
    with open(os.path.join(out_root, "experiment_formulations.txt"), "w", encoding="utf-8") as f:
        f.write(txt)


# =============================================================================
# Main CLI
# =============================================================================

def build_problem_by_name(args, exp):
    if exp != "news20bin":
        raise ValueError("Only the manuscript's news20.binary experiment is retained")
    data_home = os.path.abspath(args.data_home)
    return make_news20_binary_problem(data_home, args.seed, args.max_samples,
                                     args.max_features, args.lam_frac, args.rho)


def parse_args():
    import argparse
    ap = argparse.ArgumentParser(description="Section 6.3 news20.binary: RCSPS and 12-step Inexact-ADMM.")
    ap.add_argument("--experiments", nargs="+", default=["news20bin"], choices=["news20bin"])
    ap.add_argument("--replot-from", metavar="RESULT_DIR", help="redraw saved trajectories without loading the dataset")
    ap.add_argument("--out-root", default="results_news20_paper")
    ap.add_argument("--data-home", default="data_real_group_sparse", help="Local data root. The code expects files under data_home/libsvm_text and will not download.")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--max-iter", type=int, default=500)
    ap.add_argument("--scan-iters", type=int, default=200)
    ap.add_argument("--tune-budget", type=int, default=0,
                    help="diagnostic cap for the RCSPS grid; formal default 0 evaluates the full fixed grid")
    ap.add_argument("--timing-repeats", type=int, default=5,
                    help="Locked-run repetitions; median timing is plotted and IQR is saved.")
    ap.add_argument("--reference-max-iter", type=int, default=5000)
    ap.add_argument("--reference-tol", type=float, default=1e-10)
    ap.add_argument("--allow-missing-datasets", action="store_true",
                    help="Diagnostic only: do not fail when a requested dataset is unavailable.")

    ap.add_argument("--max-samples", type=int, default=12000)
    ap.add_argument("--max-features", type=int, default=30000)
    ap.add_argument("--rho", type=float, default=1e-4)
    ap.add_argument("--lam-frac", type=float, default=1e-3)

    return ap.parse_args()


def main():
    args = parse_args()
    if args.replot_from:
        replot_saved_results(args.replot_from, args.out_root)
        return
    if not np.isfinite(args.rho) or args.rho < 0.0:
        raise ValueError("A2 requires --rho to be finite and nonnegative")
    assert PLOT_ORDER == ["RCSPS", "FISTA", "FISTA-BT", "ADLR-FISTA", "Free-FISTA", "ADMM"]
    print(f"[release] RUNNING {RELEASE_SCRIPT}", flush=True)
    print(f"[protocol] {PROTOCOL_VERSION}; plot gap floor={GAP_FLOOR:.0e}", flush=True)
    print("[mode] Local-only dataset mode: this script will NOT download datasets.", flush=True)
    print(f"[mode] Looking for LIBSVM files under: {os.path.abspath(os.path.join(args.data_home, 'libsvm_text'))}", flush=True)
    if args.quick:
        args.max_iter = min(args.max_iter, 80)
        args.scan_iters = min(args.scan_iters, 25)
        args.tune_budget = min(args.tune_budget, 30) if args.tune_budget else 30
        args.max_samples = min(args.max_samples, 1200)
        args.max_features = min(args.max_features, 2000)
        args.timing_repeats = 1
        args.reference_max_iter = min(args.reference_max_iter, 1200)
    else:
        if args.experiments != ["news20bin"]:
            raise ValueError(
                "Paper-formal mode reports only news20.binary; use exactly "
                "--experiments news20bin. Use --quick for diagnostic datasets."
            )
        if args.tune_budget != 0:
            raise ValueError(
                "Formal mode requires --tune-budget 0 so the complete predeclared "
                "RCSPS grid is evaluated. Use --quick for diagnostic subsampling."
            )
    mode_label = "QUICK DIAGNOSTIC (not for paper tables)" if args.quick else "FORMAL FIXED-GRID"
    print(f"[mode] {mode_label}: independent training-only reference, unified trapezoidal log-gap AUC, no test-metric tuning.", flush=True)

    ensure_dir(args.out_root)
    write_experiment_formulations(args.out_root)
    all_payload = {"args": vars(args), "results": {}}
    paper_rows: List[Dict[str, Any]] = []
    t_all = time.perf_counter()

    prepared_problems: List[Tuple[str, RowGroupProblem]] = []
    missing_experiments: List[str] = []
    for exp in args.experiments:
        problem = build_problem_by_name(args, exp)
        if problem is None:
            missing_experiments.append(exp)
        else:
            prepared_problems.append((exp, problem))
    if missing_experiments and not args.allow_missing_datasets:
        raise RuntimeError(
            "Formal run aborted because requested datasets are missing: "
            + ", ".join(missing_experiments)
        )
    if not prepared_problems:
        raise RuntimeError("No requested dataset was successfully loaded.")

    for exp, problem in prepared_problems:
        base_problem_name = problem.name
        problem.metadata["mu_F_cert"] = problem.mu_F_cert
        problem.metadata["mu_F_source"] = "rho from the full quadratic ridge term"
        problem.metadata["fixed_split_seed"] = int(args.seed)
        out_dir = ensure_dir(os.path.join(args.out_root, base_problem_name))
        records, tuned = run_methods(
            problem, max_iter=args.max_iter, scan_iters=args.scan_iters,
            tune_budget=args.tune_budget, seed=args.seed,
            timing_repeats=args.timing_repeats,
            reference_max_iter=args.reference_max_iter,
            reference_tol=args.reference_tol,
            formal_validation=not args.quick,
        )
        payload = summarize_records(problem, records, tuned)
        payload["protocol"].update({"dataset_group": exp, "fixed_split_seed": int(args.seed),
                                    "timing_repeats": int(args.timing_repeats)})
        save_raw_trajectories(records, out_dir)
        save_parameter_and_boundary_audit(problem, tuned, out_dir)
        save_plots(problem, records, payload, args.out_root)

        with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
            json.dump(json_safe(payload), f, ensure_ascii=False, indent=2)

        with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
            f.write(f"Problem: {problem.name}\nTask: {problem.task}\n")
            f.write(f"n_train={problem.X_train.shape[0]}, n_test={problem.X_test.shape[0]}, p={problem.p}, C={problem.C}\n")
            f.write(f"L={problem.L:.8e}, lambda={problem.lam:.8e}, rho={problem.rho:.8e}\n")
            f.write(f"f_ref={payload['f_ref']:.12e}\n\nTuned parameters:\n")
            f.write(json.dumps(json_safe(tuned), ensure_ascii=False, indent=2) + "\n\nMethod summaries:\n")
            for name, info in payload["summary"].items():
                f.write("\n" + name + "\n")
                for k, v in info.items(): f.write(f"  {k}: {v}\n")

        all_payload["results"][problem.name] = payload
        for method, metrics in payload["summary"].items():
            paper_rows.append({"dataset": exp, "fixed_split_seed": args.seed,
                               "method": method, **metrics})
        print(f"[done] {problem.name} -> {out_dir}", flush=True)

    all_payload["dataset_completion"] = {
        "requested": list(args.experiments),
        "completed": [exp for exp, _ in prepared_problems],
        "missing": missing_experiments,
        "complete": not missing_experiments,
    }
    all_payload["runtime_sec"] = float(time.perf_counter() - t_all)
    with open(os.path.join(args.out_root, "all_results_summary.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(all_payload), f, ensure_ascii=False, indent=2)
    if paper_rows:
        keys = sorted({k for row in paper_rows for k in row})
        with open(os.path.join(args.out_root, "paper_results_long.csv"), "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys); writer.writeheader(); writer.writerows(json_safe(paper_rows))

    print("\nDone. Results saved to:", os.path.abspath(args.out_root))


if __name__ == "__main__":
    main()
