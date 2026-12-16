# -*- coding: utf-8 -*-
"""Section 6.5: complete-trajectory structural ablation, RCSPS versus RCSPS-NS.
Only kappa=1e3, 1e4 and 1e6 are retained. The original paired/independent
tuning, full nonlinear solvers, raw trajectories, and timing are retained.
The unused kappa=1 case, frozen-r modal diagnostics and step scans are removed;
the full local-Jacobian experiment is in analyze_relativistic_csps_structure_paper.py.
Outputs: assets/figure-03.pdf (representative), assets/figure-02.pdf (condition scan),
assets/table-02.tex, plus PNG previews and original numerical/audit files.
Usage: python relativistic_csps_structure_ablation_paper_fig6_fixed.py
Replot: python relativistic_csps_structure_ablation_paper_fig6_fixed.py --replot-from OLD_RESULT_DIR
Legacy damping is retained: mu_article=sqrt(mu_damp).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import platform
import tempfile
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "relcsps_matplotlib"))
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
# Original experiment colors, line styles and line widths.
_PAPER_METHOD_STYLES = {
    "CSPS": dict(color="#1f77b4", linestyle="-", linewidth=2.4),
    "CSPS-NS": dict(color="#d62728", linestyle="--", linewidth=2.2),
}


def _paper_style(name, n=0):
    name = {"RCSPS": "CSPS", "RCSPS-NS": "CSPS-NS"}.get(name, name)
    style = dict(_PAPER_METHOD_STYLES[name])
    # Original trajectory panels have no markers. Only the condition sweep
    # uses circle/square markers at the sampled condition numbers.
    if not n:
        style["marker"] = "o" if name == "CSPS" else "s"
    return style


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
PROTOCOL_VERSION = "RELCSPS_STRUCTURE_ABLATION_V4_DAMPING_SENSITIVITY"
GAP_FLOOR = 1e-14
KKT_FLOOR = 1e-16
ANALYSIS_GAP_FLOOR = 1e-12

VARIANT_LABELS = {
    "CSPS": "RCSPS",
    "CSPS-NS": "RCSPS-NS",
}


def ensure_dir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        value = float(obj)
        return value if np.isfinite(value) else None
    return obj


def soft_threshold(x: Array, threshold: float) -> Array:
    return np.sign(x) * np.maximum(np.abs(x) - float(threshold), 0.0)


def log_sinh_positive(x: float) -> float:
    x = max(float(x), 1e-300)
    if x < 20.0:
        return math.log(max(math.sinh(x), 1e-300))
    return x - math.log(2.0) + math.log1p(-math.exp(-2.0 * x))


def rho_timevarying(mu_damp: float, t0: float, t1: float) -> float:
    """Exact integral of gamma(t)=3 sqrt(mu)coth(sqrt(mu)t)."""
    t0 = max(float(t0), 1e-12)
    t1 = max(float(t1), t0 + 1e-15)
    if mu_damp <= 1e-15:
        return float((t0 / t1) ** 3)
    omega = math.sqrt(float(mu_damp))
    return float(math.exp(3.0 * (
        log_sinh_positive(omega * t0) - log_sinh_positive(omega * t1)
    )))


def relativistic_kinetic(momentum: Array, delta_rel: float) -> float:
    p2 = float(np.sum(momentum * momentum))
    d = max(int(momentum.size), 1)
    delta_rel = float(max(delta_rel, 0.0))
    if delta_rel <= 1e-14:
        return 0.5 * p2
    z = delta_rel * p2 / d
    # sqrt(1+z)-1 = z/(sqrt(1+z)+1) is stable for small z.
    return float((d / delta_rel) * (z / (math.sqrt(1.0 + z) + 1.0)))


class CompositeProblem:
    name: str
    L: float
    lam: float
    f_ref: float
    q_ref: Array

    def zeros(self) -> Array:
        return np.zeros_like(self.q_ref)

    def smooth(self, q: Array) -> float:
        raise NotImplementedError

    def objective(self, q: Array) -> float:
        raise NotImplementedError

    def gradient(self, q: Array) -> Array:
        raise NotImplementedError

    def prox(self, q: Array, scale: float) -> Array:
        raise NotImplementedError

    def support_matches_reference(self, q: Array, tol: float = 1e-8) -> bool:
        return False


@dataclass
class ExactDiagonalLasso(CompositeProblem):
    name: str
    diag: Array
    c: Array
    lam: float
    q_ref: Array
    f_ref: float
    L: float
    metadata: Dict[str, Any] = field(default_factory=dict)

    def smooth(self, q: Array) -> float:
        v = q - self.c
        return float(0.5 * np.dot(v, self.diag * v))

    def objective(self, q: Array) -> float:
        return float(self.smooth(q) + self.lam * np.sum(np.abs(q)))

    def gradient(self, q: Array) -> Array:
        return self.diag * (q - self.c)

    def prox(self, q: Array, scale: float) -> Array:
        return soft_threshold(q, float(scale) * self.lam)

    def support_matches_reference(self, q: Array, tol: float = 1e-8) -> bool:
        return bool(np.array_equal(np.abs(q) > tol, np.abs(self.q_ref) > tol))


def make_exact_lasso(
    kappa: float,
    seed: int,
    n: int,
    sparsity: int,
    lam: float,
    active_curv_min: float,
    active_curv_max: float,
) -> ExactDiagonalLasso:
    """KKT-constructed exact LASSO with F(0)-F(x*) normalized to one."""
    rng = np.random.default_rng(int(seed))
    kappa = float(max(kappa, 1.0))
    diag = np.geomspace(1.0 / kappa, 1.0, int(n))
    perm = rng.permutation(int(n))
    diag = diag[perm]

    eligible = np.flatnonzero((diag >= active_curv_min) & (diag <= active_curv_max))
    if eligible.size < sparsity:
        target = math.sqrt(max(active_curv_min * active_curv_max, 1.0 / kappa))
        eligible = np.argsort(np.abs(np.log(np.maximum(diag, 1e-300)) - math.log(target)))
    active = np.asarray(eligible[: int(sparsity)], dtype=int)
    x_star = np.zeros(int(n), dtype=float)
    x_star[active] = rng.choice([-1.0, 1.0], size=active.size) * rng.uniform(0.7, 1.3, size=active.size)
    scale = math.sqrt(1.0 / max(0.5 * float(np.dot(x_star, diag * x_star)), 1e-300))
    x_star *= scale
    z_star = np.zeros_like(x_star)
    z_star[active] = np.sign(x_star[active])
    c = x_star + lam * z_star / diag

    tmp = ExactDiagonalLasso(
        name="", diag=diag, c=c, lam=float(lam), q_ref=x_star,
        f_ref=0.0, L=float(np.max(diag)), metadata={}
    )
    f_star = tmp.objective(x_star)
    if abs((tmp.objective(tmp.zeros()) - f_star) - 1.0) > 1e-8:
        raise RuntimeError("Exact-LASSO initial-gap normalization failed")

    if kappa <= 1.0 + 1e-12:
        name = "normal_lasso_kappa_1"
    elif abs(math.log10(kappa) - 4.0) < 1e-12:
        name = "moderate_ill_lasso_kappa_1e4_midcurv"
    else:
        name = f"ill_lasso_kappa_{kappa:.0e}".replace("+", "")
    tmp.name = name
    tmp.f_ref = float(f_star)
    tmp.metadata = {
        "problem": "0.5*(q-c)^T H(q-c)+lambda*||q||_1",
        "exact_solution_by_KKT_construction": True,
        "n": int(n), "sparsity": int(sparsity), "seed": int(seed),
        "kappa_nominal": float(kappa), "lambda": float(lam),
        "active_curvature_min": float(np.min(diag[active])),
        "active_curvature_max": float(np.max(diag[active])),
        "initial_true_gap": float(tmp.objective(tmp.zeros()) - f_star),
    }
    return tmp


@dataclass(frozen=True)
class SolverConfig:
    tau_mult: float
    mu_damp: float
    delta_rel: float
    prox_scale: float = 1.0
    t_init: float = 1e-3


@dataclass
class RunRecord:
    variant: str
    config: SolverConfig
    objective: List[float]
    gap: List[float]
    best_gap: List[float]
    kkt: List[float]
    momentum_norm: List[float]
    phase_norm: List[float]
    energy: List[float]
    conformal_defect: List[float]
    rho: List[float]
    time_sec: List[float]
    support_match: List[bool]
    failed: bool
    failure_reason: str
    q_final: Array
    p_final: Array
    timing_total_samples: List[float] = field(default_factory=list)


def kkt_residual(problem: CompositeProblem, q: Array) -> float:
    xi = 1.0 / max(float(problem.L), 1e-18)
    mapped = (q - problem.prox(q - xi * problem.gradient(q), xi)) / xi
    return float(np.linalg.norm(mapped))


def run_solver(
    problem: CompositeProblem,
    variant: str,
    config: SolverConfig,
    max_iter: int,
    blowup_factor: float = 1e8,
    momentum_cap: float = 1e12,
) -> RunRecord:
    if variant not in VARIANT_LABELS:
        raise ValueError(f"Unknown variant: {variant}")
    if abs(config.prox_scale - 1.0) > 1e-15:
        raise ValueError("The ablation requires prox_scale=1 for KKT-consistent coupling")

    q = problem.zeros()
    momentum = np.zeros_like(q)
    tau = float(config.tau_mult) / math.sqrt(max(2.0 * problem.L, 1e-18))
    t_now = float(config.t_init)
    alg_elapsed = 0.0

    f0 = problem.objective(q)
    gap0 = max(f0 - problem.f_ref, 0.0)
    kkt0 = kkt_residual(problem, q)
    energy0 = relativistic_kinetic(momentum, config.delta_rel) + 2.0 * gap0

    obj_hist = [float(f0)]
    gap_hist = [float(gap0)]
    best_hist = [float(gap0)]
    kkt_hist = [float(kkt0)]
    mom_hist = [0.0]
    phase_hist = [float(np.linalg.norm(q - problem.q_ref))]
    energy_hist = [float(energy0)]
    defect_hist = [0.0]
    rho_hist = [1.0]
    time_hist = [0.0]
    support_hist = [problem.support_matches_reference(q)]
    failed = False
    reason = ""

    for _ in range(int(max_iter)):
        step_start = time.perf_counter()
        t_next = t_now + tau
        rho = rho_timevarying(config.mu_damp, t_now, t_next)
        r = math.sqrt(max(rho, 0.0))
        p_old = momentum
        grad_old = problem.gradient(q)
        p_tilde = r * p_old
        p_half = p_tilde - 2.0 * tau * grad_old
        s = math.sqrt(1.0 + max(config.delta_rel, 0.0) * float(np.sum(p_half * p_half)) / max(p_half.size, 1))
        tau_eff = tau / max(s, 1e-15)
        y = q + tau_eff * p_half
        lambda_k = 2.0 * tau * tau_eff  # prox_scale is fixed to one.
        q_new = problem.prox(y, lambda_k)
        u_new = (y - q_new) / max(lambda_k, 1e-300)
        if variant == "CSPS":
            momentum_new = r * (p_half - 2.0 * tau * u_new)
        else:
            # Matched non-conformal ablation: this is the only changed line.
            momentum_new = rho * p_old - 2.0 * tau * (grad_old + u_new)
        alg_elapsed += time.perf_counter() - step_start

        q = q_new
        momentum = momentum_new
        t_now = t_next

        if not np.all(np.isfinite(q)) or not np.all(np.isfinite(momentum)):
            failed = True; reason = "NaN_or_Inf"
            break
        fval = problem.objective(q)
        gap = max(float(fval - problem.f_ref), 0.0)
        kkt = kkt_residual(problem, q)
        mom_norm = float(np.linalg.norm(momentum))
        phase_norm = float(math.hypot(np.linalg.norm(q - problem.q_ref), mom_norm))
        energy = relativistic_kinetic(momentum, config.delta_rel) + 2.0 * gap
        defect = float(energy - rho * energy_hist[-1])

        obj_hist.append(float(fval))
        gap_hist.append(float(gap))
        best_hist.append(float(min(best_hist[-1], gap)))
        kkt_hist.append(float(kkt))
        mom_hist.append(mom_norm)
        phase_hist.append(phase_norm)
        energy_hist.append(float(energy))
        defect_hist.append(defect)
        rho_hist.append(float(rho))
        time_hist.append(float(alg_elapsed))
        support_hist.append(problem.support_matches_reference(q))

        if not np.isfinite(fval) or not np.isfinite(kkt):
            failed = True; reason = "nonfinite_metric"
            break
        if gap > float(blowup_factor) * max(gap0, GAP_FLOOR):
            failed = True; reason = "objective_blowup"
            break
        if mom_norm > float(momentum_cap):
            failed = True; reason = "momentum_blowup"
            break

    return RunRecord(
        variant=variant, config=config, objective=obj_hist, gap=gap_hist,
        best_gap=best_hist, kkt=kkt_hist, momentum_norm=mom_hist,
        phase_norm=phase_hist, energy=energy_hist,
        conformal_defect=defect_hist, rho=rho_hist, time_sec=time_hist,
        support_match=support_hist, failed=failed, failure_reason=reason,
        q_final=q.copy(), p_final=momentum.copy(),
    )


def aggregate_timed_runs(reps: Sequence[RunRecord]) -> RunRecord:
    """Use the median cumulative kernel time while retaining one trajectory."""
    reps = list(reps)
    if not reps:
        raise ValueError("At least one timed run is required")
    n = min(len(r.time_sec) for r in reps)
    base = reps[0]
    for attr in (
        "objective", "gap", "best_gap", "kkt", "momentum_norm",
        "phase_norm", "energy", "conformal_defect", "rho", "support_match",
    ):
        setattr(base, attr, getattr(base, attr)[:n])
    time_stack = np.vstack([np.asarray(r.time_sec[:n], dtype=float) for r in reps])
    base.time_sec = np.median(time_stack, axis=0).tolist()
    base.timing_total_samples = [float(r.time_sec[-1]) for r in reps]
    return base


def run_interleaved_timing_jobs(
    problem: CompositeProblem,
    jobs: Sequence[Tuple[str, SolverConfig]],
    max_iter: int,
    repeats: int,
) -> Dict[Tuple[str, SolverConfig], RunRecord]:
    """Time unique jobs in a cyclically rotated order to reduce order bias."""
    unique_jobs: List[Tuple[str, SolverConfig]] = []
    for job in jobs:
        if job not in unique_jobs:
            unique_jobs.append(job)
    for variant, config in unique_jobs:
        run_solver(problem, variant, config, min(8, int(max_iter)))

    samples: Dict[Tuple[str, SolverConfig], List[RunRecord]] = {
        job: [] for job in unique_jobs
    }
    repeats = max(1, int(repeats))
    for rep in range(repeats):
        shift = rep % len(unique_jobs)
        order = unique_jobs[shift:] + unique_jobs[:shift]
        if (rep // len(unique_jobs)) % 2 == 1:
            order = list(reversed(order))
        for variant, config in order:
            samples[(variant, config)].append(
                run_solver(problem, variant, config, max_iter)
            )
    return {job: aggregate_timed_runs(runs) for job, runs in samples.items()}


def tuning_score(record: RunRecord) -> float:
    if record.failed or len(record.gap) < 3:
        return float("inf")
    gap = np.asarray(record.gap, dtype=float)
    kkt = np.asarray(record.kkt, dtype=float)
    mom = np.asarray(record.momentum_norm, dtype=float)
    if not np.all(np.isfinite(gap)) or not np.all(np.isfinite(kkt)) or not np.all(np.isfinite(mom)):
        return float("inf")
    if np.min(gap) > 0.99 * max(gap[0], GAP_FLOOR):
        return float("inf")
    tail = max(5, len(kkt) // 10)
    if len(kkt) >= 2 * tail:
        prev = float(np.median(kkt[-2 * tail:-tail]))
        last = float(np.median(kkt[-tail:]))
        if last > 1.5 * max(prev, KKT_FLOOR) and gap[-1] > 0.9 * gap[0]:
            return float("inf")
    relative_gap = np.maximum(gap / max(gap[0], GAP_FLOOR), GAP_FLOOR)
    return float(np.mean(np.log10(relative_gap)))


def deterministic_subset(items: Sequence[SolverConfig], budget: int) -> List[SolverConfig]:
    items = list(items)
    if budget <= 0 or budget >= len(items):
        return items
    idx = np.linspace(0, len(items) - 1, int(budget), dtype=int)
    return [items[int(i)] for i in np.unique(idx)]


def make_tuning_grid(args: argparse.Namespace) -> List[SolverConfig]:
    tau_mults = args.tau_mults
    mu_grid = args.mu_grid
    delta_grid = args.delta_grid
    configs = [
        SolverConfig(float(tm), float(mu), float(delta), 1.0, float(args.t_init))
        for tm in tau_mults for mu in mu_grid for delta in delta_grid
    ]
    budget = int(args.tune_budget)
    return deterministic_subset(configs, budget)


def tune_variant(
    problem: CompositeProblem,
    variant: str,
    configs: Sequence[SolverConfig],
    scan_iters: int,
) -> Dict[str, Any]:
    best_cfg: Optional[SolverConfig] = None
    best_score = float("inf")
    finite_count = 0
    for cfg in configs:
        record = run_solver(problem, variant, cfg, scan_iters)
        score = tuning_score(record)
        if np.isfinite(score):
            finite_count += 1
        if score < best_score:
            best_score = score
            best_cfg = cfg
    if best_cfg is None:
        raise RuntimeError(f"No admissible tuning candidate for {problem.name}/{variant}")
    parameter_values = {
        "tau_mult": sorted({float(c.tau_mult) for c in configs}),
        "mu_damp": sorted({float(c.mu_damp) for c in configs}),
        "delta_rel": sorted({float(c.delta_rel) for c in configs}),
    }
    boundary_report = {}
    for key, values in parameter_values.items():
        value = float(getattr(best_cfg, key))
        boundary_report[key] = {
            "value": value, "grid_min": values[0], "grid_max": values[-1],
            "at_lower_boundary": bool(value == values[0]),
            "at_upper_boundary": bool(value == values[-1]),
            "on_boundary": bool(value in {values[0], values[-1]}),
        }
    return {
        "variant": variant,
        "config": asdict(best_cfg),
        "score": float(best_score),
        "candidate_count": int(len(configs)),
        "admissible_candidate_count": int(finite_count),
        "score_rule": "mean log10 normalized raw true-gap with numerical-stability exclusions",
        "prox_scale_policy": "fixed at 1.0 for KKT-consistent coupling",
        "boundary_report": boundary_report,
    }


def config_from_dict(d: Dict[str, Any]) -> SolverConfig:
    return SolverConfig(
        tau_mult=float(d["tau_mult"]), mu_damp=float(d["mu_damp"]),
        delta_rel=float(d["delta_rel"]), prox_scale=float(d.get("prox_scale", 1.0)),
        t_init=float(d.get("t_init", 1e-3)),
    )


def first_reached(values: Sequence[float], threshold: float) -> Optional[int]:
    idx = np.flatnonzero(np.asarray(values, dtype=float) <= float(threshold))
    return int(idx[0]) if idx.size else None


def record_metrics(problem: CompositeProblem, record: RunRecord) -> Dict[str, Any]:
    gap = np.asarray(record.gap, dtype=float)
    best = np.asarray(record.best_gap, dtype=float)
    kkt = np.asarray(record.kkt, dtype=float)
    obj = np.asarray(record.objective, dtype=float)
    log_gap = np.log10(np.maximum(gap, np.finfo(float).tiny))
    log_best = np.minimum.accumulate(log_gap)

    # Quantify oscillation only before the objective reaches its floating-point
    # floor.  The old last-20%-of-run metric was identically zero after exact
    # cancellation and therefore could not support a scientific comparison.
    floor_hit = np.flatnonzero(gap <= ANALYSIS_GAP_FLOOR)
    informative_end = int(floor_hit[0]) if floor_hit.size else len(gap)
    if informative_end >= 10:
        informative_start = max(1, informative_end // 2)
        informative_dev = np.maximum(
            log_gap[informative_start:informative_end]
            - log_best[informative_start:informative_end],
            0.0,
        )
        pre_floor_osc = float(np.sqrt(np.mean(informative_dev ** 2)))
        pre_floor_peak = float(np.max(informative_dev))
    else:
        pre_floor_osc = float("nan")
        pre_floor_peak = float("nan")
    all_informative = np.maximum(log_gap[:max(informative_end, 1)] - log_best[:max(informative_end, 1)], 0.0)
    nonmonotone_area_decades = float(np.mean(all_informative))
    overshoot = float(np.max(all_informative))
    nmi = float(np.sum(np.maximum(np.diff(obj), 0.0)) / max(gap[0], GAP_FLOOR))
    positive_defect = np.maximum(np.asarray(record.conformal_defect, dtype=float), 0.0)
    rho = np.asarray(record.rho[1:], dtype=float)
    damping_end = first_reached(kkt, 1e-10)
    damping_end = len(rho) if damping_end is None else max(1, min(int(damping_end), len(rho)))
    informative_rho = rho[:damping_end] if rho.size else np.asarray([np.nan])
    timing = np.asarray(record.timing_total_samples, dtype=float)
    timing_median = float(np.median(timing)) if timing.size else float(record.time_sec[-1])
    timing_mad = float(np.median(np.abs(timing - timing_median))) if timing.size else 0.0
    out: Dict[str, Any] = {
        "problem": problem.name,
        "variant": record.variant,
        "final_gap": float(gap[-1]), "best_gap": float(np.min(gap)),
        "final_kkt": float(kkt[-1]), "best_kkt": float(np.min(kkt)),
        "pre_floor_oscillation_rms_decades": pre_floor_osc,
        "pre_floor_oscillation_peak_decades": pre_floor_peak,
        "pre_floor_nonmonotone_area_decades": nonmonotone_area_decades,
        "pre_floor_max_overshoot_decades": overshoot,
        "informative_gap_iterations": int(informative_end),
        "iterations_recorded": int(len(gap) - 1),
        "normalized_nonmonotone_increase": nmi,
        "max_momentum_norm": float(np.max(record.momentum_norm)),
        "max_phase_norm": float(np.max(record.phase_norm)),
        "positive_conformal_defect_sum": float(np.sum(positive_defect)),
        "positive_conformal_defect_max": float(np.max(positive_defect)),
        "rho_path_min": float(np.nanmin(informative_rho)),
        "rho_path_median": float(np.nanmedian(informative_rho)),
        "rho_path_max": float(np.nanmax(informative_rho)),
        "rho_final": float(rho[-1]) if rho.size else None,
        "r_path_median": float(math.sqrt(max(np.nanmedian(informative_rho), 0.0))),
        "damping_path_scope": "rho_k before paired run first reaches KKT<=1e-10",
        "runtime_median_sec": timing_median,
        "runtime_mad_sec": timing_mad,
        "runtime_q25_sec": float(np.quantile(timing, 0.25)) if timing.size else timing_median,
        "runtime_q75_sec": float(np.quantile(timing, 0.75)) if timing.size else timing_median,
        "runtime_samples_sec": [float(v) for v in record.timing_total_samples],
        "failed": bool(record.failed), "failure_reason": record.failure_reason,
        **{f"K_gap_{eps:.0e}": first_reached(best, eps) for eps in (1e-4, 1e-6, 1e-8, 1e-10)},
    }
    for eps in (1e-4, 1e-6, 1e-8, 1e-10):
        idx = first_reached(best, eps)
        out[f"T_gap_{eps:.0e}_sec"] = float(record.time_sec[idx]) if idx is not None else None
    return out






# -----------------------------------------------------------------------------
# Local modal analysis
# -----------------------------------------------------------------------------

















def plot_representative(records, out_dir):
    """Figure 5: raw paired trajectories, with the actual PG-residual label."""
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 5.4))
    for variant, rec in records.items():
        it = np.arange(len(rec.gap))  # this record includes q_0
        style = _paper_style(variant, len(it))
        label = VARIANT_LABELS[variant]
        axes[0, 0].semilogy(it, np.maximum(rec.gap, GAP_FLOOR), label=label, **style)
        axes[0, 1].semilogy(it, np.maximum(rec.kkt, KKT_FLOOR), label=label, **style)
        axes[1, 0].semilogy(rec.time_sec, np.maximum(rec.gap, GAP_FLOOR), label=label, **style)
        axes[1, 1].semilogy(it, np.maximum(rec.momentum_norm, KKT_FLOOR), label=label, **style)
    labels = [(r"$F(q_k)-F^\ast$", "Iteration"),
              (r"$R_{\mathrm{PG}}(q_k)$", "Iteration"),
              (r"$F(q_k)-F^\ast$", "Time (s)"),
              (r"$\|p_k\|_2$", "Iteration")]
    for index, (ax, (ylabel, xlabel)) in enumerate(zip(axes.ravel(), labels)):
        ax.set_title(f"({chr(97+index)})")
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        _paper_axis(ax, gap=index in (0, 2))
    _paper_legend(fig, axes, ncol=2, top=0.92)
    _save_paper_figure(fig, os.path.join(out_dir, "assets", "figure-03.pdf"))


def plot_condition_sweep(paired_metrics, out_dir):
    """Figure 6. Connect budget-boundary placeholders only as visual guides."""
    paired_metrics = [m for m in paired_metrics if float(m["kappa"]) in (1e3, 1e4, 1e6)]
    if not paired_metrics:
        raise ValueError("No paired manuscript conditions were found")
    problems = sorted({m["problem"] for m in paired_metrics},
                      key=lambda p: float(next(m["kappa"] for m in paired_metrics if m["problem"] == p)))
    kappas = np.asarray([float(next(m["kappa"] for m in paired_metrics if m["problem"] == p)) for p in problems])
    fig, axes = plt.subplots(1, 3, figsize=(6.8, 3.05))
    # Match the curve colors in the manuscript’s Figure 6.
    for variant, curve_color in (("CSPS", "#0072B2"), ("CSPS-NS", "#D55E00")):
        rows = [next(m for m in paired_metrics if m["problem"] == p and m["variant"] == variant) for p in problems]
        style = _paper_style(variant)
        style["color"] = curve_color
        for panel, threshold in enumerate(("K_gap_1e-08", "K_gap_1e-10")):
            reached = np.asarray([float(m[threshold]) if m.get(threshold) is not None else np.nan for m in rows])
            missing = ~np.isfinite(reached)
            budgets = np.asarray([float(m["iterations_recorded"]) for m in rows])
            failed_flags = np.asarray([bool(m.get("failed", False)) for m in rows])
            # Only the plotting copy uses a boundary placeholder. Raw metrics
            # remain unknown, and premature failures remain disconnected.
            displayed = np.where(missing & ~failed_flags, np.maximum(budgets, 1), reached)
            plot_style = dict(style)
            # Actual hits keep their usual marker; boundary points use only
            # the separate hollow triangle, without a square underneath.
            plot_style["markevery"] = np.flatnonzero(~missing).tolist()
            axes[panel].plot(kappas, displayed, label=VARIANT_LABELS[variant], **plot_style)
            for index in np.flatnonzero(~np.isfinite(reached)):
                budget = float(rows[index]["iterations_recorded"])
                failed = bool(rows[index].get("failed", False))
                axes[panel].scatter([kappas[index]], [max(budget, 1)], marker="x" if failed else "^",
                                    color=style["color"] if failed else None,
                                    facecolors=None if failed else "none", edgecolors=style["color"],
                                    s=30, zorder=12)
                axes[panel].annotate("stopped" if failed else f">{int(budget)}",
                                     (kappas[index], max(budget, 1)),
                                     xytext=(0, 7 if variant == "CSPS-NS" else -14),
                                     textcoords="offset points", ha="center",
                                     fontsize=8, color="black")
        momentum = np.asarray([m["max_momentum_norm"] for m in rows], dtype=float)
        axes[2].plot(kappas, np.maximum(momentum, KKT_FLOOR), label=VARIANT_LABELS[variant], **style)
    for index, ax in enumerate(axes):
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xticks(kappas)
        ax.set_xticklabels([rf"$10^{{{int(round(math.log10(k)))}}}$" for k in kappas])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(kappas.min()/3.0, kappas.max()*3.0)
        ax.set_xlabel(r"$\kappa$"); ax.set_title(f"({chr(97+index)})")
        ax.margins(x=0.12, y=0.25)
        _paper_axis(ax)
    axes[0].set_ylabel(r"$K_8$"); axes[1].set_ylabel(r"$K_{10}$")
    axes[2].set_ylabel(r"$\max_k\|p_k\|_2$")
    _paper_legend(fig, axes, ncol=2, top=0.86)
    _save_paper_figure(fig, os.path.join(out_dir, "assets", "figure-02.pdf"))
    budgets = sorted({int(m["iterations_recorded"]) for m in paired_metrics if not m.get("failed", False)})
    if len(budgets) == 1:
        budget = budgets[0]
        boundary_note = rf"空心三角形及$>{budget}$表示在{budget}次外迭代预算内未达到相应精度阈值。"
    else:
        boundary_note = r"空心三角形及$>K$表示在对应的$K$次外迭代预算内未达到相应精度阈值。"
    caption = "\n".join([
        r"\caption{配对消融的条件数扫描：",
        r"(a) 达到$10^{-8}$的迭代数$K_8$；",
        r"(b) 达到$10^{-10}$的迭代数$K_{10}$；",
        r"(c) 最大动量范数。",
        boundary_note,
        r"未达阈值点按预算边界标示，连线仅作视觉引导。}",
    ])
    with open(os.path.join(out_dir, "assets", "figure-02-caption.tex"), "w", encoding="utf-8") as f:
        f.write(caption + "\n")


def write_ablation_latex(path, rows):
    """Export Table 2 from actual raw-gap first-passage metrics."""
    kappas = sorted({float(r["kappa"]) for r in rows if float(r["kappa"]) in (1e3, 1e4, 1e6)})
    lines = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{结构保持消融在配对协议与独立等预算调参下的迭代结果}",
             r"\label{tab:word-2}", r"\begin{tabular}{ccccc}", r"\toprule",
             r"& \multicolumn{2}{c}{配对参数} & \multicolumn{2}{c}{独立调参} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}",
             r"$\kappa$ & RCSPS & RCSPS-NS & RCSPS & RCSPS-NS \\", r"\midrule"]
    for kappa in kappas:
        cells = []
        for protocol, variant in [("paired", "CSPS"), ("paired", "CSPS-NS"), ("independent", "CSPS"), ("independent", "CSPS-NS")]:
            row = next(r for r in rows if float(r["kappa"]) == kappa and r["protocol"] == protocol and r["variant"] == variant)
            cells.append("stopped" if row.get("failed", False) else
                         _format_iteration(row.get("K_gap_1e-08"), int(row["iterations_recorded"])) + "/" +
                         _format_iteration(row.get("K_gap_1e-10"), int(row["iterations_recorded"])))
        exponent = int(round(math.log10(kappa)))
        lines.append(f"$10^{{{exponent}}}$ & " + " & ".join(f"${c}$" if c != "stopped" else c for c in cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
              r"\begin{minipage}{\linewidth}\footnotesize",
              r"注：条目为$K_8/K_{10}$；$>K$表示在$K$次外迭代预算内未达到对应阈值。",
              r"\end{minipage}", r"\end{table}"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def replot_saved_results(source, out_root):
    from pathlib import Path
    from types import SimpleNamespace
    source = Path(source)
    with (source / "ablation_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("kappa", "iterations_recorded", "max_momentum_norm"):
            row[key] = float(row[key])
        for key in ("K_gap_1e-08", "K_gap_1e-10"):
            row[key] = None if row.get(key, "") in ("", "None", "null", "nan") else int(float(row[key]))
        row["failed"] = str(row.get("failed", "False")).lower() in ("true", "1")
    paired = [row for row in rows if row["protocol"] == "paired"]
    representative = next((row["problem"] for row in paired if math.isclose(row["kappa"], 1e4)), None)
    if representative is not None:
        records = {}
        with np.load(source / "raw_trajectories.npz", allow_pickle=False) as data:
            for variant in ("CSPS", "CSPS-NS"):
                key = f"{representative}/paired/{variant}".replace("/", "__").replace(" ", "_")
                fields = {name: data[f"{key}__{name}"] for name in ("gap", "kkt", "momentum_norm", "time_sec")}
                records[variant] = SimpleNamespace(**fields)
        plot_representative(records, out_root)
    plot_condition_sweep(paired, out_root)
    write_ablation_latex(os.path.join(out_root, "assets", "table-02.tex"), rows)
    print("[replot] ablation figures and table saved to", os.path.join(out_root, "assets"))


def _format_iteration(value: Optional[int], budget: int) -> str:
    return str(int(value)) if value is not None else f">{int(budget)}"


def build_independent_tuning_summary(summary_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Create the compact, fair-tuning table used in the paper."""
    rows: List[Dict[str, Any]] = []
    kappas = sorted({float(r["kappa"]) for r in summary_rows if r["protocol"] == "independent" and float(r["kappa"]) >= 1e3})
    for kappa in kappas:
        c = next(r for r in summary_rows if r["protocol"] == "independent" and r["variant"] == "CSPS" and float(r["kappa"]) == kappa)
        n = next(r for r in summary_rows if r["protocol"] == "independent" and r["variant"] == "CSPS-NS" and float(r["kappa"]) == kappa)
        c8, c10 = c.get("K_gap_1e-08"), c.get("K_gap_1e-10")
        n8, n10 = n.get("K_gap_1e-08"), n.get("K_gap_1e-10")
        red8 = (100.0 * (n8 - c8) / n8) if c8 is not None and n8 not in (None, 0) else None
        red10 = (100.0 * (n10 - c10) / n10) if c10 is not None and n10 not in (None, 0) else None
        if red8 is not None and red10 is not None and max(abs(red8), abs(red10)) <= 10.0:
            conclusion = "基本持平，不能声称CSPS更快"
        elif red8 is not None and red10 is not None and min(red8, red10) > 0.0:
            lo, hi = sorted((red8, red10))
            conclusion = f"CSPS减少约{lo:.0f}%–{hi:.0f}%的迭代"
        elif red8 is not None and red10 is not None and max(red8, red10) < 0.0:
            lo, hi = sorted((-red8, -red10))
            conclusion = f"非保结构版本减少约{lo:.0f}%–{hi:.0f}%的迭代"
        else:
            conclusion = "两个精度阈值的排序不一致，需分别报告，不能概括为单方更快"
        rows.append({
            "condition_number": f"1e{int(round(math.log10(kappa)))}",
            "kappa": kappa,
            "CSPS_K8_K10": f"{_format_iteration(c8, c['iterations_recorded'])} / {_format_iteration(c10, c['iterations_recorded'])}",
            "CSPS_NS_K8_K10": f"{_format_iteration(n8, n['iterations_recorded'])} / {_format_iteration(n10, n['iterations_recorded'])}",
            "K8_reduction_percent": red8,
            "K10_reduction_percent": red10,
            "CSPS_T8_sec": c.get("T_gap_1e-08_sec"),
            "CSPS_NS_T8_sec": n.get("T_gap_1e-08_sec"),
            "CSPS_T10_sec": c.get("T_gap_1e-10_sec"),
            "CSPS_NS_T10_sec": n.get("T_gap_1e-10_sec"),
            "CSPS_tau_mult": c["tau_mult"], "CSPS_mu_damp": c["mu_damp"], "CSPS_delta_rel": c["delta_rel"],
            "CSPS_NS_tau_mult": n["tau_mult"], "CSPS_NS_mu_damp": n["mu_damp"], "CSPS_NS_delta_rel": n["delta_rel"],
            "fair_tuning_conclusion": conclusion,
        })
    return rows


def write_paper_reporting_summary(path: str, independent_rows: List[Dict[str, Any]]) -> None:
    """Write a self-contained Markdown note with the exact claims to report."""
    lines = [
        "# Relativistic-CSPS结构消融：正式论文报告摘要", "",
        "## 独立等预算调参结果", "",
        "| 条件数 | RCSPS ($K_8/K_{10}$) | RCSPS-NS ($K_8/K_{10}$) | 公平调参结论 |",
        "|---:|---:|---:|---|",
    ]
    for row in independent_rows:
        lines.append(f"| $10^{{{int(round(math.log10(row['kappa'])))}}}$ | {row['CSPS_K8_K10']} | {row['CSPS_NS_K8_K10']} | {row['fair_tuning_conclusion']} |")
    lines += [
        "", "## 正文必须报告", "",
        "1. 消融对象：RCSPS与RCSPS-NS仅改变末端动量/冲量的共形耦合。",
        "2. 配对协议：相同初值、参数、梯度与近端计算次数，用于结构作用的因果比较。",
        "3. 独立协议：两种方法在完全相同的候选网格、调参预算和评分准则下分别调参，用于公平性与稳健性验证。",
        "4. 主指标：达到真实目标间隙 $10^{-8}$ 和 $10^{-10}$ 的迭代数；同时报告原始目标间隙和近端梯度残差。",
        "5. 辅助指标：核计时与最大动量；计时需同时说明重复次数、交错顺序及MAD。",
        "6. 只把 $\\kappa=1$ 作为一步收敛的实现检查，不纳入性能结论。",
        "7. 结论边界：不得声称所有条件数下均更快、不得把有限时域扫描称为全局稳定域、不得把局部固定阻尼模型等同于完整时变阻尼算法。",
        "", "## 结果解释", "",
        "各条件数下的排序以本次实际计算表格为准；仅报告所测试实例，不预置普遍优越性结论。",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    keys: List[str] = []
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(json_safe(v), ensure_ascii=False) if isinstance(v, (list, dict)) else json_safe(v) for k, v in row.items()})


def save_raw_trajectories(path: str, records: Dict[str, RunRecord]) -> None:
    arrays: Dict[str, Array] = {}
    for key, rec in records.items():
        safe_key = key.replace("/", "__").replace(" ", "_")
        for attr in (
            "objective", "gap", "best_gap", "kkt", "momentum_norm", "phase_norm",
            "energy", "conformal_defect", "rho", "time_sec", "support_match",
        ):
            arrays[f"{safe_key}__{attr}"] = np.asarray(getattr(rec, attr))
    np.savez_compressed(path, **arrays)


def run_problem_ablation(
    problem: CompositeProblem,
    args: argparse.Namespace,
    configs: Sequence[SolverConfig],
    scan_iters: int,
    max_iter: int,
) -> Tuple[Dict[str, Any], Dict[str, RunRecord], List[Dict[str, Any]]]:
    print(f"\n[problem] {problem.name}: L={problem.L:.4e}, lambda={problem.lam:.4e}", flush=True)
    tune_csps = tune_variant(problem, "CSPS", configs, scan_iters)
    tune_ns = tune_variant(problem, "CSPS-NS", configs, scan_iters)
    paired_cfg = config_from_dict(tune_csps["config"])
    ns_cfg = config_from_dict(tune_ns["config"])
    print("[paired params]", asdict(paired_cfg), flush=True)
    print("[independent NS params]", asdict(ns_cfg), flush=True)

    timed = run_interleaved_timing_jobs(
        problem,
        [
            ("CSPS", paired_cfg),
            ("CSPS-NS", paired_cfg),
            ("CSPS", paired_cfg),
            ("CSPS-NS", ns_cfg),
        ],
        max_iter,
        args.timing_repeats,
    )

    records = {
        "paired/CSPS": timed[("CSPS", paired_cfg)],
        "paired/CSPS-NS": timed[("CSPS-NS", paired_cfg)],
        "independent/CSPS": timed[("CSPS", paired_cfg)],
        "independent/CSPS-NS": timed[("CSPS-NS", ns_cfg)],
    }
    metrics: List[Dict[str, Any]] = []
    kappa = float(getattr(problem, "metadata", {}).get("kappa_nominal", np.nan))
    for key, rec in records.items():
        protocol, _ = key.split("/", 1)
        row = record_metrics(problem, rec)
        row.update({"protocol": protocol, "kappa": kappa, **asdict(rec.config)})
        metrics.append(row)

    tuning = {
        "paired_protocol": {
            "selection": "CSPS tuned by the main grid; identical parameters transferred to CSPS-NS",
            "CSPS": tune_csps, "CSPS-NS_config": asdict(paired_cfg),
        },
        "independent_protocol": {
            "selection": "both variants independently tuned on the identical candidate list and horizon",
            "CSPS": tune_csps, "CSPS-NS": tune_ns,
        },
        "shared_candidate_grid": [asdict(c) for c in configs],
        "scan_iters": int(scan_iters),
    }
    return tuning, records, metrics


def build_boundary_audit(all_tuning: Dict[str, Any]) -> Dict[str, Any]:
    """Classify true truncation risks separately from closed physical limits."""
    entries: List[Dict[str, Any]] = []
    unresolved: List[str] = []
    warnings: List[str] = []
    for problem_name, tuning in all_tuning.items():
        sanity_case = problem_name == "normal_lasso_kappa_1"
        independent = tuning["independent_protocol"]
        for variant in VARIANT_LABELS:
            tuned = independent[variant]
            report = tuned["boundary_report"]
            issues: List[str] = []
            resolved_limits: List[str] = []
            for parameter, item in report.items():
                if not item["on_boundary"]:
                    continue
                value = float(item["value"])
                if parameter in {"mu_damp", "delta_rel"} and item["at_lower_boundary"] and value == 0.0:
                    resolved_limits.append(f"{parameter}=0 is a declared closed physical limit")
                else:
                    issues.append(
                        f"{parameter}={value:g} on "
                        f"[{'lower' if item['at_lower_boundary'] else 'upper'}] grid boundary"
                    )
            entry = {
                "problem": problem_name,
                "variant": variant,
                "sanity_case": sanity_case,
                "issues": issues,
                "resolved_physical_limits": resolved_limits,
                "status": "pass" if not issues else ("warning" if sanity_case else "unresolved"),
            }
            entries.append(entry)
            for issue in issues:
                message = f"{problem_name}/{variant}: {issue}"
                if sanity_case:
                    warnings.append(message + " (one-step sanity case; not used for performance claims)")
                else:
                    unresolved.append(message)
    return {
        "paper_ready": not unresolved,
        "unresolved_ill_conditioned_boundaries": unresolved,
        "sanity_case_warnings": warnings,
        "entries": entries,
        "policy": (
            "Only unresolved boundaries in ill-conditioned performance conditions fail the formal audit; "
            "mu=0 and delta=0 are declared closed physical limits."
        ),
    }


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Matched structural ablation for Relativistic-CSPS")
    ap.add_argument("--out-dir", default="results_structure_ablation_paper")
    ap.add_argument("--replot-from", metavar="RESULT_DIR", help="redraw existing raw trajectories and ablation_summary.csv")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=1200)
    ap.add_argument("--sparsity", type=int, default=50)
    ap.add_argument("--lambda", dest="lam", type=float, default=1e-3)
    ap.add_argument("--kappas", type=float, nargs="+", default=[1e3, 1e4, 1e6], choices=[1e3, 1e4, 1e6])
    ap.add_argument("--max-iter", type=int, default=600)
    ap.add_argument("--scan-iters", type=int, default=200)
    ap.add_argument("--timing-repeats", type=int, default=11)
    ap.add_argument("--tau-mults", type=float, nargs="+", default=[0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    ap.add_argument("--mu-grid", type=float, nargs="+", default=[0.0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 3e-1, 1.0, 3.0])
    ap.add_argument("--delta-grid", type=float, nargs="+", default=[0.0, 1e-8, 1e-6, 1e-2, 1.0, 100.0, 1e4, 3e4, 1e5, 3e5])
    ap.add_argument("--tune-budget", type=int, default=0, help="0 uses the full declared synthetic grid")
    ap.add_argument("--t-init", type=float, default=1e-3)
    ap.add_argument(
        "--strict-boundary-audit", action="store_true",
        help="raise after writing all outputs if an ill-conditioned tuning winner remains on an unresolved upper grid boundary",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    if args.replot_from:
        replot_saved_results(args.replot_from, args.out_dir)
        return
    if args.quick:
        args.n = min(args.n, 240)
        args.sparsity = min(args.sparsity, 15)
        args.kappas = [1e4]
        args.max_iter = min(args.max_iter, 120)
        args.scan_iters = min(args.scan_iters, 40)
        args.timing_repeats = 1
        args.tau_mults = [0.5, 1.5, 3.0, 5.0, 6.0, 8.0]
        args.mu_grid = [0.0, 1e-3, 1e-1]
        args.delta_grid = [0.0, 1e-2, 1.0, 1e4]
        args.tune_budget = 0

    out_dir = ensure_dir(args.out_dir)
    print(f"[protocol] {PROTOCOL_VERSION}", flush=True)
    print("[causal comparison] Relativistic-CSPS vs matched Relativistic-CSPS-NS", flush=True)

    all_tuning: Dict[str, Any] = {}
    all_records: Dict[str, RunRecord] = {}
    summary_rows: List[Dict[str, Any]] = []
    representative_records: Optional[Dict[str, RunRecord]] = None
    synthetic_configs = make_tuning_grid(args)

    for kappa in args.kappas:
        problem = make_exact_lasso(
            kappa=kappa, seed=args.seed, n=args.n, sparsity=args.sparsity,
            lam=args.lam, active_curv_min=1e-2 if kappa <= 1e4 else 1e-3,
            active_curv_max=1e-1,
        )
        tuning, records, rows = run_problem_ablation(
            problem, args, synthetic_configs, args.scan_iters, args.max_iter
        )
        all_tuning[problem.name] = tuning
        for key, rec in records.items():
            all_records[f"{problem.name}/{key}"] = rec
        summary_rows.extend(rows)
        if abs(math.log10(max(kappa, 1.0)) - 4.0) < 1e-12:
            representative_records = {
                "CSPS": records["paired/CSPS"],
                "CSPS-NS": records["paired/CSPS-NS"],
            }

    if representative_records is not None:
        plot_representative(representative_records, out_dir)
    paired_metrics = [m for m in summary_rows if m["protocol"] == "paired" and np.isfinite(m["kappa"])]
    plot_condition_sweep(paired_metrics, out_dir)

    write_csv(os.path.join(out_dir, "ablation_summary.csv"), summary_rows)
    write_ablation_latex(os.path.join(out_dir, "assets", "table-02.tex"), summary_rows)
    independent_rows = build_independent_tuning_summary(summary_rows)
    write_csv(os.path.join(out_dir, "independent_tuning_summary.csv"), independent_rows)
    write_paper_reporting_summary(
        os.path.join(out_dir, "paper_reporting_summary.md"), independent_rows
    )
    damping_rows = [
        {
            "problem": row["problem"], "variant": row["variant"], "kappa": row["kappa"],
            "rho_path_min": row["rho_path_min"], "rho_path_median": row["rho_path_median"],
            "rho_path_max": row["rho_path_max"], "rho_final": row["rho_final"],
            "r_path_median": row["r_path_median"],
            "comparison_scope": "realized damping factors from the full time-varying solver",
        }
        for row in paired_metrics
    ]
    write_csv(os.path.join(out_dir, "damping_path_summary.csv"), damping_rows)
    save_raw_trajectories(os.path.join(out_dir, "raw_trajectories.npz"), all_records)
    with open(os.path.join(out_dir, "tuning_results.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(all_tuning), f, ensure_ascii=False, indent=2)

    boundary_audit = build_boundary_audit(all_tuning)
    if args.quick:
        boundary_audit["formal_audit_applicable"] = False
        boundary_audit["paper_ready"] = None
        boundary_audit["quick_mode_note"] = (
            "Quick mode uses intentionally reduced grids and is only a smoke test; "
            "its boundary status must not be used for paper claims."
        )
    else:
        boundary_audit["formal_audit_applicable"] = True
    with open(os.path.join(out_dir, "boundary_audit.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(boundary_audit), f, ensure_ascii=False, indent=2)

    manifest = {
        "protocol_version": PROTOCOL_VERSION,
        "description": "matched conformal-coupling ablation",
        "variants": {
            "CSPS": "p_next=r*(p_half-2*tau*u_next)",
            "CSPS-NS": "p_next=rho*p_old-2*tau*(grad_g(q_old)+u_next)",
            "only_changed_component": "terminal momentum/impulse conformal coupling",
        },
        "fairness": {
            "paired_protocol": True, "equal_budget_independent_protocol": True,
            "same_initial_state": True, "same_gradient_and_prox_counts": True,
            "prox_scale": 1.0, "delta_ablation": False,
            "timing_warmup": 1, "timing_repeats": int(args.timing_repeats),
            "timing_order": "cyclically rotated and reversed interleaving across unique jobs",
            "single_problem_seed_per_condition": True,
        },
        "args": vars(args),
        "boundary_audit": boundary_audit,
        "environment": {
            "python": platform.python_version(), "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "interpretation_limits": [
            "No claim of universal sqrt(2) stability improvement is encoded.",
            "Raw gaps, not only best-so-far gaps, are retained.",
            "Real-data evidence belongs to the paper's separate main benchmark, not this mechanism ablation.",
        ],
    }
    with open(os.path.join(out_dir, "experiment_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(json_safe(manifest), f, ensure_ascii=False, indent=2)
    if args.quick:
        print("[boundary audit] skipped as a formal decision in --quick smoke-test mode", flush=True)
    elif boundary_audit["unresolved_ill_conditioned_boundaries"]:
        print("[boundary audit] unresolved:", flush=True)
        for message in boundary_audit["unresolved_ill_conditioned_boundaries"]:
            print(f"  - {message}", flush=True)
    else:
        print("[boundary audit] passed for all ill-conditioned performance cases", flush=True)
    print(f"\n[done] results saved to: {os.path.abspath(out_dir)}", flush=True)
    if (not args.quick) and args.strict_boundary_audit and boundary_audit["unresolved_ill_conditioned_boundaries"]:
        raise RuntimeError(
            "Strict boundary audit failed after outputs were written: "
            + "; ".join(boundary_audit["unresolved_ill_conditioned_boundaries"])
        )


if __name__ == "__main__":
    main()
