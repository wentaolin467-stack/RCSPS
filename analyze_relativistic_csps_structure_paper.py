#!/usr/bin/env python3
"""Section 6.4: the manuscript's complete local-Jacobian finite-family experiment.
The original models, spectral-radius calculations, frequency searches and audits
are retained. The unreported summary plot is removed. Table 1 is exported to
assets/table-01.tex, with RCSPS / RCSPS-NS labels, directly from computed data.
Usage: python analyze_relativistic_csps_structure_paper.py
Re-export: python analyze_relativistic_csps_structure_paper.py --replot-from OLD_RESULT_DIR
NumPy and SciPy are required; Matplotlib is no longer required by this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "relcsps_structure_mpl")
)

import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
from scipy.optimize import brentq, minimize_scalar


METHODS = ("CSPS", "CSPS-NS")
METHOD_LABELS = {
    "CSPS": "RCSPS",
    "CSPS-NS": "RCSPS-NS",
}


@dataclass(frozen=True)
class LocalModel:
    name: str
    family: str
    case_type: str
    kappa: float
    G: np.ndarray
    S: np.ndarray
    ambient_dimension: int
    normal_dimension: int
    delta: float
    u_star_norm: float
    tau_ref: float
    damping_law: str
    L_ref: float
    fixed_r: Optional[float]


DEFAULT_KAPPAS = (1.0e3, 1.0e4, 1.0e6)


def built_in_section48_config() -> Dict[str, Any]:
    """Return the self-contained, predeclared finite family for Section 4.8.

    The S=0 family uses delta=0 so that the full matrix must reduce exactly to
    the scalar modal corollary after diagonalizing G.  The two S!=0 families
    use independent rotations for G and S.  Their S spectra are nonnegative,
    so they represent admissible curved active-manifold sensitivities rather
    than arbitrary indefinite perturbations.
    """
    tangent_dimension = 4
    ambient_dimension = 1200
    tau_ref = 1.0 / math.sqrt(2.0)
    delta_general = 100.0
    target_alpha_over_tau = 0.95
    u_star_norm_general = math.sqrt(
        ((1.0 / target_alpha_over_tau**2) - 1.0)
        * ambient_dimension
        / (4.0 * delta_general * tau_ref * tau_ref)
    )
    common = {
        "tangent_dimension": tangent_dimension,
        "ambient_dimension": ambient_dimension,
        "normal_dimension": 0,
        "tau_ref": tau_ref,
        "damping_law": "item_asymptotic",
        "L_ref": 1.0,
    }
    models: List[Dict[str, Any]] = []
    for index, kappa in enumerate(DEFAULT_KAPPAS):
        g_eigs = np.geomspace(1.0 / kappa, 1.0, tangent_dimension).tolist()
        models.append(
            {
                **common,
                "name": f"S0_kappa_{kappa:.0e}",
                "family": "S=0 corollary",
                "case_type": "S=0",
                "kappa": kappa,
                "G_eigenvalues": g_eigs,
                "G_rotation_seed": 1100 + index,
                "S_eigenvalues": [0.0] * tangent_dimension,
                "S_rotation_seed": 2100 + index,
                "delta": 0.0,
                "u_star_norm": 0.0,
            }
        )
        # The two PSD curved-manifold spectra are calibrated so that, at the
        # common reference step, ||(I+2*eta*S)^(-1)-I||_2 is approximately
        # 13.2% (family A) and 18.9% (family B).  The same spectra are fixed
        # for every kappa; no condition-specific outcome tuning is used.
        for variant, s_eigs in (
            ("A", [0.0, 0.0160, 0.0640, 0.1600]),
            ("B", [0.0, 0.0245, 0.0980, 0.2450]),
        ):
            models.append(
                {
                    **common,
                    "name": f"Snonzero_{variant}_kappa_{kappa:.0e}",
                    "family": "S!=0 noncommuting",
                    "case_type": "S!=0, GS!=SG",
                    "kappa": kappa,
                    "G_eigenvalues": g_eigs,
                    "G_rotation_seed": 3100 + 10 * index + (variant == "B"),
                    "S_eigenvalues": s_eigs,
                    "S_rotation_seed": 4100 + 10 * index + (variant == "B"),
                    "normal_dimension": 2,
                    "delta": delta_general,
                    "u_star_norm": u_star_norm_general,
                    "target_alpha_over_tau": target_alpha_over_tau,
                }
            )
    return {
        "description": (
            "Section 4.8 finite-family instantiation: one exact S=0 modal "
            "reduction and two PSD noncommuting S!=0 models per kappa; "
            "the curved families have about 13%-19% proximal-Jacobian impact"
        ),
        "analysis": {"tau_scan_max": 3.0},
        "models": models,
    }


def spectral_radius(matrix: np.ndarray) -> float:
    """Return max |lambda_i(matrix)|."""
    return float(np.max(np.abs(np.linalg.eigvals(matrix))))


def _orthogonal_matrix(dimension: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dimension, dimension)))
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    return q @ np.diag(signs)


def _matrix_from_spec(spec: Dict[str, Any], key: str, dimension: int) -> np.ndarray:
    if key in spec:
        matrix = np.asarray(spec[key], dtype=float)
    else:
        eigen_key = f"{key}_eigenvalues"
        seed_key = f"{key}_rotation_seed"
        if eigen_key not in spec:
            raise ValueError(f"model {spec.get('name')} lacks {key} or {eigen_key}")
        eigenvalues = np.asarray(spec[eigen_key], dtype=float)
        if eigenvalues.shape != (dimension,):
            raise ValueError(f"{eigen_key} must contain {dimension} values")
        rotation = _orthogonal_matrix(dimension, int(spec.get(seed_key, 0)))
        matrix = rotation @ np.diag(eigenvalues) @ rotation.T
    if matrix.shape != (dimension, dimension):
        raise ValueError(f"{key} has shape {matrix.shape}, expected {(dimension, dimension)}")
    matrix = 0.5 * (matrix + matrix.T)
    return matrix


def load_models_from_config(config: Dict[str, Any]) -> Tuple[List[LocalModel], Dict[str, Any]]:
    models: List[LocalModel] = []
    for spec in config.get("models", []):
        dimension = int(spec["tangent_dimension"])
        G = _matrix_from_spec(spec, "G", dimension)
        S = _matrix_from_spec(spec, "S", dimension)
        eig_g = np.linalg.eigvalsh(G)
        eig_s = np.linalg.eigvalsh(S)
        if np.min(eig_g) <= 0.0:
            raise ValueError(f"G must be positive definite in model {spec['name']}")
        if np.min(eig_s) < -1.0e-11:
            raise ValueError(f"S must be positive semidefinite in model {spec['name']}")
        ambient_dimension = int(spec.get("ambient_dimension", dimension))
        normal_dimension = int(spec.get("normal_dimension", 0))
        if ambient_dimension < dimension + normal_dimension:
            raise ValueError(
                f"ambient_dimension must be at least tangent+normal dimension in {spec['name']}"
            )
        if normal_dimension < 0:
            raise ValueError("normal_dimension must be nonnegative")
        actual_kappa = float(np.max(eig_g) / np.min(eig_g))
        declared_kappa = float(spec["kappa"])
        if not math.isclose(actual_kappa, declared_kappa, rel_tol=1.0e-7, abs_tol=1.0e-10):
            raise ValueError(
                f"declared kappa={declared_kappa:g} but cond(G)={actual_kappa:g} "
                f"in model {spec['name']}"
            )
        case_type = str(spec.get("case_type", "unspecified"))
        s_norm = float(np.linalg.norm(S, ord="fro"))
        commutator = float(np.linalg.norm(G @ S - S @ G, ord="fro"))
        commutator_normalized = commutator / max(
            float(np.linalg.norm(G, ord="fro") * np.linalg.norm(S, ord="fro")),
            1.0e-300,
        )
        if case_type == "S=0" and s_norm > 1.0e-12:
            raise ValueError(f"case_type S=0 but ||S||_F={s_norm:g} in {spec['name']}")
        if "GS!=SG" in case_type and commutator_normalized <= 1.0e-10:
            raise ValueError(
                f"declared noncommuting model has normalized commutator "
                f"{commutator_normalized:g} in {spec['name']}"
            )
        model = LocalModel(
            name=str(spec["name"]),
            family=str(spec.get("family", "default")),
            case_type=case_type,
            kappa=declared_kappa,
            G=G,
            S=S,
            ambient_dimension=ambient_dimension,
            normal_dimension=normal_dimension,
            delta=float(spec.get("delta", 0.0)),
            u_star_norm=float(spec.get("u_star_norm", 0.0)),
            tau_ref=float(spec.get("tau_ref", 1.0 / math.sqrt(float(spec.get("L_ref", 1.0))))),
            damping_law=str(spec.get("damping_law", "item_asymptotic")),
            L_ref=float(spec.get("L_ref", 1.0)),
            fixed_r=(None if spec.get("fixed_r") is None else float(spec["fixed_r"])),
        )
        models.append(model)
    if not models:
        raise ValueError("configuration contains no models")
    return models, config


def load_models(config_path: Optional[Path]) -> Tuple[List[LocalModel], Dict[str, Any], str]:
    """Load a custom JSON file or the built-in Section 4.8 configuration."""
    if config_path is None:
        config = built_in_section48_config()
        source = "built-in Section 4.8 configuration"
    else:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        source = str(config_path)
    models, raw = load_models_from_config(config)
    return models, raw, source


def half_damping(model: LocalModel, tau: float) -> float:
    if model.fixed_r is not None:
        return model.fixed_r
    if model.damping_law != "item_asymptotic":
        raise ValueError(f"unsupported damping_law={model.damping_law}")
    return float(math.exp(-1.5 * tau * math.sqrt(model.L_ref / model.kappa)))


def effective_drift(model: LocalModel, tau: float) -> Tuple[float, float]:
    denominator = math.sqrt(
        1.0
        + 4.0
        * model.delta
        * tau
        * tau
        * model.u_star_norm
        * model.u_star_norm
        / model.ambient_dimension
    )
    alpha = tau / denominator
    return alpha, tau * alpha


def structural_audit(model: LocalModel) -> Dict[str, float | bool]:
    """Return numerical checks that make the finite-family claim auditable."""
    eig_g = np.linalg.eigvalsh(model.G)
    eig_s = np.linalg.eigvalsh(model.S)
    commutator = model.G @ model.S - model.S @ model.G
    denominator = float(
        np.linalg.norm(model.G, ord="fro") * np.linalg.norm(model.S, ord="fro")
    )
    chi = float(np.linalg.norm(commutator, ord="fro") / max(denominator, 1.0e-300))
    _, eta_ref = effective_drift(model, model.tau_ref)
    proximal_jacobian = np.linalg.inv(
        np.eye(model.G.shape[0]) + 2.0 * eta_ref * model.S
    )
    proximal_jacobian_deviation = float(
        np.linalg.norm(proximal_jacobian - np.eye(model.G.shape[0]), ord=2)
    )
    return {
        "lambda_min_G": float(eig_g[0]),
        "lambda_max_G": float(eig_g[-1]),
        "actual_kappa": float(eig_g[-1] / eig_g[0]),
        "lambda_min_S": float(eig_s[0]),
        "lambda_max_S": float(eig_s[-1]),
        "S_frobenius_norm": float(np.linalg.norm(model.S, ord="fro")),
        "normalized_commutator": chi,
        "proximal_jacobian_deviation": proximal_jacobian_deviation,
        "G_positive_definite": bool(eig_g[0] > 0.0),
        "S_positive_semidefinite": bool(eig_s[0] >= -1.0e-11),
    }


def modal_matrix_s_zero(ell: float, tau: float, r: float, method: str) -> np.ndarray:
    """Two-dimensional corollary obtained from the full Jacobian at S=delta=0."""
    if method == "CSPS":
        return np.asarray(
            [[1.0 - 2.0 * tau * tau * ell, tau * r],
             [-2.0 * r * tau * ell, r * r]],
            dtype=float,
        )
    if method == "CSPS-NS":
        return np.asarray(
            [[1.0 - 2.0 * tau * tau * ell, tau * r],
             [-2.0 * tau * ell, r * r]],
            dtype=float,
        )
    raise ValueError(f"unknown method: {method}")


def s_zero_modal_reduction_error(model: LocalModel, tau: float, method: str) -> float:
    """Compare the complete S=0 spectral radius with the modal corollary."""
    if np.linalg.norm(model.S, ord="fro") > 1.0e-12:
        return math.nan
    if abs(model.delta) > 1.0e-15 or abs(model.u_star_norm) > 1.0e-15:
        return math.nan
    full_rho = spectral_radius(full_identified_matrix(model, tau, method))
    r = half_damping(model, tau)
    modal_rho = max(
        spectral_radius(modal_matrix_s_zero(float(ell), tau, r, method))
        for ell in np.linalg.eigvalsh(model.G)
    )
    return float(abs(full_rho - modal_rho))


def tangent_matrix_general(
    model: LocalModel, tau: float, method: str
) -> Tuple[np.ndarray, float, float, float, np.ndarray]:
    """Return the complete general tangent matrix and auxiliary quantities."""
    if method not in METHODS:
        raise ValueError(f"unknown method: {method}")
    G, S = model.G, model.S
    dimension = G.shape[0]
    identity = np.eye(dimension)
    r = half_damping(model, tau)
    alpha, eta = effective_drift(model, tau)
    proximal_sensitivity = identity + 2.0 * eta * S
    if np.min(np.linalg.eigvalsh(proximal_sensitivity)) <= 0.0:
        raise ValueError(
            f"I+2*eta*S is not positive definite for {model.name}, tau={tau}"
        )
    B = np.linalg.inv(proximal_sensitivity)
    top_left = B @ (identity - 2.0 * eta * G)
    top_right = alpha * r * B
    if method == "CSPS":
        bottom_left = -2.0 * r * tau * B @ (G + S)
        bottom_right = r * r * B
    else:
        bottom_left = -2.0 * tau * B @ (G + S)
        bottom_right = B @ (
            r * r * identity - 2.0 * eta * r * (1.0 - r) * S
        )
    tangent = np.block(
        [[top_left, top_right], [bottom_left, bottom_right]]
    )
    return tangent, r, alpha, eta, B


def full_identified_matrix(model: LocalModel, tau: float, method: str) -> np.ndarray:
    tangent, r, _, _, _ = tangent_matrix_general(model, tau, method)
    if model.normal_dimension <= 0:
        return tangent
    normal_factor = 0.0 if method == "CSPS" else r * (r - 1.0)
    return block_diag(
        tangent, normal_factor * np.eye(model.normal_dimension, dtype=float)
    )


def disturbance_channel(
    model: LocalModel, tau: float, method: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (M, B_d, C) for gradient error -> tangential KKT residual.

    The disturbance is additive in the evaluated smooth gradient.  The output
    is the first-order tangential residual (G+S)x.  Normal state coordinates,
    when present, are included in M and receive zero input/output blocks.
    """
    tangent, r, _, eta, B = tangent_matrix_general(model, tau, method)
    force_factor = r if method == "CSPS" else 1.0
    B_tangent = np.vstack((-2.0 * eta * B, -2.0 * force_factor * tau * B))
    C_tangent = np.hstack((model.G + model.S, np.zeros_like(model.G)))
    if model.normal_dimension <= 0:
        return tangent, B_tangent, C_tangent
    M = full_identified_matrix(model, tau, method)
    B_full = np.vstack(
        (B_tangent, np.zeros((model.normal_dimension, model.G.shape[0])))
    )
    C_full = np.hstack(
        (C_tangent, np.zeros((model.G.shape[0], model.normal_dimension)))
    )
    return M, B_full, C_full


def exact_lyapunov_check(matrix: np.ndarray) -> Dict[str, float | str]:
    """Verify the exact discrete Lyapunov implication for a fixed matrix."""
    rho = spectral_radius(matrix)
    if rho >= 1.0:
        return {
            "status": "unstable_linearization",
            "theta": math.nan,
            "min_eig_P": math.nan,
            "max_eig_residual": math.nan,
        }
    theta = 0.5 * (1.0 + rho)
    scaled = matrix / theta
    rhs = np.eye(matrix.shape[0]) / (theta * theta)
    P = solve_discrete_lyapunov(scaled.T, rhs)
    P = 0.5 * (P + P.T)
    residual = matrix.T @ P @ matrix - theta * theta * P
    residual = 0.5 * (residual + residual.T)
    min_p = float(np.min(np.linalg.eigvalsh(P)))
    max_residual = float(np.max(np.linalg.eigvalsh(residual)))
    return {
        "status": "verified" if min_p > 0.0 and max_residual < 0.0 else "failed",
        "theta": theta,
        "min_eig_P": min_p,
        "max_eig_residual": max_residual,
    }


def _largest_singular_value_at_frequency(
    M: np.ndarray, B_d: np.ndarray, C: np.ndarray, omega: float
) -> float:
    z = complex(math.cos(omega), math.sin(omega))
    transfer = C @ np.linalg.solve(z * np.eye(M.shape[0]) - M, B_d)
    return float(np.linalg.svd(transfer, compute_uv=False)[0])


def exact_frequency_gain(
    M: np.ndarray,
    B_d: np.ndarray,
    C: np.ndarray,
    grid_size: int = 8193,
) -> Tuple[float, float, float, float]:
    """Compute H-infinity gain by dense search plus local refinement.

    Eigenvalue arguments are added as refinement centers, which prevents the
    narrow high-condition-number resonances missed by a coarse uniform grid.
    The returned validation difference compares two independently initialized
    local refinements.  ``coarse_grid_underestimate`` separately records how
    much a plain uniform grid would have missed; it is a resolution diagnostic,
    not an error bar on the refined result.
    """
    if spectral_radius(M) >= 1.0:
        return math.inf, math.nan, math.nan, math.nan
    grid_size = max(int(grid_size), 1025)
    omega = np.linspace(0.0, math.pi, grid_size)
    values = np.asarray(
        [_largest_singular_value_at_frequency(M, B_d, C, w) for w in omega]
    )
    top_count = min(24, values.size)
    top_indices = np.argpartition(values, -top_count)[-top_count:]
    eigen_angles = [abs(float(np.angle(value))) for value in np.linalg.eigvals(M)]
    centers = list(omega[top_indices]) + eigen_angles + [0.0, math.pi]
    spacing = math.pi / (grid_size - 1)
    best_gain = float(values.max())
    best_omega = float(omega[int(np.argmax(values))])
    for center in centers:
        lower = max(0.0, center - 6.0 * spacing)
        upper = min(math.pi, center + 6.0 * spacing)
        if upper <= lower:
            continue
        result = minimize_scalar(
            lambda w: -_largest_singular_value_at_frequency(M, B_d, C, w),
            bounds=(lower, upper),
            method="bounded",
            options={"xatol": 1.0e-13, "maxiter": 300},
        )
        candidate = float(-result.fun)
        if candidate > best_gain:
            best_gain = candidate
            best_omega = float(result.x)

    coarse_grid_underestimate = max(
        0.0, (best_gain - float(values.max())) / max(best_gain, 1.0)
    )

    # Independent validation: resample a narrow neighborhood of the candidate
    # peak, initialize from its best point, and refine only that local bracket.
    validation_half_width = max(10.0 * spacing, 1.0e-8)
    validation_grid = np.linspace(
        max(0.0, best_omega - validation_half_width),
        min(math.pi, best_omega + validation_half_width),
        4097,
    )
    validation_values = np.asarray(
        [
            _largest_singular_value_at_frequency(M, B_d, C, w)
            for w in validation_grid
        ]
    )
    validation_index = int(np.argmax(validation_values))
    left = float(validation_grid[max(0, validation_index - 2)])
    right = float(validation_grid[min(validation_grid.size - 1, validation_index + 2)])
    validation_result = minimize_scalar(
        lambda w: -_largest_singular_value_at_frequency(M, B_d, C, w),
        bounds=(left, right),
        method="bounded",
        options={"xatol": 1.0e-14, "maxiter": 400},
    )
    validation_gain = float(-validation_result.fun)
    validation_relative_difference = abs(validation_gain - best_gain) / max(
        best_gain, 1.0
    )
    if validation_gain > best_gain:
        best_gain = validation_gain
        best_omega = float(validation_result.x)
    return (
        best_gain,
        best_omega,
        validation_relative_difference,
        coarse_grid_underestimate,
    )


def connected_stability_limit(
    models: Sequence[LocalModel],
    method: str,
    tau_scan_max: float,
    scan_points: int = 2400,
) -> Tuple[float, float, str]:
    """Largest stable tau in the component connected to small positive tau."""

    def family_radius(tau: float) -> float:
        return max(
            spectral_radius(full_identified_matrix(model, tau, method))
            for model in models
        )

    maximum = float(tau_scan_max)
    for _ in range(6):
        grid = np.linspace(1.0e-5, maximum, scan_points)
        radii = np.asarray([family_radius(tau) for tau in grid])
        stable = radii < 1.0
        stable_indices = np.flatnonzero(stable)
        if stable_indices.size == 0:
            return math.nan, math.nan, "no_stable_grid_point"
        start = int(stable_indices[0])
        crossing = None
        for index in range(start + 1, grid.size):
            if stable[index - 1] and not stable[index]:
                crossing = index
                break
        if crossing is not None:
            left, right = float(grid[crossing - 1]), float(grid[crossing])
            root = brentq(lambda tau: family_radius(tau) - 1.0, left, right)
            return float(root), family_radius(float(root)), "root_found"
        maximum *= 2.0
    return math.inf, family_radius(maximum), "stable_beyond_scan"


def _group_models(
    models: Iterable[LocalModel],
) -> Dict[Tuple[str, str, float], List[LocalModel]]:
    grouped: Dict[Tuple[str, str, float], List[LocalModel]] = {}
    for model in models:
        grouped.setdefault((model.case_type, model.family, model.kappa), []).append(model)
    return grouped


def _write_csv(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return value


def write_latex_table(path, rows):
    """Export Table 1 directly from the computed finite-family results."""
    def is_polyhedral(name):
        return "poly" in name.lower() or any("S=0" in str(r.get("case_type", "")).replace(" ", "") for r in rows if str(r["family"]) == name)
    families = sorted({str(r["family"]) for r in rows}, key=lambda name: (not is_polyhedral(name), name))
    lines = [r"\begin{table}[htbp]", r"\centering\small",
             r"\caption{两类有限局部模型族上的最坏谱半径与扰动增益}",
             r"\label{tab:word-1}",
             r"\begin{tabularx}{\linewidth}{@{}>{\raggedright\arraybackslash}Xclrr@{}}", r"\toprule",
             r"情形 & $\kappa$ & 方法 & $\varrho_{\mathrm{wc}}$ & $\Gamma_{\mathrm{wc}}$ \\",
             r"\midrule"]
    for family_index, family in enumerate(families):
        subset = sorted([r for r in rows if str(r["family"]) == family],
                        key=lambda r: (float(r["kappa"]), METHODS.index(str(r["method"]))))
        if family_index:
            lines.append(r"\addlinespace")
        for index, row in enumerate(subset):
            case_type = str(row.get("case_type", ""))
            polyhedral = "poly" in family.lower() or "S=0" in case_type.replace(" ", "")
            label = (r"多面体：$S=0$" if polyhedral else r"非对易：$S\ne0$，$GS\ne SG$") if index == 0 else ""
            exponent = int(round(math.log10(float(row["kappa"]))))
            kappa_text = f"10^{{{exponent}}}" if math.isclose(float(row["kappa"]), 10.0**exponent) else f"{float(row['kappa']):g}"
            method = METHOD_LABELS.get(str(row["method"]), str(row["method"]))
            rho, gain = float(row["rho_wc"]), float(row["Gamma_wc"])
            if not (math.isfinite(rho) and math.isfinite(gain)):
                raise ValueError("A finite paper table requires finite computed rho and gain values")
            lines.append(f"{label} & ${kappa_text}$ & {method} & {rho:.6f} & {gain:.4f} " + r"\\")
    lines += [r"\bottomrule", r"\end{tabularx}", r"\end{table}"]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_markdown_report(
    path: Path,
    summary_rows: Sequence[Dict[str, Any]],
    comparison_rows: Sequence[Dict[str, Any]],
    audit_rows: Sequence[Dict[str, Any]],
    config_source: str,
    frequency_grid: int,
) -> None:
    lines = [
        "# 第6.4节：完整局部 Jacobian 的有限族数值实例化",
        "",
        "本表同时计算 $S=0$ 退化情形和 $S\\neq0,GS\\neq SG$ 的完整非对易情形。",
        "$S=0$ 行自动核对完整 Jacobian 与二维模态推论的一致性；一般情形中的 $S$ 均为",
        "半正定矩阵，并报告归一化非对易度。",
        "",
        f"配置来源：`{config_source}`；频率初始网格点数：{frequency_grid}。",
        "扰动输出严格采用定理中的 $e_k=(G+S)x_k$，因此传递矩阵没有直接项 $D$。",
        "",
        "## 表1：完整 Jacobian 数值指标",
        "",
        "| 局部情形 | $\\kappa$ | 模型数 | 方法 | $\\rho_{\\rm wc}(\\tau_{\\rm ref})$ | $\\tau_{\\max}$ | $\\Gamma_{\\rm wc}$ | $\\chi_{\\max}$ |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for row in summary_rows:
        lines.append(
            "| {case_type} | {kappa:.0e} | {model_count:d} | {method} | {rho_wc:.10f} | {tau_max:.10f} | {Gamma_wc:.10g} | {normalized_commutator_max:.4e} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## 配对比较",
            "",
            "| 局部情形 | $\\kappa$ | $\\tau_{\\max}^{C}/\\tau_{\\max}^{NS}$ | $(\\rho_{NS}-\\rho_C)/\\rho_{NS}$ | $\\Gamma_{NS}/\\Gamma_C$ | 数据驱动结论 |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in comparison_rows:
        lines.append(
            "| {case_type} | {kappa:.0e} | {tau_max_ratio_C_over_NS:.6f} | {rho_relative_reduction_C:.2%} | {gain_ratio_NS_over_C:.6f} | {conclusion} |".format(
                **row
            )
        )
    lines.extend(
        [
            "",
            "## 模型合法性审计",
            "",
            "| 模型 | 情形 | $\\operatorname{{cond}}(G)$ | $\\lambda_{\\min}(S)$ | $\\|S\\|_F$ | $\\chi(G,S)$ | $\\|B-I\\|_2$ | $S=0$ 模态误差上界 |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in audit_rows:
        modal_error = row.get("modal_reduction_error_max", math.nan)
        modal_text = "—" if not math.isfinite(float(modal_error)) else f"{float(modal_error):.3e}"
        lines.append(
            f"| {row['model']} | {row['case_type']} | {row['actual_kappa']:.6g} | "
            f"{row['lambda_min_S']:.3e} | {row['S_frobenius_norm']:.3e} | "
            f"{row['normalized_commutator']:.3e} | "
            f"{row['proximal_jacobian_deviation']:.2%} | {modal_text} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "- 每个单独模型的谱半径和频域增益是其固定局部线性系统的直接数值量；不含 IQC 保守性。",
            "- $\\tau_{\\max}$ 是从小正步长稳定分支出发遇到的首次 Schur 失稳点，而不是扫描中的最后稳定点。",
            "- $\\rho_{\\rm wc}$ 和 $\\Gamma_{\\rm wc}$ 是所声明有限模型族上的最大值；",
            "  $\\tau_{\\max}$ 是该模型族稳定步长上界的最小值。它们不是只凭 $[\\mu,L]$ 端点推出的万能界。",
            "- $S=0$ 是一般 Jacobian 的退化一致性检查；$S\\neq0$ 表是一般非对易模型的有限族数值实例，而非普遍性证明。",
            "- 两个 $S\\neq0$ 子族在参考步长下分别满足 $\\|B-I\\|_2\\approx13.2\\%$ 和 $18.9\\%$；该尺度对所有条件数统一固定。",
            "- 自动文字结论采用预声明实际差异阈值：步长比和增益比为1%，谱半径相对差为0.1%；低于阈值记为持平。",
            "- 当实际问题的活动流形被识别后，应把识别支撑上的 $G,S,u^\\star$ 导出并替换示例配置，",
            "  才能把这些数值解释为该实际问题的局部证书。",
            "- 若某一模型上三项不等式并不同时有利于 CSPS，程序会原样报告；代码没有预置优势判断。",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(config_path: Optional[Path], out_dir: Path, frequency_grid: int) -> None:
    models, raw_config, config_source = load_models(config_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "section_4_8_model_config.json").write_text(
        json.dumps(_json_safe(raw_config), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    per_model_rows: List[Dict[str, Any]] = []
    detail: List[Dict[str, Any]] = []
    audit_rows: List[Dict[str, Any]] = []

    for model in models:
        audit = structural_audit(model)
        modal_errors: List[float] = []
        for method in METHODS:
            M, B_d, C = disturbance_channel(model, model.tau_ref, method)
            rho = spectral_radius(M)
            modal_error = s_zero_modal_reduction_error(model, model.tau_ref, method)
            if math.isfinite(modal_error):
                modal_errors.append(modal_error)
            (
                gain,
                omega,
                gain_validation_relative_difference,
                coarse_grid_underestimate,
            ) = exact_frequency_gain(
                M, B_d, C, grid_size=frequency_grid
            )
            lyapunov = exact_lyapunov_check(M)
            row = {
                "family": model.family,
                "case_type": model.case_type,
                "model": model.name,
                "kappa": model.kappa,
                "method": method,
                "tangent_dimension": model.G.shape[0],
                "normal_dimension": model.normal_dimension,
                "delta": model.delta,
                "u_star_norm": model.u_star_norm,
                "tau_ref": model.tau_ref,
                "r_ref": half_damping(model, model.tau_ref),
                "alpha_ref": effective_drift(model, model.tau_ref)[0],
                "alpha_over_tau_ref": (
                    effective_drift(model, model.tau_ref)[0] / model.tau_ref
                ),
                "modal_reduction_error": modal_error,
                **audit,
                "rho_local": rho,
                "Gamma_local": gain,
                "omega_at_Gamma": omega,
                "gain_validation_relative_difference": gain_validation_relative_difference,
                "coarse_grid_underestimate": coarse_grid_underestimate,
                "lyapunov_status": lyapunov["status"],
                "lyapunov_theta": lyapunov["theta"],
                "lyapunov_min_eig_P": lyapunov["min_eig_P"],
                "lyapunov_max_eig_residual": lyapunov["max_eig_residual"],
            }
            per_model_rows.append(row)
            detail.append({**row, "G": model.G, "S": model.S})
        modal_error_max = max(modal_errors) if modal_errors else math.nan
        if model.case_type == "S=0" and (
            not math.isfinite(modal_error_max) or modal_error_max > 1.0e-10
        ):
            raise RuntimeError(
                f"S=0 modal reduction failed for {model.name}: {modal_error_max}"
            )
        audit_rows.append(
            {
                "model": model.name,
                "family": model.family,
                "case_type": model.case_type,
                "modal_reduction_error_max": modal_error_max,
                **audit,
            }
        )

    grouped = _group_models(models)
    tau_scan_max = float(raw_config.get("analysis", {}).get("tau_scan_max", 3.0))
    summary_rows: List[Dict[str, Any]] = []
    for (case_type, family, kappa), group in sorted(
        grouped.items(), key=lambda item: item[0]
    ):
        tau_refs = {round(model.tau_ref, 15) for model in group}
        if len(tau_refs) != 1:
            raise ValueError(
                f"all models in family={family}, kappa={kappa} must share tau_ref"
            )
        for method in METHODS:
            relevant = [
                row
                for row in per_model_rows
                if row["case_type"] == case_type
                and row["family"] == family
                and float(row["kappa"]) == float(kappa)
                and row["method"] == method
            ]
            rho_row = max(relevant, key=lambda row: float(row["rho_local"]))
            gain_row = max(relevant, key=lambda row: float(row["Gamma_local"]))
            tau_max, rho_at_boundary, tau_status = connected_stability_limit(
                group, method, tau_scan_max=tau_scan_max
            )
            summary_rows.append(
                {
                    "case_type": case_type,
                    "family": family,
                    "kappa": float(kappa),
                    "method": method,
                    "model_count": len(group),
                    "tau_ref": group[0].tau_ref,
                    "rho_wc": float(rho_row["rho_local"]),
                    "rho_wc_model": rho_row["model"],
                    "tau_max": tau_max,
                    "rho_at_tau_max": rho_at_boundary,
                    "tau_max_status": tau_status,
                    "Gamma_wc": float(gain_row["Gamma_local"]),
                    "Gamma_wc_model": gain_row["model"],
                    "omega_at_Gamma_wc": float(gain_row["omega_at_Gamma"]),
                    "gain_validation_relative_difference": float(
                        gain_row["gain_validation_relative_difference"]
                    ),
                    "coarse_grid_underestimate": float(
                        gain_row["coarse_grid_underestimate"]
                    ),
                    "normalized_commutator_max": max(
                        float(structural_audit(model)["normalized_commutator"])
                        for model in group
                    ),
                }
            )

    comparison_rows: List[Dict[str, Any]] = []
    comparison_keys = sorted(
        {(row["case_type"], row["family"], float(row["kappa"])) for row in summary_rows}
    )
    for case_type, family, kappa in comparison_keys:
        by_method = {
            row["method"]: row
            for row in summary_rows
            if row["case_type"] == case_type
            and row["family"] == family
            and float(row["kappa"]) == kappa
        }
        c_row, ns_row = by_method["CSPS"], by_method["CSPS-NS"]
        tau_ratio = float(c_row["tau_max"] / ns_row["tau_max"])
        rho_reduction = float(
            (ns_row["rho_wc"] - c_row["rho_wc"]) / max(ns_row["rho_wc"], 1.0e-300)
        )
        gain_ratio = float(ns_row["Gamma_wc"] / max(c_row["Gamma_wc"], 1.0e-300))
        favorable: List[str] = []
        unfavorable: List[str] = []
        # Avoid turning floating-point or practically negligible differences
        # into qualitative superiority claims.  Thresholds are predeclared:
        # 1% for ratios and 0.1% for the relative spectral-radius reduction.
        for label, value, practical_tolerance in (
            ("稳定步长", tau_ratio - 1.0, 1.0e-2),
            ("谱半径", rho_reduction, 1.0e-3),
            ("扰动增益", gain_ratio - 1.0, 1.0e-2),
        ):
            if value > practical_tolerance:
                favorable.append(label)
            elif value < -practical_tolerance:
                unfavorable.append(label)
        if favorable and not unfavorable:
            conclusion = "CSPS在" + "、".join(favorable) + "上占优"
        elif unfavorable and not favorable:
            conclusion = "CSPS-NS在" + "、".join(unfavorable) + "上占优"
        elif favorable or unfavorable:
            conclusion = (
                "指标混合：CSPS有利=" + ("、".join(favorable) or "无")
                + "；CSPS-NS有利=" + ("、".join(unfavorable) or "无")
            )
        else:
            conclusion = "三项指标在数值容差内持平"
        comparison_rows.append(
            {
                "case_type": case_type,
                "family": family,
                "kappa": kappa,
                "tau_max_ratio_C_over_NS": tau_ratio,
                "rho_relative_reduction_C": rho_reduction,
                "gain_ratio_NS_over_C": gain_ratio,
                "conclusion": conclusion,
            }
        )

    alignment_issues: List[str] = []
    for row in per_model_rows:
        if float(row["rho_local"]) >= 1.0:
            alignment_issues.append(
                f"reference step is unstable for {row['model']}/{row['method']}"
            )
        if row["lyapunov_status"] != "verified":
            alignment_issues.append(
                f"Lyapunov verification failed for {row['model']}/{row['method']}"
            )
        if float(row["gain_validation_relative_difference"]) > 1.0e-8:
            alignment_issues.append(
                f"frequency refinement validation failed for {row['model']}/{row['method']}"
            )
    for row in summary_rows:
        if row["tau_max_status"] != "root_found":
            alignment_issues.append(
                f"first stability boundary unresolved for {row['case_type']}, "
                f"kappa={row['kappa']:g}, {row['method']}"
            )
    if config_path is None:
        curved_deviations = [
            float(row["proximal_jacobian_deviation"])
            for row in audit_rows
            if row["case_type"] == "S!=0, GS!=SG"
        ]
        if not curved_deviations or min(curved_deviations) < 0.13 or max(curved_deviations) > 0.19:
            alignment_issues.append(
                "built-in S!=0 proximal-Jacobian impact is outside the declared 13%-19% range"
            )
    if alignment_issues:
        raise RuntimeError("Section 4.8 alignment audit failed: " + "; ".join(alignment_issues))

    alignment_audit = {
        "passed": True,
        "checks": {
            "declared_kappa_equals_condition_G": True,
            "G_positive_definite": True,
            "S_positive_semidefinite": True,
            "noncommuting_models_have_positive_commutator": True,
            "I_plus_2_eta_S_positive_definite": True,
            "S_zero_reduces_to_modal_corollary": True,
            "tau_max_is_first_connected_stability_loss": True,
            "H_infinity_output_matches_theorem_and_has_D_zero": True,
            "frequency_peak_refinement_validated": True,
            "reference_step_is_Schur_stable": True,
            "fixed_matrix_Lyapunov_certificate_verified": True,
            "built_in_curved_proximal_Jacobian_impact_between_13_and_19_percent": (
                config_path is None
            ),
        },
        "claim_scope": (
            "exact numerical metrics for the declared finite family; "
            "not a universal ordering over all admissible G and S"
        ),
    }

    _write_csv(out_dir / "section_4_8_per_model_metrics.csv", per_model_rows)
    _write_csv(out_dir / "section_4_8_table.csv", summary_rows)
    _write_csv(out_dir / "section_4_8_comparison.csv", comparison_rows)
    _write_csv(out_dir / "section_4_8_model_audit.csv", audit_rows)
    payload = {
        "methodology": {
            "rho_wc": "maximum exact spectral radius over each declared finite model family",
            "tau_max": "first Schur-stability boundary connected to the small-positive-stepsize branch",
            "Gamma_wc": "maximum discrete-time H-infinity norm from gradient error to tangential KKT residual",
            "direct_feedthrough_D": 0,
            "disturbance_output": "e=(G+S)x",
            "uses_iqc_or_lmi": False,
            "frequency_grid": frequency_grid,
        },
        "config": raw_config,
        "per_model": detail,
        "summary": summary_rows,
        "comparison": comparison_rows,
        "model_audit": audit_rows,
        "alignment_audit": alignment_audit,
    }
    (out_dir / "general_structure_analysis.json").write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_latex_table(out_dir / "assets" / "table-01.tex", summary_rows)
    write_markdown_report(
        out_dir / "section_4_8_table.md",
        summary_rows,
        comparison_rows,
        audit_rows,
        config_source,
        frequency_grid,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "optional JSON defining local models; omitted uses the self-contained "
            "Section 4.8 S=0 and S!=0 finite family"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results_local_structure_paper"),
    )
    parser.add_argument("--frequency-grid", type=int, default=8193)
    parser.add_argument("--replot-from", type=Path, metavar="RESULT_DIR", help="export the paper table from an existing section_4_8_table.csv")
    args = parser.parse_args()
    if args.replot_from is not None:
        with (args.replot_from / "section_4_8_table.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        write_latex_table(args.out_dir / "assets" / "table-01.tex", rows)
        print("[table]", args.out_dir / "assets" / "table-01.tex")
        return
    config_path = None if args.config is None else args.config.resolve()
    run(config_path, args.out_dir.resolve(), args.frequency_grid)


if __name__ == "__main__":
    main()
