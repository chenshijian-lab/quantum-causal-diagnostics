#!/usr/bin/env python3
"""
Monte-Carlo simulator for the targeted HS-tomography protocol.

This script generates all figures and CSV files used by the manuscript:
  - figs/witness_plane.(pdf|png)
  - figs/p_estimate.(pdf|png)
  - figs/p_estimate_rmse.(pdf|png)
  - figs/power_curve.(pdf|png)
  - figs/test_calibration.(pdf|png)
  - data/results_baseline.csv
  - data/results_noisy.csv

Model:
  Trial-by-trial *classical* mixture between
    (1) Common cause: Werner-like two-qubit state on A^I B^I with visibility nu.
    (2) Direct cause: depolarizing (unital) channel A^O -> B^I with visibility eta
        (optionally rotated). We also allow a nonunital offset t in the Bloch picture;
        the transfer estimator uses a difference that cancels this offset.

Noise options for robustness:
  - measurement-axis misalignment (random fixed SO(3) rotation)
  - SPAM modeled as independent bit flips on measurement outcomes and preparation labels
  - unequal shot allocation per setting (Poisson)

Run:
  python code/simulate.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.stats import chi2


# -------------------------
# Utilities
# -------------------------

def rodrigues_rotation(axis: np.ndarray, angle: float) -> np.ndarray:
    """3×3 proper rotation matrix from axis-angle (Rodrigues' formula)."""
    axis = np.asarray(axis, dtype=float)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], dtype=float)
    I = np.eye(3)
    R = I * np.cos(angle) + (1 - np.cos(angle)) * np.outer(axis, axis) + np.sin(angle) * K
    return R


def pm_sum_from_mean(mu: np.ndarray, N: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Sample sums of ±1 variables with mean mu and shot count N (elementwise).

    If X∈{±1} and E[X]=mu, then P(X=+1)=(1+mu)/2.
    For each entry, we draw K ~ Binomial(N, (1+mu)/2) and return S = 2K - N.
    """
    mu = np.asarray(mu, dtype=float)
    N = np.asarray(N, dtype=int)
    q = (1.0 + mu) / 2.0
    q = np.clip(q, 0.0, 1.0)
    k = rng.binomial(N, q)  # elementwise if N and q are arrays
    return 2 * k - N


def unbiased_square_from_sum(sum_x: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Unbiased estimator of μ^2 for μ=E[X] where X∈{±1} i.i.d., elementwise.

    Given sum_x = Σ X_n, E[(sum_x)^2] = N + N(N-1) μ^2, so:
      μ^2_hat_unbias = ((sum_x)^2 - N) / (N(N-1)).

    Requires N>=2.
    """
    sum_x = sum_x.astype(float)
    N = N.astype(float)
    return (sum_x**2 - N) / (N * (N - 1.0))


def clip_nonneg(x: np.ndarray) -> np.ndarray:
    return np.maximum(x, 0.0)


# -------------------------
# Core simulator
# -------------------------

class NoiseParams:
    def __init__(
        self,
        eps_meas_A: float = 0.0,
        eps_meas_B: float = 0.0,
        eps_prep: float = 0.0,
        misalign: bool = False,
        nonunital_offset: np.ndarray | None = None,
        unequal_shots: bool = False,
    ):
        self.eps_meas_A = float(eps_meas_A)
        self.eps_meas_B = float(eps_meas_B)
        self.eps_prep = float(eps_prep)
        self.misalign = bool(misalign)
        self.nonunital_offset = None if nonunital_offset is None else np.asarray(nonunital_offset, dtype=float).reshape(3)
        self.unequal_shots = bool(unequal_shots)


def simulate_protocol(
    *,
    p_grid: np.ndarray,
    R: int,
    N0: int,
    eta: float,
    nu: float,
    rng: np.random.Generator,
    noise: NoiseParams,
) -> pd.DataFrame:
    """Simulate the full protocol over p_grid with R Monte-Carlo replicates per p.

    Returns a replicate-level DataFrame with:
      p, rep,
      W_dir, W_cc, p_hat,
      W_dir_unbias, W_cc_unbias, p_hat_unbias,
      Q_dir, pval_dir  (chi-square direct-cause test statistic and p-value).
    """
    p_grid = np.asarray(p_grid, dtype=float)

    # --- Define underlying (ideal) Bloch matrices for the two mechanisms ---
    # Common cause (Werner) correlation matrix: S = -nu * I_3 (up to local rotations)
    S_base = -nu * np.eye(3)

    # Direct cause (depolarizing around a unitary): T = eta * R_T
    T_base = eta * np.eye(3)

    # Optional misalignment as a fixed random rotation of the basis.
    if noise.misalign:
        axis_T = rng.normal(size=3)
        axis_S = rng.normal(size=3)
        R_T = rodrigues_rotation(axis_T, angle=float(rng.uniform(0, 2 * np.pi)))
        R_S = rodrigues_rotation(axis_S, angle=float(rng.uniform(0, 2 * np.pi)))
    else:
        R_T = np.eye(3)
        R_S = np.eye(3)

    T_dir = T_base @ R_T
    S_cc = S_base @ R_S

    # SPAM scaling factors (simple bit-flip model)
    g_ab = (1 - 2 * noise.eps_meas_A) * (1 - 2 * noise.eps_meas_B)  # correlation a*b
    g_b = (1 - 2 * noise.eps_meas_B)  # Bob single-outcome mean
    g_prep = (1 - 2 * noise.eps_prep)  # Alice prepared eigenvalue label

    # Effective norms appearing in the p-estimator (assuming calibration absorbs SPAM)
    normS2_eff = float(np.sum((g_ab * S_cc) ** 2))
    normT2_eff = float(np.sum((g_b * g_prep * T_dir) ** 2))

    # Nonunital offset t (Bloch vector) for direct cause; cancels in difference
    if noise.nonunital_offset is None:
        t_vec = np.zeros(3)
    else:
        t_vec = noise.nonunital_offset

    # Convenience shapes
    S_flat = (g_ab * S_cc).reshape(-1)  # length 9

    # Precompute transfer means (without mixture factor p and without sign s)
    # mu_B(i,s,j) = p * g_b * ( s * g_prep * T_dir[j,i] + t_j )
    # We'll generate per p later.
    T_core = g_b * g_prep * T_dir  # 3x3
    t_core = g_b * t_vec  # length 3

    rows: list[dict] = []

    for p in p_grid:
        # -----------------------------------------
        # (A) Correlation experiment: estimate S
        # -----------------------------------------
        mu_S = (1.0 - p) * S_flat  # length 9

        if noise.unequal_shots:
            N_S = rng.poisson(N0, size=(R, 9))
            N_S = np.maximum(N_S, 2)  # need N>=2 for unbiased estimator
        else:
            N_S = np.full((R, 9), N0, dtype=int)

        sums_S = pm_sum_from_mean(mu_S, N_S, rng=rng)  # shape (R,9)
        Shat = sums_S / N_S

        Wcc = np.sum(Shat ** 2, axis=1)
        Wcc_unb = np.sum(unbiased_square_from_sum(sums_S, N_S), axis=1)

        # -----------------------------------------
        # (B) Transfer experiment: estimate T
        # -----------------------------------------
        # Means for each (i,s,j); shape (3,2,3).
        # Under the mixture model, the direct-cause component contributes with weight p.
        # We allow a nonunital Bloch offset t_core (translation at maximally mixed input),
        # which cancels in the + / - difference used to estimate T.
        mu_B = np.zeros((3, 2, 3), dtype=float)
        for i in range(3):
            for s_idx, s in enumerate([+1, -1]):
                mu_B[i, s_idx, :] = p * (s * T_core[:, i] + t_core)

        if noise.unequal_shots:
            N_T = rng.poisson(N0, size=(R, 3, 2, 3))
            N_T = np.maximum(N_T, 2)
        else:
            N_T = np.full((R, 3, 2, 3), N0, dtype=int)

        # Sample sums for each (rep,i,s,j)
        mu_B_broadcast = np.broadcast_to(mu_B, (R, 3, 2, 3))
        sums_B = pm_sum_from_mean(mu_B_broadcast, N_T, rng=rng)
        m = sums_B / N_T  # empirical means

        m_plus = m[:, :, 0, :]   # (R,3,3) indexed by (i,j)
        m_minus = m[:, :, 1, :]  # (R,3,3)

        # Difference and transfer estimate
        d_ij = (m_plus - m_minus)  # (R,3,3) (i,j)
        That_ij = d_ij / 2.0
        That = np.transpose(That_ij, (0, 2, 1))  # (R,3,3) (j,i)

        Wdir = np.sum(That ** 2, axis=(1, 2))

        # Unbiased estimator for each T_{ji}^2
        sums_plus = sums_B[:, :, 0, :]   # (R,3,3)
        sums_minus = sums_B[:, :, 1, :]  # (R,3,3)
        N_plus = N_T[:, :, 0, :]
        N_minus = N_T[:, :, 1, :]

        m2p_unb = unbiased_square_from_sum(sums_plus, N_plus)
        m2m_unb = unbiased_square_from_sum(sums_minus, N_minus)
        d2_unb = m2p_unb + m2m_unb - 2.0 * (m_plus * m_minus)  # unbiased for (μ+ - μ-)^2
        T2_unb_ij = d2_unb / 4.0
        T2_unb = np.transpose(T2_unb_ij, (0, 2, 1))
        Wdir_unb = np.sum(T2_unb, axis=(1, 2))

        # -----------------------------------------
        # p estimators
        # -----------------------------------------
        alpha = np.sqrt(clip_nonneg(Wdir) / normT2_eff)
        beta = np.sqrt(clip_nonneg(Wcc) / normS2_eff)
        phat = alpha / (alpha + beta + 1e-12)

        alpha_u = np.sqrt(clip_nonneg(Wdir_unb) / normT2_eff)
        beta_u = np.sqrt(clip_nonneg(Wcc_unb) / normS2_eff)
        phat_unb = alpha_u / (alpha_u + beta_u + 1e-12)

        # -----------------------------------------
        # Chi-square direct-cause test
        # -----------------------------------------
        # Statistic uses d_ji (i,j) and var(d)=1/N+ + 1/N-
        var_d = (1.0 / N_plus) + (1.0 / N_minus)  # (R,3,3)
        Q_dir = np.sum((d_ij ** 2) / var_d, axis=(1, 2))
        pval_dir = chi2.sf(Q_dir, df=9)

        for r_idx in range(R):
            rows.append(
                {
                    "p": float(p),
                    "rep": int(r_idx),
                    "W_dir": float(Wdir[r_idx]),
                    "W_cc": float(Wcc[r_idx]),
                    "p_hat": float(phat[r_idx]),
                    "W_dir_unbias": float(Wdir_unb[r_idx]),
                    "W_cc_unbias": float(Wcc_unb[r_idx]),
                    "p_hat_unbias": float(phat_unb[r_idx]),
                    "Q_dir": float(Q_dir[r_idx]),
                    "pval_dir": float(pval_dir[r_idx]),
                }
            )

    return pd.DataFrame(rows)


def rmse_vs_truth(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Compute RMSE of df[col] against true df['p'] grouped by p."""
    out = (
        df.groupby("p")
        .apply(lambda g: pd.Series({f"rmse_{col}": float(np.sqrt(np.mean((g[col].to_numpy() - g["p"].iloc[0]) ** 2))) }))
        .reset_index()
    )
    return out


# -------------------------
# Main
# -------------------------

def main() -> None:
    SEED = 7
    rng = np.random.default_rng(SEED)

    root = Path(__file__).resolve().parents[1]
    (root / "data").mkdir(exist_ok=True)
    (root / "figs").mkdir(exist_ok=True)

    # -------------------------
    # Baseline simulation (idealized)
    # -------------------------
    p_grid = np.linspace(0.0, 1.0, 11)
    R = 200
    N0 = 1000
    eta = 0.90
    nu = 0.95

    baseline_noise = NoiseParams(
        eps_meas_A=0.0,
        eps_meas_B=0.0,
        eps_prep=0.0,
        misalign=False,
        nonunital_offset=np.array([0.0, 0.0, 0.0]),
        unequal_shots=False,
    )
    df_base = simulate_protocol(p_grid=p_grid, R=R, N0=N0, eta=eta, nu=nu, rng=rng, noise=baseline_noise)
    df_base.to_csv(root / "data" / "results_baseline.csv", index=False)

    # Summary statistics per p
    summary = (
        df_base.groupby("p")
        .agg(
            W_dir_mean=("W_dir", "mean"),
            W_dir_std=("W_dir", "std"),
            W_cc_mean=("W_cc", "mean"),
            W_cc_std=("W_cc", "std"),
            p_hat_mean=("p_hat", "mean"),
            p_hat_std=("p_hat", "std"),
            W_dir_unb_mean=("W_dir_unbias", "mean"),
            W_dir_unb_std=("W_dir_unbias", "std"),
            W_cc_unb_mean=("W_cc_unbias", "mean"),
            W_cc_unb_std=("W_cc_unbias", "std"),
            p_hat_unb_mean=("p_hat_unbias", "mean"),
            p_hat_unb_std=("p_hat_unbias", "std"),
        )
        .reset_index()
    )
    rmse_naive = rmse_vs_truth(df_base, "p_hat")
    rmse_unb = rmse_vs_truth(df_base, "p_hat_unbias")
    rmse = rmse_naive.merge(rmse_unb, on="p", how="inner")

    # Witness plane (bias-corrected)
    fig = plt.figure(figsize=(6.0, 4.5))
    plt.errorbar(
        summary["W_dir_unb_mean"],
        summary["W_cc_unb_mean"],
        xerr=summary["W_dir_unb_std"],
        yerr=summary["W_cc_unb_std"],
        fmt="o",
        capsize=3,
        label="MC mean ± std (bias-corrected)",
    )

    # theory curve for isotropic Werner + depolarizing: norms = 3*eta^2 and 3*nu^2
    normT2 = 3 * eta**2
    normS2 = 3 * nu**2
    p_dense = np.linspace(0, 1, 200)
    Wdir_th = (p_dense ** 2) * normT2
    Wcc_th = ((1 - p_dense) ** 2) * normS2
    plt.plot(Wdir_th, Wcc_th, label="theory")
    plt.xlabel(r"$\widehat{\mathcal{W}}_{\mathrm{dir}}$")
    plt.ylabel(r"$\widehat{\mathcal{W}}_{\mathrm{cc}}$")
    plt.legend(frameon=False)
    plt.tight_layout()
    figpath = root / "figs" / "witness_plane"
    fig.savefig(str(figpath) + ".pdf")
    fig.savefig(str(figpath) + ".png", dpi=200)
    plt.close(fig)

    # p estimation curve (naive vs bias-corrected)
    fig = plt.figure(figsize=(6.0, 4.5))
    plt.errorbar(
        summary["p"],
        summary["p_hat_mean"],
        yerr=summary["p_hat_std"],
        fmt="o-",
        capsize=3,
        label=r"$\widehat p$ (naive)",
    )
    plt.errorbar(
        summary["p"],
        summary["p_hat_unb_mean"],
        yerr=summary["p_hat_unb_std"],
        fmt="s-",
        capsize=3,
        label=r"$\widehat p$ (bias-corrected)",
    )
    plt.plot([0, 1], [0, 1], linestyle="--", label="ideal")
    plt.xlabel(r"true $p$")
    plt.ylabel(r"estimate")
    plt.ylim(-0.05, 1.05)
    plt.legend(frameon=False)
    plt.tight_layout()
    figpath = root / "figs" / "p_estimate"
    fig.savefig(str(figpath) + ".pdf")
    fig.savefig(str(figpath) + ".png", dpi=200)
    plt.close(fig)

    # RMSE comparison
    fig = plt.figure(figsize=(6.0, 4.5))
    plt.plot(rmse["p"], rmse["rmse_p_hat"], marker="o", label="RMSE (naive)")
    plt.plot(rmse["p"], rmse["rmse_p_hat_unbias"], marker="s", label="RMSE (bias-corrected)")
    plt.xlabel(r"true $p$")
    plt.ylabel("RMSE")
    plt.legend(frameon=False)
    plt.tight_layout()
    figpath = root / "figs" / "p_estimate_rmse"
    fig.savefig(str(figpath) + ".pdf")
    fig.savefig(str(figpath) + ".png", dpi=200)
    plt.close(fig)

    # -------------------------
    # Noisy simulation (robustness + hypothesis test)
    # -------------------------
    noisy_noise = NoiseParams(
        eps_meas_A=0.01,
        eps_meas_B=0.02,
        eps_prep=0.02,
        misalign=True,
        nonunital_offset=np.array([0.15, -0.05, 0.10]),
        unequal_shots=True,
    )

    p_grid_power = np.linspace(0.0, 1.0, 11)
    R_power = 400  # more reps for smoother power curve
    N0_power = 800
    df_noisy = simulate_protocol(p_grid=p_grid_power, R=R_power, N0=N0_power, eta=eta, nu=nu, rng=rng, noise=noisy_noise)
    df_noisy.to_csv(root / "data" / "results_noisy.csv", index=False)

    # Power of chi-square test at alpha=0.01
    alpha_sig = 0.01
    power = (
        df_noisy.groupby("p")
        .apply(lambda g: pd.Series({"power": float(np.mean(g["pval_dir"].to_numpy() < alpha_sig))}))
        .reset_index()
    )

    # RMSE scaling vs N0 in the same noisy model at p=0.5
    N_list = np.array([200, 400, 800, 1600, 3200], dtype=int)
    p_fixed = 0.5
    rmse_list = []
    for N0_tmp in N_list:
        df_tmp = simulate_protocol(
            p_grid=np.array([p_fixed]),
            R=300,
            N0=int(N0_tmp),
            eta=eta,
            nu=nu,
            rng=rng,
            noise=noisy_noise,
        )
        rmse_tmp = float(np.sqrt(np.mean((df_tmp["p_hat_unbias"].to_numpy() - p_fixed) ** 2)))
        rmse_list.append(rmse_tmp)
    rmse_list = np.array(rmse_list)

    # Combined figure: power curve + inset RMSE scaling
    fig = plt.figure(figsize=(6.0, 4.5))
    ax = plt.gca()
    ax.plot(power["p"], power["power"], marker="o")
    ax.set_xlabel(r"true $p$")
    ax.set_ylabel(r"power  (reject $H_0$ at $\alpha=0.01$)")
    ax.set_ylim(-0.05, 1.05)

    # inset
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes
    axins = inset_axes(ax, width="48%", height="48%", loc="lower right", borderpad=1.2)
    axins.plot(N_list, rmse_list, marker="s")
    axins.set_xscale("log")
    axins.set_yscale("log")
    axins.set_xlabel(r"$N$", fontsize=8)
    axins.set_ylabel("RMSE", fontsize=8)
    axins.tick_params(axis="both", labelsize=8)

    plt.tight_layout()
    figpath = root / "figs" / "power_curve"
    fig.savefig(str(figpath) + ".pdf")
    fig.savefig(str(figpath) + ".png", dpi=200)
    plt.close(fig)

    # -------------------------
    # Test calibration figure (Supplement): p-value histogram under H0
    # -------------------------
    df_null = simulate_protocol(
        p_grid=np.array([0.0]),
        R=1200,
        N0=N0_power,
        eta=eta,
        nu=nu,
        rng=rng,
        noise=noisy_noise,
    )
    pvals = df_null["pval_dir"].to_numpy()

    fig = plt.figure(figsize=(6.0, 4.5))
    plt.hist(pvals, bins=20, density=True, alpha=0.8)
    plt.axhline(1.0, linestyle="--")
    plt.xlabel("p-value under $H_0$")
    plt.ylabel("density")
    plt.tight_layout()
    figpath = root / "figs" / "test_calibration"
    fig.savefig(str(figpath) + ".pdf")
    fig.savefig(str(figpath) + ".png", dpi=200)
    plt.close(fig)

    print("Wrote figures to:", root / "figs")
    print("Wrote data to:", root / "data")


if __name__ == "__main__":
    main()
