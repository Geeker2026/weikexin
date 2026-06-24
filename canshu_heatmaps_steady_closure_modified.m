from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import root_scalar, minimize_scalar


def canshu_heatmaps_steady_closure_modified() -> Dict[str, Any]:
    

  
    cfg: Dict[str, Any] = {}

    
    cfg["dt"] = 0.01
    cfg["Tmax_kernel"] = 20.0  

    cfg["k_avg"] = 10.0

    cfg["aR"] = 2.0
    cfg["bR"] = 0.5

    cfg["aI"] = 0.8  # 固定 alpha_I

    cfg["beta0"] = 1.0   # beta_N
    cfg["beta1"] = 1.2   # beta_A
    cfg["kappa0"] = 1.0  # kappa_N
    cfg["kappa1"] = 0.5  # kappa_A
    cfg["zeta0"] = 1.0   # zeta_N
    cfg["zeta1"] = 0.4   # zeta_A

    cfg["c"] = 0.02
    cfg["uNN"] = 0.10
    cfg["uNA"] = 0.05
    cfg["uAA"] = 0.01

    cfg["epsTail"] = 1e-10

    cfg["nGrid_kappa"] = 55
    cfg["nGrid_zeta"] = 55
    cfg["nGrid_beta"] = 55

    cfg["kappa_range"] = np.linspace(0.0, 1.0, cfg["nGrid_kappa"])
    cfg["zeta_range"] = np.linspace(0.0, 1.0, cfg["nGrid_zeta"])
    cfg["beta_range"] = np.linspace(0.6, 1.6, cfg["nGrid_beta"])

    out_dir = Path.cwd() / "AAAA"
    out_dir.mkdir(parents=True, exist_ok=True)

    LambdaTildeA_base = compute_LambdaTilde(
        cfg["aI"], cfg["beta1"], cfg["aR"], cfg["bR"],
        cfg["dt"], cfg["Tmax_kernel"], cfg["epsTail"]
    )
    LambdaTildeN_base = compute_LambdaTilde(
        cfg["aI"], cfg["beta0"], cfg["aR"], cfg["bR"],
        cfg["dt"], cfg["Tmax_kernel"], cfg["epsTail"]
    )

  
    beta_Ltilde = np.zeros_like(cfg["beta_range"], dtype=float)
    for ib, beta_val in enumerate(cfg["beta_range"]):
        beta_Ltilde[ib] = compute_LambdaTilde(
            cfg["aI"], beta_val, cfg["aR"], cfg["bR"],
            cfg["dt"], cfg["Tmax_kernel"], cfg["epsTail"]
        )

  
    results: Dict[str, Any] = {}
    results["config"] = cfg
    results["output_dir"] = str(out_dir)

    print("\n[1/3]  (kappa0, kappa1) ...")
    RHO_kappa, X_kappa, R0eff_kappa = sweep_two_params_closure_geq(
        cfg["kappa_range"], cfg["kappa_range"], "kappa",
        cfg, LambdaTildeN_base, LambdaTildeA_base, beta_Ltilde
    )
    results["kappa"] = {
        "kappa0_list": cfg["kappa_range"],
        "kappa1_list": cfg["kappa_range"],
        "rho_star": RHO_kappa,
        "x_star": X_kappa,
        "R0eff": R0eff_kappa,
    }

    print("\n[2/3] (zeta0, zeta1) ...")
    RHO_zeta, X_zeta, R0eff_zeta = sweep_two_params_closure_geq(
        cfg["zeta_range"], cfg["zeta_range"], "zeta",
        cfg, LambdaTildeN_base, LambdaTildeA_base, beta_Ltilde
    )
    results["zeta"] = {
        "zeta0_list": cfg["zeta_range"],
        "zeta1_list": cfg["zeta_range"],
        "rho_star": RHO_zeta,
        "x_star": X_zeta,
        "R0eff": R0eff_zeta,
    }

    print("\n[3/3]  (beta0, beta1) ...")
    RHO_beta, X_beta, R0eff_beta = sweep_two_params_closure_geq(
        cfg["beta_range"], cfg["beta_range"], "beta",
        cfg, LambdaTildeN_base, LambdaTildeA_base, beta_Ltilde
    )
    results["beta"] = {
        "beta0_list": cfg["beta_range"],
        "beta1_list": cfg["beta_range"],
        "rho_star": RHO_beta,
        "x_star": X_beta,
        "R0eff": R0eff_beta,
    }

    
    fig_path_prefix = out_dir / "heatmap_closure_2x3_combined_geq1"
    fig_combined = plot_heatmap_2x3_combined(
        cfg["kappa_range"], cfg["kappa_range"], RHO_kappa, X_kappa,
        cfg["zeta_range"],  cfg["zeta_range"],  RHO_zeta,  X_zeta,
        cfg["beta_range"],  cfg["beta_range"],  RHO_beta,  X_beta,
        str(fig_path_prefix)
    )

    results["figure_handle"] = fig_combined
    results["figure_prefix"] = str(fig_path_prefix)
    results["png_path"] = str(fig_path_prefix) + ".png"
    results["jpg_path"] = str(fig_path_prefix) + ".jpg"

  
    results["RHO_kappa_closure"] = RHO_kappa
    results["X_kappa_closure"] = X_kappa
    results["RHO_zeta_closure"] = RHO_zeta
    results["X_zeta_closure"] = X_zeta
    results["RHO_beta_closure"] = RHO_beta
    results["X_beta_closure"] = X_beta


    print("  results['kappa'], results['zeta'], results['beta']")
    print("  results['RHO_kappa_closure'], results['X_kappa_closure']")
    print("  results['RHO_zeta_closure'],  results['X_zeta_closure']")
    print("  results['RHO_beta_closure'],  results['X_beta_closure']")
  
    print(f"  {results['png_path']}")
    print(f"  {results['jpg_path']}")

    return results


def sweep_two_params_closure_geq(
    list0: np.ndarray,
    list1: np.ndarray,
    mode: str,
    cfg: Dict[str, Any],
    LambdaTildeN_base: float,
    LambdaTildeA_base: float,
    beta_Ltilde: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n0 = len(list0)
    n1 = len(list1)

    RHO_mat = np.full((n1, n0), np.nan, dtype=float)
    X_mat = np.full((n1, n0), np.nan, dtype=float)
    R0eff_mat = np.full((n1, n0), np.nan, dtype=float)

    P0, P1 = np.meshgrid(list0, list1)

    mode_lower = mode.lower()
    if mode_lower == "kappa":
        valid_mask = (P0 >= P1)
    elif mode_lower == "zeta":
        valid_mask = (P0 >= P1)
    elif mode_lower == "beta":
        valid_mask = (P1 >= P0)
    else:
        raise ValueError(f"未知扫描模式：{mode}")

    progress_total = int(np.count_nonzero(valid_mask))
    progress_count = 0
    progress_stride = max(1, progress_total // 20)



    for j in range(n1):
        prev_x: Optional[float] = None

        for i in range(n0):
            if not valid_mask[j, i]:
                continue

            params = dict(cfg)

            if mode_lower == "kappa":
                params["kappa0"] = float(list0[i])
                params["kappa1"] = float(list1[j])
                LambdaTildeN = LambdaTildeN_base
                LambdaTildeA = LambdaTildeA_base

            elif mode_lower == "zeta":
                params["zeta0"] = float(list0[i])
                params["zeta1"] = float(list1[j])
                LambdaTildeN = LambdaTildeN_base
                LambdaTildeA = LambdaTildeA_base

            else:  # beta
                params["beta0"] = float(list0[i])
                params["beta1"] = float(list1[j])
                LambdaTildeN = float(beta_Ltilde[i])
                LambdaTildeA = float(beta_Ltilde[j])

            out = solve_closure_equilibrium(params, LambdaTildeN, LambdaTildeA, prev_x)

            RHO_mat[j, i] = out["rho_star"]
            X_mat[j, i] = out["x_star"]
            R0eff_mat[j, i] = out["R0eff"]

            prev_x = out["x_star"]

            progress_count += 1
            if (progress_count % progress_stride == 0) or (progress_count == progress_total):
                print(f"  {mode} 扫描进度：{progress_count:4d} / {progress_total:4d}")

    return RHO_mat, X_mat, R0eff_mat


def solve_closure_equilibrium(
    p: Dict[str, Any],
    LambdaTildeN: float,
    LambdaTildeA: float,
    prev_x: Optional[float] = None,
) -> Dict[str, float]:
    def zeta_bar(x: float) -> float:
        return x * p["zeta1"] + (1.0 - x) * p["zeta0"]

    def Lambda_bar(x: float) -> float:
        return x * (p["kappa1"] * LambdaTildeA) + (1.0 - x) * (p["kappa0"] * LambdaTildeN)

    def rho_from_x(x: float) -> float:
        return rho_given_x(x, p["k_avg"], zeta_bar, Lambda_bar)

    def F(x: float) -> float:
        return behaviour_residual(
            x,
            rho_from_x(x),
            p["uAA"],
            p["uNA"],
            p["uNN"],
            p["c"],
            p["k_avg"],
        )

    lo = 1e-8
    hi = 1.0 - 1e-8

    x_grid = np.linspace(lo, hi, 2001)
    f_grid = np.array([F(x) for x in x_grid], dtype=float)

    brackets = []
    for k in range(len(x_grid) - 1):
        f1 = f_grid[k]
        f2 = f_grid[k + 1]
        if np.isfinite(f1) and np.isfinite(f2):
            if np.sign(f1) != np.sign(f2):
                brackets.append((x_grid[k], x_grid[k + 1]))
            elif abs(f1) < 1e-12:
                brackets.append((x_grid[k], x_grid[k]))
            elif abs(f2) < 1e-12:
                brackets.append((x_grid[k + 1], x_grid[k + 1]))

    if len(brackets) > 0:
        mids = np.array([(a + b) / 2.0 for a, b in brackets], dtype=float)
        if prev_x is not None and np.isfinite(prev_x):
            idx = int(np.argmin(np.abs(mids - prev_x)))
        else:
            idx = int(np.argmin(np.abs(mids - 0.5)))

        br_lo, br_hi = brackets[idx]

        if abs(br_hi - br_lo) < 1e-14:
            x_star = br_lo
        else:
            sol = root_scalar(F, bracket=[br_lo, br_hi], method="brentq")
            x_star = sol.root
    else:
        obj = lambda x: abs(F(x))

        if prev_x is not None and np.isfinite(prev_x):
            lo2 = max(lo, prev_x - 0.2)
            hi2 = min(hi, prev_x + 0.2)
            if lo2 < hi2:
                sol = minimize_scalar(obj, bounds=(lo2, hi2), method="bounded")
            else:
                sol = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
        else:
            sol = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
        x_star = sol.x

    x_star = float(np.clip(x_star, lo, hi))
    rho_star = float(rho_from_x(x_star))
    R0eff = float(zeta_bar(x_star) * Lambda_bar(x_star) * p["k_avg"])

    return {
        "x_star": x_star,
        "rho_star": rho_star,
        "R0eff": R0eff,
    }


def behaviour_residual(
    x: float,
    rho: float,
    uAA: float,
    uNA: float,
    uNN: float,
    c: float,
    k_avg: float,
) -> float:
    F_risk = 1.0 / max(1e-8, 1.0 - rho)

    Gamma0 = F_risk * (uNA - c) - uNN
    Gamma1 = F_risk * (uAA - uNA + c) - (uNA - uNN)

    return np.log(x / (1.0 - x)) - k_avg * (Gamma0 + Gamma1 * x)


def rho_given_x(x: float, k_avg: float, zeta_bar, Lambda_bar) -> float:
    R = zeta_bar(x) * Lambda_bar(x) * k_avg
    if R <= 1.0:
        return 0.0
    return 1.0 - 1.0 / R


def compute_LambdaTilde(
    aI: float,
    betaI: float,
    aR: float,
    bR: float,
    dt: float,
    Tmax_kernel: float,
    epsTail: float,
) -> float:
    tauI_max = bR * (np.log(1.0 / epsTail)) ** (1.0 / aR)
    L_I = int(np.ceil(min(Tmax_kernel, tauI_max) / dt) + 1)

    tau = np.arange(L_I, dtype=float) * dt
    Psi_rec = np.exp(-((tau / bR) ** aR))

    eta_rate = renewal_attempt_kernel(L_I, dt, aI, betaI)
    return float(np.sum(eta_rate * Psi_rec) * dt)


def renewal_attempt_kernel(L: int, dt: float, alpha: float, beta: float) -> np.ndarray:
    tau0 = np.arange(L, dtype=float) * dt
    tau1 = tau0 + dt

    surv0 = np.exp(-((tau0 / beta) ** alpha))
    surv1 = np.exp(-((tau1 / beta) ** alpha))
    q_mass = np.maximum(surv0 - surv1, 0.0)

    eta_mass = np.zeros(L, dtype=float)
    eta_mass[0] = q_mass[0]

    for n in range(1, L):
        conv_sum = 0.0
        for m in range(n):
            conv_sum += eta_mass[m] * q_mass[n - 1 - m]
        eta_mass[n] = q_mass[n] + conv_sum

    eta_rate = eta_mass / dt
    return eta_rate


def plot_heatmap_2x3_combined(
    kappa0_list: np.ndarray,
    kappa1_list: np.ndarray,
    rho_kappa: np.ndarray,
    x_kappa: np.ndarray,
    zeta0_list: np.ndarray,
    zeta1_list: np.ndarray,
    rho_zeta: np.ndarray,
    x_zeta: np.ndarray,
    beta0_list: np.ndarray,
    beta1_list: np.ndarray,
    rho_beta: np.ndarray,
    x_beta: np.ndarray,
    save_prefix: str,
):
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.8), constrained_layout=True, facecolor="white")

    rho_all = np.concatenate([
        rho_kappa[~np.isnan(rho_kappa)],
        rho_zeta[~np.isnan(rho_zeta)],
        rho_beta[~np.isnan(rho_beta)],
    ])
    x_all = np.concatenate([
        x_kappa[~np.isnan(x_kappa)],
        x_zeta[~np.isnan(x_zeta)],
        x_beta[~np.isnan(x_beta)],
    ])

    rho_clim = [float(np.min(rho_all)), float(np.max(rho_all))]
    x_clim = [float(np.min(x_all)), float(np.max(x_all))]

    if abs(rho_clim[1] - rho_clim[0]) < 1e-12:
        rho_clim = [rho_clim[0] - 1e-6, rho_clim[1] + 1e-6]
    if abs(x_clim[1] - x_clim[0]) < 1e-12:
        x_clim = [x_clim[0] - 1e-6, x_clim[1] + 1e-6]


    cmap_rho = parula_local(256)
    cmap_x = roseorangemap_local(256)

    draw_one_heatmap(
        axes[0, 0], kappa0_list, kappa1_list, rho_kappa,
        r"$\kappa_0$", r"$\kappa_1$", r"$\rho^*$ in $(\kappa_0,\kappa_1)$",
        rho_clim, cmap_rho, True
    )
    draw_one_heatmap(
        axes[0, 1], zeta0_list, zeta1_list, rho_zeta,
        r"$\zeta_0$", r"$\zeta_1$", r"$\rho^*$ in $(\zeta_0,\zeta_1)$",
        rho_clim, cmap_rho, True
    )
    draw_one_heatmap(
        axes[0, 2], beta0_list, beta1_list, rho_beta,
        r"$\beta_0$", r"$\beta_1$", r"$\rho^*$ in $(\beta_0,\beta_1)$",
        rho_clim, cmap_rho, True
    )

    draw_one_heatmap(
        axes[1, 0], kappa0_list, kappa1_list, x_kappa,
        r"$\kappa_0$", r"$\kappa_1$", r"$x^*$ in $(\kappa_0,\kappa_1)$",
        x_clim, cmap_x, True
    )
    draw_one_heatmap(
        axes[1, 1], zeta0_list, zeta1_list, x_zeta,
        r"$\zeta_0$", r"$\zeta_1$", r"$x^*$ in $(\zeta_0,\zeta_1)$",
        x_clim, cmap_x, True
    )
    draw_one_heatmap(
        axes[1, 2], beta0_list, beta1_list, x_beta,
        r"$\beta_0$", r"$\beta_1$", r"$x^*$ in $(\beta_0,\beta_1)$",
        x_clim, cmap_x, True
    )

    png_path = f"{save_prefix}.png"
    jpg_path = f"{save_prefix}.jpg"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(jpg_path, dpi=300, bbox_inches="tight")

    return fig


def draw_one_heatmap(
    ax,
    x_list: np.ndarray,
    y_list: np.ndarray,
    mat: np.ndarray,
    xlab: str,
    ylab: str,
    ttl: str,
    clim_val,
    cmap_val,
    addContour: bool,
):
    valid_mask = ~np.isnan(mat)
    mat_masked = np.ma.masked_invalid(mat)

    cmap = cmap_val.copy()
    cmap.set_bad(alpha=0.0)

    im = ax.imshow(
        mat_masked,
        origin="lower",
        aspect="auto",
        extent=[x_list[0], x_list[-1], y_list[0], y_list[-1]],
        cmap=cmap,
        vmin=clim_val[0],
        vmax=clim_val[1],
        interpolation="nearest",
    )

    ax.set_xlabel(xlab, fontsize=14)
    ax.set_ylabel(ylab, fontsize=14)
    ax.set_title(ttl, fontsize=15)
    ax.tick_params(labelsize=12)
    ax.grid(True, alpha=0.3)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(True)

    plt.colorbar(im, ax=ax)

    if addContour:
        valid_vals = mat[valid_mask]
        if valid_vals.size > 0:
            vmin = float(np.min(valid_vals))
            vmax = float(np.max(valid_vals))
            if vmax > vmin:
                levels = np.linspace(vmin + 0.15 * (vmax - vmin), vmax - 0.10 * (vmax - vmin), 6)
                levels = np.unique(levels)

                Xg, Yg = np.meshgrid(x_list, y_list)
                cs = ax.contour(
                    Xg, Yg, mat,
                    levels=levels,
                    linestyles="--",
                    colors=[(0.45, 0.45, 0.45)],
                    linewidths=0.9,
                )

                texts = ax.clabel(
                    cs,
                    inline=True,
                    fontsize=8,
                    colors=[(0.35, 0.35, 0.35)],
                    fmt="%.3f",
                )

               
                for txt in texts:
                    txt.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.2, alpha=0.0))


def roseorangemap_local(m: int = 256) -> LinearSegmentedColormap:
   
    c1 = np.array([0.38, 0.07, 0.22])
    c2 = np.array([0.73, 0.24, 0.42])
    c3 = np.array([0.93, 0.52, 0.55])
    c4 = np.array([0.96, 0.69, 0.42])
    c5 = np.array([0.99, 0.95, 0.88])

    n1 = round(0.22 * m)
    n2 = round(0.24 * m)
    n3 = round(0.24 * m)
    n4 = m - n1 - n2 - n3

    def lerp(a, b, n):
        return np.column_stack([
            np.linspace(a[0], b[0], n),
            np.linspace(a[1], b[1], n),
            np.linspace(a[2], b[2], n),
        ])

    cmap_arr = np.vstack([
        lerp(c1, c2, n1),
        lerp(c2, c3, n2),
        lerp(c3, c4, n3),
        lerp(c4, c5, n4),
    ])
    return LinearSegmentedColormap.from_list("roseorangemap_local", cmap_arr, N=m)


def parula_local(m: int = 256) -> LinearSegmentedColormap:
  
    anchors = np.array([
        [0.2081, 0.1663, 0.5292],
        [0.2116, 0.1898, 0.5777],
        [0.2123, 0.2586, 0.6430],
        [0.2081, 0.3711, 0.7153],
        [0.1906, 0.5030, 0.7414],
        [0.1685, 0.6297, 0.7062],
        [0.1664, 0.7483, 0.6060],
        [0.3692, 0.7888, 0.3829],
        [0.6780, 0.7426, 0.1702],
        [0.9769, 0.9839, 0.0805],
    ])
    return LinearSegmentedColormap.from_list("parula_local", anchors, N=m)


if __name__ == "__main__":
    results = canshu_heatmaps_steady_closure_modified()
    plt.show()
