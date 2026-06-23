```python
import pickle
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.optimize import root_scalar, minimize_scalar


def diff_distfamily_threshold_heatmaps_PM3():
  

    # ---------------- 1. Global baseline parameters ----------------
    dt = 0.01
    Tmax = 20.0
    k_avg = 10.0

    # Recovery Weibull (unchanged)
    aR = 2.0
    bR = 0.5

    # Baseline attempt family for defining target medians
    alphaW_base = 0.8
    betaA_base = 1.2   # adopter
    betaN_base = 1.0   # non-adopter

    # Source / receiver baseline for non-adopters (unchanged)
    kappa0 = 1.0
    zeta0 = 1.0

    # Baseline point to mark (unchanged)
    baseline_kappa1 = 0.5
    baseline_zeta1 = 0.4

    # Scan ranges (unchanged)
    kappa1_vec = np.linspace(0, 1, 121)
    zeta1_vec = np.linspace(0, 1, 121)

    # Fixed contour levels (unchanged)
    fixed_levels = np.array([1, 1.5, 2, 3, 4], dtype=float)

    # Tail truncation
    epsTail = 1e-8

    # Recovery support length
    max_tau_rec = bR * (np.log(1 / epsTail)) ** (1 / aR)
    L_R = int(np.ceil(min(Tmax, max_tau_rec) / dt)) + 1
    tauR = np.arange(L_R, dtype=float) * dt
    Psi_rec = np.exp(- (tauR / bR) ** aR)

    # ---------------- 2. PM3 settings (paper-consistent) -----------
    PM3 = {
        "name": "PM3",
        "uAA": 0.10,
        "uNA": 0.05,
        "uNN": 0.01,
        "c": 0.01,
    }

    # ---------------- 3. Median-matched family settings ------------
    # Target medians inherited from the baseline Weibull setting
    mA_target = weibull_median(alphaW_base, betaA_base)
    mN_target = weibull_median(alphaW_base, betaN_base)

    families = []

    # (1) Weibull
    families.append({
        "name": "Weibull",
        "shape": 0.8,
        "betaA": median_to_beta("weibull", 0.8, mA_target),
        "betaN": median_to_beta("weibull", 0.8, mN_target),
        "title_str": r"Weibull ($\alpha$=0.8)",
        "family_key": "weibull",
    })

    # (2) Log-logistic
    families.append({
        "name": "Log-logistic",
        "shape": 2.0,
        "betaA": median_to_beta("loglogistic", 2.0, mA_target),
        "betaN": median_to_beta("loglogistic", 2.0, mN_target),
        "title_str": r"Log-logistic ($\alpha$=2.0)",
        "family_key": "loglogistic",
    })

    # (3) Lomax
    families.append({
        "name": "Lomax",
        "shape": 2.0,
        "betaA": median_to_beta("lomax", 2.0, mA_target),
        "betaN": median_to_beta("lomax", 2.0, mN_target),
        "title_str": r"Lomax ($\alpha$=2.0)",
        "family_key": "lomax",
    })

    numFam = len(families)

    # ---------------- 4. Solve x_DFE for PM3 -----------------------
    xDFE = solve_x_DFE(k_avg, PM3["uAA"], PM3["uNA"], PM3["uNN"], PM3["c"])

    # ---------------- 5. Precompute family-specific kernels --------
    K1, Z1 = np.meshgrid(kappa1_vec, zeta1_vec)

    D_maps = np.zeros((len(zeta1_vec), len(kappa1_vec), numFam), dtype=float)
    baseline_D = np.zeros(numFam, dtype=float)
    zero_contour_exists = np.zeros(numFam, dtype=bool)
    LambdaTildeA = np.zeros(numFam, dtype=float)
    LambdaTildeN = np.zeros(numFam, dtype=float)

    for f in range(numFam):
        fam = families[f]

        max_tau_att = estimate_tau_max(
            fam["family_key"],
            fam["shape"],
            max(fam["betaA"], fam["betaN"]),
            epsTail,
            Tmax,
        )
        L_I = int(np.ceil(min(Tmax, max_tau_att) / dt)) + 1

        etaA = renewal_attempt_kernel_rate_family(
            L_I, dt, fam["family_key"], fam["shape"], fam["betaA"]
        )
        etaN = renewal_attempt_kernel_rate_family(
            L_I, dt, fam["family_key"], fam["shape"], fam["betaN"]
        )

        LR_use = min(L_I, L_R)
        LambdaTildeA[f] = np.sum(etaA[:LR_use] * Psi_rec[:LR_use]) * dt
        LambdaTildeN[f] = np.sum(etaN[:LR_use] * Psi_rec[:LR_use]) * dt

        zeta_mix = xDFE * Z1 + (1 - xDFE) * zeta0
        Lambda_mix = xDFE * (K1 * LambdaTildeA[f]) + (1 - xDFE) * (kappa0 * LambdaTildeN[f])

        Dth = zeta_mix * Lambda_mix * k_avg - 1
        D_maps[:, :, f] = Dth

        baseline_D[f] = (
            (xDFE * baseline_zeta1 + (1 - xDFE) * zeta0)
            * (xDFE * (baseline_kappa1 * LambdaTildeA[f]) + (1 - xDFE) * (kappa0 * LambdaTildeN[f]))
            * k_avg
            - 1
        )

        zero_contour_exists[f] = (np.min(Dth) <= 0) and (np.max(Dth) >= 0)

    # ---------------- 6. Shared color settings ---------------------
    global_min = float(np.min(D_maps))
    global_max = float(np.max(D_maps))
    shared_cmin = int(np.floor(global_min))
    shared_cmax = int(np.ceil(global_max))
    if shared_cmin == shared_cmax:
        shared_cmax += 1

    shared_ticks = np.arange(shared_cmin, shared_cmax + 1, 1)
    shared_cmap = ListedColormap(
        graywhitered_zeroanchored(256, shared_cmin, shared_cmax)
    )

    # ---------------- 7. Plotting ----------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7), facecolor="white")
    fig.subplots_adjust(left=0.06, right=0.88, top=0.83, bottom=0.15, wspace=0.28)

    fig.suptitle(
        r"PM3: threshold-distance heatmaps in the ($\kappa_1,\zeta_1$) plane "
        r"under median-matched transmission-attempt waiting-time families",
        fontsize=16,
        fontweight="bold",
    )

    last_im = None

    for f, ax in enumerate(axes):
        Dth = D_maps[:, :, f]

        im = ax.imshow(
            Dth,
            extent=[kappa1_vec[0], kappa1_vec[-1], zeta1_vec[0], zeta1_vec[-1]],
            origin="lower",
            aspect="auto",
            cmap=shared_cmap,
            vmin=shared_cmin,
            vmax=shared_cmax,
        )
        last_im = im

        valid_fixed_levels = fixed_levels[
            (fixed_levels > np.min(Dth)) & (fixed_levels < np.max(Dth))
        ]

        if valid_fixed_levels.size > 0:
            cfix = ax.contour(
                K1,
                Z1,
                Dth,
                levels=valid_fixed_levels,
                colors="k",
                linestyles="--",
                linewidths=1.2,
            )
            texts = ax.clabel(cfix, inline=True, fmt="%g", fontsize=9)
            for txt in texts:
                txt.set_bbox(dict(facecolor="white", edgecolor="none", pad=1.5))

        if zero_contour_exists[f]:
            ax.contour(
                K1,
                Z1,
                Dth,
                levels=[0],
                colors="k",
                linewidths=2.0,
            )
            txt_head = r"$D_{th}=0$ contour shown"
        else:
            txt_head = r"No $D_{th}=0$ contour in scanned range"

        ax.plot(
            baseline_kappa1,
            baseline_zeta1,
            marker="p",
            markersize=10,
            markerfacecolor=(1.0, 0.9, 0.0),
            markeredgecolor="k",
            markeredgewidth=0.8,
            linestyle="None",
        )

        annotation_lines = "\n".join([
            txt_head,
            rf"$x_{{DFE}}={xDFE:.4f}$",
            rf"$\beta_A={families[f]['betaA']:.4f},\ \beta_N={families[f]['betaN']:.4f}$",
            rf"min ={np.min(Dth):.3f}, max ={np.max(Dth):.3f}",
        ])
        ax.text(
            0.04,
            0.95,
            annotation_lines,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=5),
        )

        baseline_text = "\n".join([
            "baseline",
            rf"$D_{{th}}={baseline_D[f]:.3f}$",
        ])
        ax.text(
            baseline_kappa1 + 0.03,
            baseline_zeta1 + 0.03,
            baseline_text,
            fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", pad=3),
            ha="left",
            va="bottom",
        )

        ax.set_title(families[f]["title_str"], fontsize=14, fontweight="normal")
        ax.set_xlabel(r"$\kappa_1$", fontsize=12)
        ax.set_ylabel(r"$\zeta_1$", fontsize=12)
        ax.set_xlim(kappa1_vec[0], kappa1_vec[-1])
        ax.set_ylim(zeta1_vec[0], zeta1_vec[-1])
        ax.grid(True, alpha=0.35)
        ax.set_axisbelow(True)

    # Shared colorbar
    cax = fig.add_axes([0.91, 0.16, 0.015, 0.68])
    cb = fig.colorbar(last_im, cax=cax, ticks=shared_ticks)
    cb.ax.tick_params(labelsize=11)
    cb.set_label(
        r"$D_{th}=\zeta(x_{DFE})\Lambda(x_{DFE}\mid\kappa_1)\langle k\rangle-1$",
        fontsize=13,
    )

    # ---------------- 8. Save outputs ------------------------------
    outdir = Path("四月实验结果图")
    outdir.mkdir(parents=True, exist_ok=True)

    base_name = "diff_distfamily_threshold_heatmaps_PM3"
    png_path = outdir / f"{base_name}.png"
    jpg_path = outdir / f"{base_name}.jpg"
    pkl_path = outdir / f"{base_name}.pkl"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(jpg_path, dpi=300, bbox_inches="tight")

    # Optional: approximate Python-side replacement for MATLAB .fig
    with open(pkl_path, "wb") as f:
        pickle.dump(fig, f)

    # ---------------- 9. Workspace results -------------------------
    threshold_PM3_distfamily_results = {
        "dt": dt,
        "Tmax": Tmax,
        "k_avg": k_avg,
        "aR": aR,
        "bR": bR,
        "xDFE": xDFE,
        "PM3": PM3,
        "kappa0": kappa0,
        "zeta0": zeta0,
        "kappa1_vec": kappa1_vec,
        "zeta1_vec": zeta1_vec,
        "families": families,
        "LambdaTildeA": LambdaTildeA,
        "LambdaTildeN": LambdaTildeN,
        "D_maps": D_maps,
        "baseline_point": np.array([baseline_kappa1, baseline_zeta1], dtype=float),
        "baseline_D": baseline_D,
        "fixed_levels": fixed_levels,
        "shared_cmin": shared_cmin,
        "shared_cmax": shared_cmax,
        "shared_ticks": shared_ticks,
        "fig": fig,
        "png_path": png_path,
        "jpg_path": jpg_path,
        "pkl_path": pkl_path,
    }

    print("Done. Figures saved:")
    print(f"  {png_path}")
    print(f"  {jpg_path}")
    print(f"  {pkl_path}  (Python pickle, optional replacement for MATLAB .fig)")

    return threshold_PM3_distfamily_results


# ==================== Local functions ==========================

def solve_x_DFE(k_avg, uAA, uNA, uNN, c):
    Gamma0 = (uNA - c) - uNN
    Gamma1 = (uAA - uNA + c) - (uNA - uNN)

    def fun(x):
        return np.log(x / (1 - x)) - k_avg * (Gamma0 + Gamma1 * x)

    lo = 1e-8
    hi = 1 - 1e-8
    flo = fun(lo)
    fhi = fun(hi)

    if np.sign(flo) != np.sign(fhi):
        sol = root_scalar(fun, bracket=[lo, hi], method="brentq")
        x = sol.root
    else:
        obj = lambda x_: abs(fun(x_))
        res = minimize_scalar(obj, bounds=(lo, hi), method="bounded")
        x = res.x

    return float(np.clip(x, lo, hi))


def weibull_median(alpha, beta):
    return beta * (np.log(2)) ** (1 / alpha)


def median_to_beta(family_key, shape, med):
    key = family_key.lower()
    if key == "weibull":
        beta = med / (np.log(2)) ** (1 / shape)
    elif key == "loglogistic":
        beta = med
    elif key == "lomax":
        beta = med / (2 ** (1 / shape) - 1)
    else:
        raise ValueError(f"Unknown family: {family_key}")
    return float(beta)


def estimate_tau_max(family_key, shape, beta, epsTail, Tmax):
    key = family_key.lower()
    if key == "weibull":
        tau_max = beta * (np.log(1 / epsTail)) ** (1 / shape)
    elif key == "loglogistic":
        tau_max = beta * ((1 / epsTail - 1) ** (1 / shape))
    elif key == "lomax":
        tau_max = beta * (epsTail ** (-1 / shape) - 1)
    else:
        raise ValueError(f"Unknown family: {family_key}")

    return float(min(tau_max, Tmax))


def renewal_attempt_kernel_rate_family(L, dt, family_key, shape, beta):
    tau0 = np.arange(L, dtype=float) * dt
    tau1 = tau0 + dt

    surv0 = survival_family(tau0, family_key, shape, beta)
    surv1 = survival_family(tau1, family_key, shape, beta)
    q_mass = np.maximum(surv0 - surv1, 0.0)

    eta_mass = np.zeros(L, dtype=float)
    eta_mass[0] = q_mass[0]

    for n in range(1, L):
        conv_sum = np.dot(eta_mass[:n], q_mass[n - 1::-1])
        eta_mass[n] = q_mass[n] + conv_sum

    eta_rate = eta_mass / dt
    return eta_rate


def survival_family(tau, family_key, shape, beta):
    key = family_key.lower()
    tau = np.asarray(tau, dtype=float)

    if key == "weibull":
        S = np.exp(- (tau / beta) ** shape)
    elif key == "loglogistic":
        S = 1.0 / (1.0 + (tau / beta) ** shape)
    elif key == "lomax":
        S = (1.0 + tau / beta) ** (-shape)
    else:
        raise ValueError(f"Unknown family: {family_key}")

    return S


def graywhitered_zeroanchored(m=256, vmin=-1, vmax=1):
    if vmax <= 0:
        return graywhite_local(m)
    if vmin >= 0:
        return whitered_local(m)

    frac_zero = abs(vmin) / (vmax - vmin)
    nneg = max(2, int(round(m * frac_zero)))
    npos = max(2, m - nneg + 1)

    gray_vals = np.linspace(0.72, 1.0, nneg)
    gray_part = np.column_stack([gray_vals, gray_vals, gray_vals])

    rg = np.linspace(1.0, 0.0, npos)
    red_part = np.column_stack([np.ones(npos), rg, rg])

    cmap = np.vstack([gray_part, red_part[1:]])

    if cmap.shape[0] > m:
        cmap = cmap[:m, :]
    elif cmap.shape[0] < m:
        pad = np.repeat(cmap[-1:, :], m - cmap.shape[0], axis=0)
        cmap = np.vstack([cmap, pad])

    return cmap


def whitered_local(m=256):
    rg = np.linspace(1.0, 0.0, m)
    return np.column_stack([np.ones(m), rg, rg])


def graywhite_local(m=256):
    g = np.linspace(0.72, 1.0, m)
    return np.column_stack([g, g, g])


if __name__ == "__main__":
    results = diff_distfamily_threshold_heatmaps_PM3()
    plt.show()
```
