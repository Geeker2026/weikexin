import os
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse


def diff_distfamily_rho_x_compare_beta():
       
    P = {}
    P["dt"] = 0.01
    P["Tmax_plot"] = 40.0  
    P["Tmax_calc"] = 60.0  

    P["N"] = 1000
    P["k_avg"] = 10


    P["aR"] = 2.0
    P["bR"] = 0.5


    P["kappaA"] = 0.5
    P["kappaN"] = 1.0
    P["chiA"] = 0.4
    P["chiN"] = 1.0

  
    P["gamma_mem"] = 1.0


    P["c"] = 0.02
    P["uNN"] = 0.10
    P["uNA"] = 0.05
    P["uAA"] = 0.01
    P["behavior_dt"] = 1.0


    P["init_rho"] = 0.05
    P["init_p"] = 0.05


    P["epsTail"] = 1e-8

    P["net_seed"] = 1
    P["init_seed"] = 1

   
   
    alphaW = 0.8
    betaN_ref = 1.0
    betaA_ref = 1.2


    alphaLL = 2.0   # unimodal hazard
    aLo = 2.0       # Lomax shape

 
    mN = betaN_ref * (np.log(2.0)) ** (1.0 / alphaW)
    mA = betaA_ref * (np.log(2.0)) ** (1.0 / alphaW)

    
    beta_median = {
        "Weibull": {
            "betaN": betaN_ref,
            "betaA": betaA_ref,
        },
        "LogLogistic": {
            "betaN": mN,
            "betaA": mA,
        },
        "Lomax": {
            "betaN": mN / (2.0 ** (1.0 / aLo) - 1.0),
            "betaA": mA / (2.0 ** (1.0 / aLo) - 1.0),
        },
    }

    
    beta_fixed = {
        "Weibull": {
            "betaN": betaN_ref,
            "betaA": betaA_ref,
        },
        "LogLogistic": {
            "betaN": betaN_ref,
            "betaA": betaA_ref,
        },
        "Lomax": {
            "betaN": betaN_ref,
            "betaA": betaA_ref,
        },
    }

   
    Adj = ER_network(P["N"], P["k_avg"], seed=P["net_seed"])
    Adj = Adj.tocsr()

   
    dist_names = ["Weibull", "LogLogistic", "Lomax"]
    scheme_names = ["median_matched", "fixed_beta"]

    curves = {}
    tss = {}

    print("Running pure-theory dual-scheme comparison...")

    for scheme in scheme_names:
        curves[scheme] = {}
        tss[scheme] = {}

        for dist in dist_names:
            cfg = {"dist_name": dist}

            if dist == "Weibull":
                cfg["shape"] = alphaW
            elif dist == "LogLogistic":
                cfg["shape"] = alphaLL
            elif dist == "Lomax":
                cfg["shape"] = aLo
            else:
                raise ValueError(f"Unknown distribution: {dist}")

            if scheme == "median_matched":
                cfg["betaN"] = beta_median[dist]["betaN"]
                cfg["betaA"] = beta_median[dist]["betaA"]
            else:
                cfg["betaN"] = beta_fixed[dist]["betaN"]
                cfg["betaA"] = beta_fixed[dist]["betaA"]

            print(
                f"  Scheme={scheme}, Dist={dist}, "
                f"betaN={cfg['betaN']:.6f}, betaA={cfg['betaA']:.6f}"
            )

            res = run_core_theory_family(P, Adj, cfg)
            curves[scheme][dist] = res
            tss[scheme][dist] = compute_joint_steady_time(
                res["t_series"], res["rho"], res["x"]
            )

   
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), constrained_layout=True)
    fig.patch.set_facecolor("white")

    colors = {
        "Weibull": (0.22, 0.62, 0.17),
        "LogLogistic": (0.00, 0.4470, 0.7410),
        "Lomax": (0.8500, 0.3250, 0.0980),
    }

    markers = {
        "Weibull": "o",
        "LogLogistic": "s",
        "Lomax": "d",
    }

    # indices for displayed horizon
    t_plot_ref = curves["median_matched"]["Weibull"]["t_series"]
    plot_mask = t_plot_ref <= P["Tmax_plot"] + 1e-12

   
    plot_handles_1 = []
    labels_1 = []

    for dist in dist_names:
        c = colors[dist]
        marker = markers[dist]

        # median-matched: solid line
        rr = curves["median_matched"][dist]
        h1, = ax1.plot(
            rr["t_series"][plot_mask],
            rr["rho"][plot_mask],
            "-",
            color=c,
            linewidth=2.6,
        )
        plot_handles_1.append(h1)
        labels_1.append(f"{pretty_dist_name(dist)} (median-matched)")

        # fixed-beta: dashed + sparse markers
        rr2 = curves["fixed_beta"][dist]
        h2, = ax1.plot(
            rr2["t_series"][plot_mask],
            rr2["rho"][plot_mask],
            "--",
            color=c,
            linewidth=1.9,
            marker=marker,
            markevery=200,
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor=c,
        )
        plot_handles_1.append(h2)
        labels_1.append(f"{pretty_dist_name(dist)} (fixed-β)")

    ax1.set_xlabel("Time (t)", fontsize=18)
    ax1.set_ylabel(r"$\rho(t)$", fontsize=18)
    ax1.set_title("(a)", fontsize=18, fontweight="normal")
    ax1.set_xlim(0, P["Tmax_plot"])
    ax1.tick_params(labelsize=15, width=1.2)
    for spine in ax1.spines.values():
        spine.set_linewidth(1.2)

    yl1 = ax1.get_ylim()
    pad1 = 0.06 * max(yl1[1] - yl1[0], 1e-6)
    yl1 = (yl1[0], yl1[1] + pad1)
    ax1.set_ylim(*yl1)
    draw_tss_lines(ax1, tss, curves, "rho", yl1)
    ax1.grid(True)
    ax1.legend(
        plot_handles_1,
        labels_1,
        loc="lower right",
        fontsize=12,
        frameon=False,
    )

    
    plot_handles_2 = []
    labels_2 = []

    for dist in dist_names:
        c = colors[dist]
        marker = markers[dist]

        rr = curves["median_matched"][dist]
        h1, = ax2.plot(
            rr["t_series"][plot_mask],
            rr["x"][plot_mask],
            "-",
            color=c,
            linewidth=2.6,
        )
        plot_handles_2.append(h1)
        labels_2.append(f"{pretty_dist_name(dist)} (median-matched)")

        rr2 = curves["fixed_beta"][dist]
        h2, = ax2.plot(
            rr2["t_series"][plot_mask],
            rr2["x"][plot_mask],
            "--",
            color=c,
            linewidth=1.9,
            marker=marker,
            markevery=200,
            markersize=5.5,
            markerfacecolor="white",
            markeredgecolor=c,
        )
        plot_handles_2.append(h2)
        labels_2.append(f"{pretty_dist_name(dist)} (fixed-β)")

    ax2.set_xlabel("Time (t)", fontsize=18)
    ax2.set_ylabel(r"$x(t)$", fontsize=18)
    ax2.set_title("(b)", fontsize=18, fontweight="normal")
    ax2.set_xlim(0, P["Tmax_plot"])
    ax2.tick_params(labelsize=15, width=1.2)
    for spine in ax2.spines.values():
        spine.set_linewidth(1.2)

    yl2 = ax2.get_ylim()
    pad2 = 0.06 * max(yl2[1] - yl2[0], 1e-6)
    yl2 = (yl2[0], yl2[1] + pad2)
    ax2.set_ylim(*yl2)
    draw_tss_lines(ax2, tss, curves, "x", yl2)
    ax2.grid(True)
    ax2.legend(
        plot_handles_2,
        labels_2,
        loc="lower right",
        fontsize=12,
        frameon=False,
    )

    
    outdir = Path("四月实验结果图")
    outdir.mkdir(parents=True, exist_ok=True)

    png_path = outdir / "diff_distfamily_rho_x_compare_beta.png"
    jpg_path = outdir / "diff_distfamily_rho_x_compare_beta.jpg"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(jpg_path, dpi=300, bbox_inches="tight")

    out
        "t_series": curves["median_matched"]["Weibull"]["t_series"],
        "curves": curves,
        "tss": tss,
        "png_path": str(png_path),
        "jpg_path": str(jpg_path),
        "params": P,
        "matching": {
            "median_mN": mN,
            "median_mA": mA,
            "alphaW": alphaW,
            "alphaLL": alphaLL,
            "aLo": aLo,
            "beta_median": beta_median,
            "beta_fixed": beta_fixed,
        },
    }

    print("Saved figure to:")
    print(f"  {png_path}")
    print(f"  {jpg_path}")

    return out



def run_core_theory_family(P, Adj, cfg):
    dt = P["dt"]
    Tmax = P["Tmax_calc"]
    t_series = np.arange(0.0, Tmax + dt / 2.0, dt)
    nSteps = len(t_series) - 1

    N = P["N"]
    deg = np.asarray(Adj.sum(axis=1)).ravel()
    deg = np.maximum(deg, 1e-20)

 
    if P["gamma_mem"] > 0:
        decayH = np.exp(-P["gamma_mem"] * dt)
        addH = 1.0 - decayH
    else:
        decayH = 0.0
        addH = 1.0


    tauI_max = P["bR"] * (np.log(1.0 / P["epsTail"])) ** (1.0 / P["aR"])
    L_I = int(np.ceil(min(Tmax, tauI_max) / dt) + 1)


    p_rec = weibull_condprob(L_I, dt, P["aR"], P["bR"])
    s_rec = 1.0 - p_rec
    pRec = p_rec.reshape(1, -1)
    sRec = s_rec.reshape(1, -1)

   
    qA = waiting_time_bin_mass(L_I, dt, cfg["dist_name"], cfg["shape"], cfg["betaA"])
    qN = waiting_time_bin_mass(L_I, dt, cfg["dist_name"], cfg["shape"], cfg["betaN"])

    eta_rate_A = renewal_attempt_kernel_from_mass(qA, dt)
    eta_rate_N = renewal_attempt_kernel_from_mass(qN, dt)
    etaA = eta_rate_A
    etaN = eta_rate_N


    rng = np.random.default_rng(P["init_seed"])

    PA = np.zeros(N, dtype=float)
    n_init_p = max(1, int(round(P["init_p"] * N)))
    idx_p = rng.permutation(N)[:n_init_p]
    PA[idx_p] = 1.0

    IA_age = np.zeros((N, L_I), dtype=float)
    IN_age = np.zeros((N, L_I), dtype=float)
    n_init_inf = max(1, int(round(P["init_rho"] * N)))
    init_inf_idx = rng.permutation(N)[:n_init_inf]
    IA_age[init_inf_idx, 0] = PA[init_inf_idx]
    IN_age[init_inf_idx, 0] = 1.0 - PA[init_inf_idx]

    H = np.zeros(N, dtype=float)
    next_update_time = P["behavior_dt"] * rng.random(N)

    rho_vec = np.zeros(nSteps + 1, dtype=float)
    x_vec = np.zeros(nSteps + 1, dtype=float)
    rho_vec[0] = np.mean(np.sum(IA_age, axis=1) + np.sum(IN_age, axis=1))
    x_vec[0] = np.mean(PA)

    t_now = 0.0
    for step in range(nSteps):
        t_end = t_now + dt

        IA_before = np.sum(IA_age, axis=1)
        IN_before = np.sum(IN_age, axis=1)
        I_before = IA_before + IN_before  # kept for semantic consistency

  
        phi_A = cfg_kappaA(cfg) * (IA_age @ etaA)
        phi_N = cfg_kappaN(cfg) * (IN_age @ etaN)
        Phi = phi_A + phi_N

   
        Lambda = Adj @ Phi

  
        if P["gamma_mem"] > 0:
            H = decayH * H + addH * Lambda
        else:
            H = Lambda.copy()
        H = np.maximum(H, 0.0)

       
        SA = np.maximum(0.0, PA - IA_before)
        SN = np.maximum(0.0, (1.0 - PA) - IN_before)

        p_inf_A = 1.0 - np.exp(-P["chiA"] * H * dt)
        p_inf_N = 1.0 - np.exp(-P["chiN"] * H * dt)
        p_inf_A = np.clip(p_inf_A, 0.0, 1.0)
        p_inf_N = np.clip(p_inf_N, 0.0, 1.0)

        newA = SA * p_inf_A
        newN = SN * p_inf_N

        # (6) Recovery + infection-age shift
        IA_surv = IA_age * sRec
        IN_surv = IN_age * sRec

        IA_next = np.zeros_like(IA_age)
        IN_next = np.zeros_like(IN_age)
        IA_next[:, 0] = newA
        IN_next[:, 0] = newN
        if L_I > 1:
            IA_next[:, 1:] = IA_surv[:, :-1]
            IN_next[:, 1:] = IN_surv[:, :-1]

        IA_age = IA_next
        IN_age = IN_next

        IA_after = np.sum(IA_age, axis=1)
        IN_after = np.sum(IN_age, axis=1)
        I_after = IA_after + IN_after

        # (7) Game update
        due = next_update_time <= (t_end + 1e-12)
        if np.any(due):
            neigh_A = Adj @ PA
            neigh_N = deg - neigh_A
            rho_global = np.mean(I_after)
            F_risk = 1.0 / max(1e-5, 1.0 - rho_global)

            pi_N = P["uNN"] * neigh_N + P["uNA"] * neigh_A
            pi_A = (P["uNA"] - P["c"]) * neigh_N + P["uAA"] * neigh_A
            z_N = pi_N
            z_A = pi_A * F_risk

            max_z = np.maximum(z_N, z_A)
            prob_A = np.exp(z_A - max_z) / (
                np.exp(z_N - max_z) + np.exp(z_A - max_z) + 1e-20
            )

            idx_due = np.where(due)[0]
            prob_due = prob_A[idx_due]
            PA[idx_due] = prob_due

            # Repartition infected-age mass by current strategy state
            I_age_total = IA_age[idx_due, :] + IN_age[idx_due, :]
            IA_age[idx_due, :] = I_age_total * prob_due[:, None]
            IN_age[idx_due, :] = I_age_total * (1.0 - prob_due[:, None])

            next_update_time[idx_due] = next_update_time[idx_due] + P["behavior_dt"]

        # (8) Record
        rho_vec[step + 1] = np.mean(np.sum(IA_age, axis=1) + np.sum(IN_age, axis=1))
        x_vec[step + 1] = np.mean(PA)
        t_now = t_end

    theory_out = {
        "t_series": t_series,
        "rho": rho_vec,
        "x": x_vec,
        "cfg": cfg,
    }
    return theory_out


# ============================================================
# Helpers
# ============================================================
def waiting_time_bin_mass(L, dt, dist_name, shape, beta):
    tau0 = np.arange(L) * dt
    tau1 = tau0 + dt

    F0 = waiting_time_cdf(tau0, dist_name, shape, beta)
    F1 = waiting_time_cdf(tau1, dist_name, shape, beta)

    q_mass = F1 - F0
    q_mass = np.maximum(q_mass, 0.0)
    q_mass = np.minimum(q_mass, 1.0)
    return q_mass


def waiting_time_cdf(t, dist_name, shape, beta):
    t = np.maximum(t, 0.0)

    if dist_name == "Weibull":
        alpha = shape
        F = 1.0 - np.exp(-(t / beta) ** alpha)
    elif dist_name == "LogLogistic":
        alpha = shape
        z = (t / beta) ** alpha
        F = z / (1.0 + z)
    elif dist_name == "Lomax":
        a = shape
        F = 1.0 - (1.0 + t / beta) ** (-a)
    else:
        raise ValueError(f"Unknown distribution family: {dist_name}")

    return F


def renewal_attempt_kernel_from_mass(q_mass, dt):
    
    L = len(q_mass)
    eta_mass = np.zeros(L, dtype=float)
    eta_mass[0] = q_mass[0]

    for n in range(1, L):
        conv_sum = np.dot(eta_mass[:n], q_mass[n - 1::-1])
        eta_mass[n] = q_mass[n] + conv_sum

    eta_rate = eta_mass / dt
    return eta_rate


def weibull_condprob(L, dt, alpha, beta):
    tau0 = np.arange(L) * dt
    tau1 = tau0 + dt
    dH = (tau1 / beta) ** alpha - (tau0 / beta) ** alpha
    pcond = -np.expm1(-dH)
    pcond = np.clip(pcond, 0.0, 1.0)
    return pcond


def ER_network(N, k_avg, seed=1):
   
    rng = np.random.default_rng(seed)
    p_edge = k_avg / max(1, N - 1)

    upper = np.triu(rng.random((N, N)) < p_edge, k=1).astype(float)
    A = upper + upper.T

    return sparse.csr_matrix(A)


def compute_joint_steady_time(t, rho, x):
   
    dt = t[1] - t[0]
    tail_window = max(int(round(5.0 / dt)), int(round(0.15 * len(t))))
    idx0 = len(t) - tail_window

    rho_ss = np.mean(rho[idx0:])
    x_ss = np.mean(x[idx0:])

    tol_rho = max(1e-3, 5e-3 * max(rho_ss, 1e-6))
    tol_x = max(1e-3, 5e-3 * max(x_ss, 1e-6))

    for i in range(len(t)):
        cond_rho = np.all(np.abs(rho[i:] - rho_ss) <= tol_rho)
        cond_x = np.all(np.abs(x[i:] - x_ss) <= tol_x)
        if cond_rho and cond_x:
            return t[i]

    return np.nan


def draw_tss_lines(ax, tss, curves, field_name, yl):
    dist_names = ["Weibull", "LogLogistic", "Lomax"]
    xl = ax.get_xlim()

    for dist in dist_names:
        # median-matched: light gray solid
        tm = tss["median_matched"][dist]
        if not np.isnan(tm) and xl[0] <= tm <= xl[1]:
            ym = np.interp(
                tm,
                curves["median_matched"][dist]["t_series"],
                curves["median_matched"][dist][field_name],
            )
            ax.plot(
                [tm, tm],
                [yl[0], ym],
                color=(0.45, 0.45, 0.45),
                linestyle="-",
                linewidth=1.8,
            )

        # fixed-beta: darker gray dashed
        tf = tss["fixed_beta"][dist]
        if not np.isnan(tf) and xl[0] <= tf <= xl[1]:
            yf = np.interp(
                tf,
                curves["fixed_beta"][dist]["t_series"],
                curves["fixed_beta"][dist][field_name],
            )
            ax.plot(
                [tf, tf],
                [yl[0], yf],
                color=(0.35, 0.35, 0.35),
                linestyle="--",
                linewidth=1.6,
            )


def pretty_dist_name(dist):
    if dist == "Weibull":
        return "Weibull"
    elif dist == "LogLogistic":
        return "Log-logistic"
    elif dist == "Lomax":
        return "Shifted Pareto (Lomax)"
    else:
        return dist


def cfg_kappaA(_cfg):
    return 0.5


def cfg_kappaN(_cfg):
    return 1.0


if __name__ == "__main__":
    out = diff_distfamily_rho_x_compare_beta()
    plt.show()
