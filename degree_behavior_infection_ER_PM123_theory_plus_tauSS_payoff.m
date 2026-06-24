import os
from dataclasses import dataclass, asdict
from typing import List, Dict, Any

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.sparse import csr_matrix


@dataclass
class PayoffModel:
    name: str
    uAA: float
    uNA: float
    uNN: float
    c: float


def degree_behavior_infection_er_pm123_theory_plus_tauss_payoff() -> Dict[str, Any]:
   
    dt = 0.01
    Tmax = 20.0
    t_series = np.arange(0.0, Tmax + dt, dt)
    Tn = len(t_series)


    N = 1000
    k_avg = 10
    p_edge = k_avg / (N - 1)

 
    aR = 2.0
    bR = 0.5


    aI = 0.8
    betaA = 1.2
    betaN = 1.0

  
    kappaA = 0.5
    kappaN = 1.0
    chiA = 0.4
    chiN = 1.0


    gamma_mem = 1.0


    behavior_dt = 1.0

 
    init_rho = 0.05
    init_p = 0.05


    run_reps = 2
    base_seed = 1

  
    min_nodes_per_group = 8


    steady_frac = 0.20


    frac_tauA = 0.50
    tau_tol = 1e-8

   
    tauSS_tol_x = 1e-2
    tauSS_tol_rho = 1e-2


    PM_display = ["PM1", "PM2", "PM3"]
    PM_colors = np.array([
        [0.0000, 0.4470, 0.7410],
        [0.8500, 0.3250, 0.0980],
        [0.4660, 0.6740, 0.1880]
    ])
    PM_markers = ["o", "s", "^"]

    PMs = [
        PayoffModel(name="PM1", uAA=0.01, uNA=0.05, uNN=0.10, c=0.02),
        PayoffModel(name="PM2", uAA=0.05, uNA=0.05, uNN=0.10, c=0.02),
        PayoffModel(name="PM3", uAA=0.10, uNA=0.05, uNN=0.01, c=0.02),
    ]
    numPM = len(PMs)

    print("Running THEORY-aligned degree-behavior-infection experiment on ER network")
    print(f"N={N}, <k>={k_avg:.1f}, dt={dt:.3g}, Tmax={Tmax:.2f}, alpha_I={aI:.2f}, reps={run_reps}")
    print("Bottom solver aligned to theory.txt")
    print("Added outputs: tauSS(k), pi_1(k), pi_0(k)")


    Adj = er_network(N, p_edge, seed=base_seed)
    deg = np.asarray(Adj.sum(axis=1)).ravel()

 
    deg_values_all = np.unique(deg)
    keep_mask = np.zeros_like(deg_values_all, dtype=bool)
    deg_counts_all = np.zeros_like(deg_values_all, dtype=int)

    for ii, kval in enumerate(deg_values_all):
        nk = np.sum(deg == kval)
        deg_counts_all[ii] = nk
        keep_mask[ii] = (nk >= min_nodes_per_group)

    degree_values = deg_values_all[keep_mask]
    degree_counts = deg_counts_all[keep_mask]
    K = len(degree_values)

    if K == 0:
        raise ValueError("No degree groups survived the min_nodes_per_group filter.")

    groups = [np.where(deg == kval)[0] for kval in degree_values]

    ss_start_idx = max(0, int(np.floor((1 - steady_frac) * Tn)))
    ss_idx = np.arange(ss_start_idx, Tn)


    nSteps = Tn - 1
    L_I = nSteps + 1

    p_rec = weibull_condprob(L_I, dt, aR, bR)
    sRec = 1.0 - p_rec
    etaA = renewal_attempt_kernel(L_I, dt, aI, betaA)
    etaN = renewal_attempt_kernel(L_I, dt, aI, betaN)

    if gamma_mem > 0:
        decayH = np.exp(-gamma_mem * dt)
        addH = (1.0 - decayH) / gamma_mem
    else:
        decayH = 0.0
        addH = 1.0


    results: List[Dict[str, Any]] = []

    for pm_idx, pm in enumerate(PMs):
        print(f"  Processing {pm.name} ...")

        xk_all = np.zeros((Tn, K, run_reps))
        rhok_all = np.zeros((Tn, K, run_reps))
        qINk_all = np.zeros((Tn, K, run_reps))
        pi1k_all = np.zeros((Tn, K, run_reps))
        pi0k_all = np.zeros((Tn, K, run_reps))

        xk_ss_rep = np.zeros((run_reps, K))
        rhok_ss_rep = np.zeros((run_reps, K))
        qINk_ss_rep = np.zeros((run_reps, K))
        pi1k_ss_rep = np.zeros((run_reps, K))
        pi0k_ss_rep = np.zeros((run_reps, K))
        tauA_rep = np.full((run_reps, K), np.nan)
        tauSS_rep = np.full((run_reps, K), np.nan)

     
        for rep in range(run_reps):
            rng = np.random.default_rng(base_seed + 1000 * (pm_idx + 1) + (rep + 1))

  
            PA0 = np.zeros(N, dtype=float)
            I0 = np.zeros(N, dtype=float)

            num_init_p = max(1, int(round(init_p * N)))
            num_init_I = max(1, int(round(init_rho * N)))

            idxA0 = rng.choice(N, size=num_init_p, replace=False)
            idxI0 = rng.choice(N, size=num_init_I, replace=False)
            PA0[idxA0] = 1.0
            I0[idxI0] = 1.0

            next_update_time0 = behavior_dt * rng.random(N)

            xk_run, rhok_run, qINk_run, pi1k_run, pi0k_run = run_one_theory_realization(
                Adj=Adj,
                deg=deg,
                groups=groups,
                t_series=t_series,
                dt=dt,
                nSteps=nSteps,
                L_I=L_I,
                PA0=PA0,
                I0=I0,
                next_update_time=next_update_time0.copy(),
                etaA=etaA,
                etaN=etaN,
                sRec=sRec,
                decayH=decayH,
                addH=addH,
                kappaA=kappaA,
                kappaN=kappaN,
                chiA=chiA,
                chiN=chiN,
                gamma_mem=gamma_mem,
                behavior_dt=behavior_dt,
                pm=pm,
            )

            xk_ss_i = np.mean(xk_run[ss_idx, :], axis=0)
            rhok_ss_i = np.mean(rhok_run[ss_idx, :], axis=0)
            qINk_ss_i = np.mean(qINk_run[ss_idx, :], axis=0)
            pi1k_ss_i = np.mean(pi1k_run[ss_idx, :], axis=0)
            pi0k_ss_i = np.mean(pi0k_run[ss_idx, :], axis=0)

            tauA_i = np.full(K, np.nan)
            tauSS_i = np.full(K, np.nan)
            for kk in range(K):
                tauA_i[kk] = compute_tauA_from_series(
                    t_series=t_series,
                    x_series=xk_run[:, kk],
                    x_ss=xk_ss_i[kk],
                    frac_tauA=frac_tauA,
                    tol=tau_tol,
                )

                tauSS_i[kk] = compute_tauSS_from_series(
                    t_series=t_series,
                    x_series=xk_run[:, kk],
                    rho_series=rhok_run[:, kk],
                    x_ss=xk_ss_i[kk],
                    rho_ss=rhok_ss_i[kk],
                    tol_x=tauSS_tol_x,
                    tol_rho=tauSS_tol_rho,
                )

            xk_all[:, :, rep] = xk_run
            rhok_all[:, :, rep] = rhok_run
            qINk_all[:, :, rep] = qINk_run
            pi1k_all[:, :, rep] = pi1k_run
            pi0k_all[:, :, rep] = pi0k_run

            xk_ss_rep[rep, :] = xk_ss_i
            rhok_ss_rep[rep, :] = rhok_ss_i
            qINk_ss_rep[rep, :] = qINk_ss_i
            pi1k_ss_rep[rep, :] = pi1k_ss_i
            pi0k_ss_rep[rep, :] = pi0k_ss_i
            tauA_rep[rep, :] = tauA_i
            tauSS_rep[rep, :] = tauSS_i


        xk_mean = np.mean(xk_all, axis=2)
        rhok_mean = np.mean(rhok_all, axis=2)
        qINk_mean = np.mean(qINk_all, axis=2)
        pi1k_mean = np.mean(pi1k_all, axis=2)
        pi0k_mean = np.mean(pi0k_all, axis=2)

        xk_ss = np.mean(xk_ss_rep, axis=0)
        rhok_ss = np.mean(rhok_ss_rep, axis=0)
        qINk_ss = np.mean(qINk_ss_rep, axis=0)
        pi1k_ss = np.mean(pi1k_ss_rep, axis=0)
        pi0k_ss = np.mean(pi0k_ss_rep, axis=0)
        tauA_k = mean_omit_nan(tauA_rep, axis=0)
        tauSS_k = mean_omit_nan(tauSS_rep, axis=0)

        x_node_ss = np.sum(xk_ss * degree_counts) / np.sum(degree_counts)
        x_stub_ss = np.sum((degree_values * degree_counts) * xk_ss) / np.sum(degree_values * degree_counts)
        delta_x = x_stub_ss - x_node_ss

        result = {
            "name": pm.name,
            "display_name": PM_display[pm_idx],
            "color": PM_colors[pm_idx],
            "marker": PM_markers[pm_idx],
            "payoff": asdict(pm),

            "xk_mean": xk_mean,
            "rhok_mean": rhok_mean,
            "qINk_mean": qINk_mean,
            "pi1k_mean": pi1k_mean,
            "pi0k_mean": pi0k_mean,

            "xk_ss": xk_ss,
            "rhok_ss": rhok_ss,
            "qINk_ss": qINk_ss,
            "pi1k_ss": pi1k_ss,
            "pi0k_ss": pi0k_ss,
            "tauA_k": tauA_k,
            "tauSS_k": tauSS_k,

            "x_node_ss": x_node_ss,
            "x_stub_ss": x_stub_ss,
            "delta_x": delta_x,
        }
        results.append(result)

        print(
            f"    {pm.name} done: x* = {x_node_ss:.4f}, "
            f"x_stub = {x_stub_ss:.4f}, Delta_x = {delta_x:.4f}, "
            f"mean tauSS = {np.nanmean(tauSS_k):.4f}"
        )


    outdir = "AAAA"
    os.makedirs(outdir, exist_ok=True)

    fig = plt.figure(figsize=(12.8, 9.8), facecolor="white")

 
    ax1 = plt.subplot(3, 2, 1)
    for r in results:
        ax1.plot(
            degree_values, r["rhok_ss"],
            color=r["color"], marker=r["marker"], linestyle="-",
            linewidth=1.6, markersize=6, label=r["display_name"]
        )
    ax1.grid(True)
    ax1.set_xlabel("Degree k")
    ax1.set_ylabel(r"$\rho(k)$")
    ax1.set_title("Steady-state infection by degree")
    ax1.legend(loc="best")
    ax1.set_box_aspect(None)


    ax2 = plt.subplot(3, 2, 2)
    for r in results:
        ax2.plot(
            degree_values, r["xk_ss"],
            color=r["color"], marker=r["marker"], linestyle="-",
            linewidth=1.6, markersize=6, label=r["display_name"]
        )
    ax2.grid(True)
    ax2.set_xlabel("Degree k")
    ax2.set_ylabel("x(k)")
    ax2.set_title("Steady-state protection by degree")
    ax2.legend(loc="best")

  
    ax3 = plt.subplot(3, 2, 3)
    for r in results:
        ax3.plot(
            degree_values, r["tauA_k"],
            color=r["color"], marker=r["marker"], linestyle="-",
            linewidth=1.6, markersize=6, label=r["display_name"]
        )
    ax3.grid(True)
    ax3.set_xlabel("Degree k")
    ax3.set_ylabel(r"$T_A(k)$")
    ax3.set_title(f"Protection response time by degree ({100 * frac_tauA:.0f}% rise)")
    ax3.legend(loc="best")


    ax4 = plt.subplot(3, 2, 4)
    for r in results:
        ax4.plot(
            degree_values, r["tauSS_k"],
            color=r["color"], marker=r["marker"], linestyle="-",
            linewidth=1.6, markersize=6, label=r["display_name"]
        )
    ax4.grid(True)
    ax4.set_xlabel("Degree k")
    ax4.set_ylabel(r"$T_{SS}(k)$")
    ax4.set_title(r"$\rho$ and x arrival time to steady state by degree")
    ax4.legend(loc="best")


    ax5 = plt.subplot(3, 2, 5)
    for r in results:
        ax5.plot(
            degree_values, r["qINk_ss"],
            color=r["color"], marker=r["marker"], linestyle="-",
            linewidth=1.6, markersize=6, label=r["display_name"]
        )
    ax5.grid(True)
    ax5.set_xlabel("Degree k")
    ax5.set_ylabel(r"$q_{IN}(k)$")
    ax5.set_title("Steady-state I-N mass by degree")
    ax5.legend(loc="best")


    ax6 = plt.subplot(3, 2, 6)
    pm_handles = []
    for r in results:
        h, = ax6.plot(
            degree_values, r["pi1k_ss"],
            color=r["color"], marker=r["marker"], linestyle="-",
            linewidth=1.6, markersize=6, label=r["display_name"]
        )
        pm_handles.append(h)

        ax6.plot(
            degree_values, r["pi0k_ss"],
            color=r["color"], marker=r["marker"], linestyle="--",
            linewidth=1.4, markersize=5
        )

    h_pi1 = Line2D([0], [0], color="k", linestyle="-", linewidth=1.6, label=r"$\pi_1$")
    h_pi0 = Line2D([0], [0], color="k", linestyle="--", linewidth=1.4, label=r"$\pi_0$")

    ax6.grid(True)
    ax6.set_xlabel("Degree k")
    ax6.set_ylabel(r"$\pi(k)$")
    ax6.set_title("Steady-state payoff by degree")
    ax6.legend(handles=pm_handles + [h_pi1, h_pi0], loc="best")

    delta_summary = (
        r"$\Delta_x = x_{stub}-x^*$: "
        f"PM1 {results[0]['delta_x']:.4f}, "
        f"PM2 {results[1]['delta_x']:.4f}, "
        f"PM3 {results[2]['delta_x']:.4f}"
    )

    fig.suptitle(
        "GSRT-nSIS on ER network: degree-resolved experiment (PM1 / PM2 / PM3)\n"
        f"theory-aligned solver,  α_I = {aI},  N = {N},  <k> = {k_avg},  reps = {run_reps},  {delta_summary}",
        fontsize=13
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    png_path = os.path.join(outdir, "degree_behavior_ER_PM123_theory_plus_tauSS_payoff1.png")
    jpg_path = os.path.join(outdir, "degree_behavior_ER_PM123_theory_plus_tauSS_payoff1.jpg")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(jpg_path, dpi=300, bbox_inches="tight")


    out = {
        "t_series": t_series,
        "Adj": Adj,
        "deg": deg,
        "degree_values": degree_values,
        "degree_counts": degree_counts,
        "groups": groups,
        "results": results,
        "figure_handle": fig,
        "figure_paths": {
            "png_path": png_path,
            "jpg_path": jpg_path,
        },
        "params": {
            "dt": dt,
            "Tmax": Tmax,
            "N": N,
            "k_avg": k_avg,
            "p_edge": p_edge,
            "aR": aR,
            "bR": bR,
            "aI": aI,
            "betaA": betaA,
            "betaN": betaN,
            "kappaA": kappaA,
            "kappaN": kappaN,
            "chiA": chiA,
            "chiN": chiN,
            "gamma_mem": gamma_mem,
            "behavior_dt": behavior_dt,
            "init_rho": init_rho,
            "init_p": init_p,
            "run_reps": run_reps,
            "base_seed": base_seed,
            "steady_frac": steady_frac,
            "frac_tauA": frac_tauA,
            "tau_tol": tau_tol,
            "tauSS_tol_x": tauSS_tol_x,
            "tauSS_tol_rho": tauSS_tol_rho,
            "min_nodes_per_group": min_nodes_per_group,
            "PMs": [asdict(pm) for pm in PMs],
        }
    }

    return out


def run_one_theory_realization(
    Adj: csr_matrix,
    deg: np.ndarray,
    groups: List[np.ndarray],
    t_series: np.ndarray,
    dt: float,
    nSteps: int,
    L_I: int,
    PA0: np.ndarray,
    I0: np.ndarray,
    next_update_time: np.ndarray,
    etaA: np.ndarray,
    etaN: np.ndarray,
    sRec: np.ndarray,
    decayH: float,
    addH: float,
    kappaA: float,
    kappaN: float,
    chiA: float,
    chiN: float,
    gamma_mem: float,
    behavior_dt: float,
    pm: PayoffModel,
):
    N = len(PA0)
    K = len(groups)
    Tn = len(t_series)

    # Infection-age masses
    IA_age = np.zeros((N, L_I), dtype=float)
    IN_age = np.zeros((N, L_I), dtype=float)
    IA_age[:, 0] = PA0 * I0
    IN_age[:, 0] = (1.0 - PA0) * I0

   
    PA = PA0.copy()

  
    H = np.zeros(N, dtype=float)

    xk_run = np.zeros((Tn, K), dtype=float)
    rhok_run = np.zeros((Tn, K), dtype=float)
    qINk_run = np.zeros((Tn, K), dtype=float)
    pi1k_run = np.zeros((Tn, K), dtype=float)
    pi0k_run = np.zeros((Tn, K), dtype=float)


    xk_run[0], rhok_run[0], qINk_run[0], pi1k_run[0], pi0k_run[0] = \
        compute_degree_metrics_theory(PA, IA_age, IN_age, groups, Adj, deg, pm)

    t_now = 0.0
    for step in range(nSteps):
        t_end = t_now + dt


        IA_before = np.sum(IA_age, axis=1)
        IN_before = np.sum(IN_age, axis=1)

    
        phi_A = kappaA * (IA_age @ etaA)
        phi_N = kappaN * (IN_age @ etaN)
        Phi = phi_A + phi_N

     
        Lambda = np.asarray(Adj @ Phi).ravel()

 
        if gamma_mem > 0:
            H = decayH * H + addH * Lambda
        else:
            H = Lambda.copy()
        H = np.maximum(H, 0.0)

 
        SA = np.maximum(0.0, PA - IA_before)
        SN = np.maximum(0.0, (1.0 - PA) - IN_before)

        p_inf_A = 1.0 - np.exp(-chiA * H * dt)
        p_inf_N = 1.0 - np.exp(-chiN * H * dt)
        p_inf_A = np.clip(p_inf_A, 0.0, 1.0)
        p_inf_N = np.clip(p_inf_N, 0.0, 1.0)

        newA = SA * p_inf_A
        newN = SN * p_inf_N

   
        IA_surv = IA_age * sRec[np.newaxis, :]
        IN_surv = IN_age * sRec[np.newaxis, :]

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

    
        due = (next_update_time <= t_end + 1e-12)
        if np.any(due):
            z_A, z_N = compute_node_strategy_utilities(PA, I_after, Adj, deg, pm)

            max_z = np.maximum(z_N, z_A)
            prob_A = np.exp(z_A - max_z) / (
                np.exp(z_N - max_z) + np.exp(z_A - max_z) + 1e-20
            )

            idx_due = np.where(due)[0]
            prob_due = prob_A[idx_due]
            PA[idx_due] = prob_due

            # Repartition infected-age mass according to current PA
            I_age_total = IA_age[idx_due, :] + IN_age[idx_due, :]
            IA_age[idx_due, :] = I_age_total * prob_due[:, None]
            IN_age[idx_due, :] = I_age_total * (1.0 - prob_due)[:, None]

            next_update_time[idx_due] = next_update_time[idx_due] + behavior_dt

    
        (
            xk_run[step + 1],
            rhok_run[step + 1],
            qINk_run[step + 1],
            pi1k_run[step + 1],
            pi0k_run[step + 1],
        ) = compute_degree_metrics_theory(PA, IA_age, IN_age, groups, Adj, deg, pm)

        t_now = t_end

    return xk_run, rhok_run, qINk_run, pi1k_run, pi0k_run



def compute_degree_metrics_theory(
    PA: np.ndarray,
    IA_age: np.ndarray,
    IN_age: np.ndarray,
    groups: List[np.ndarray],
    Adj: csr_matrix,
    deg: np.ndarray,
    pm: PayoffModel,
):
    K = len(groups)
    xk = np.zeros(K, dtype=float)
    rhok = np.zeros(K, dtype=float)
    qINk = np.zeros(K, dtype=float)
    pi1k = np.zeros(K, dtype=float)
    pi0k = np.zeros(K, dtype=float)

    I = np.sum(IA_age, axis=1) + np.sum(IN_age, axis=1)
    IN = np.sum(IN_age, axis=1)

    pi1_node, pi0_node = compute_node_strategy_utilities(PA, I, Adj, deg, pm)

    for kk, idx in enumerate(groups):
        xk[kk] = np.mean(PA[idx])
        rhok[kk] = np.mean(I[idx])
        qINk[kk] = np.mean(IN[idx])
        pi1k[kk] = np.mean(pi1_node[idx])
        pi0k[kk] = np.mean(pi0_node[idx])

    return xk, rhok, qINk, pi1k, pi0k


def compute_node_strategy_utilities(
    PA: np.ndarray,
    I: np.ndarray,
    Adj: csr_matrix,
    deg: np.ndarray,
    pm: PayoffModel,
):
    neigh_A = np.asarray(Adj @ PA).ravel()
    neigh_N = deg - neigh_A

    rho_global = np.mean(I)
    F_risk = 1.0 / max(1e-5, 1.0 - rho_global)

    pi0_node = pm.uNN * neigh_N + pm.uNA * neigh_A
    pi1_node = ((pm.uNA - pm.c) * neigh_N + pm.uAA * neigh_A) * F_risk

    return pi1_node, pi0_node


def compute_tauA_from_series(
    t_series: np.ndarray,
    x_series: np.ndarray,
    x_ss: float,
    frac_tauA: float,
    tol: float,
):
    x0 = x_series[0]
    dx = x_ss - x0

    if dx <= tol:
        return np.nan

    target = x0 + frac_tauA * dx
    hit = np.where(x_series >= target)[0]

    if len(hit) == 0:
        return np.nan
    return t_series[hit[0]]


def compute_tauSS_from_series(
    t_series: np.ndarray,
    x_series: np.ndarray,
    rho_series: np.ndarray,
    x_ss: float,
    rho_ss: float,
    tol_x: float,
    tol_rho: float,
):
    ok = (np.abs(x_series - x_ss) <= tol_x) & (np.abs(rho_series - rho_ss) <= tol_rho)

    for ii in range(len(t_series)):
        if np.all(ok[ii:]):
            return t_series[ii]
    return np.nan


def mean_omit_nan(X: np.ndarray, axis: int = 0):
    return np.nanmean(X, axis=axis)


def weibull_condprob(L: int, dt: float, alpha: float, beta: float):
    tau0 = np.arange(L) * dt
    tau1 = tau0 + dt
    dH = (tau1 / beta) ** alpha - (tau0 / beta) ** alpha
    pcond = -np.expm1(-dH)
    return np.clip(pcond, 0.0, 1.0)


def renewal_attempt_kernel(L: int, dt: float, alpha: float, beta: float):
    
    tau0 = np.arange(L) * dt
    tau1 = tau0 + dt

    surv0 = np.exp(-((tau0 / beta) ** alpha))
    surv1 = np.exp(-((tau1 / beta) ** alpha))
    q_mass = surv0 - surv1
    q_mass = np.maximum(q_mass, 0.0)

    eta_mass = np.zeros(L, dtype=float)
    eta_mass[0] = q_mass[0]
    for n in range(1, L):
        conv_sum = 0.0
        for m in range(n):
            conv_sum += eta_mass[m] * q_mass[n - 1 - m]
        eta_mass[n] = q_mass[n] + conv_sum

    eta_rate = eta_mass / dt
    return eta_rate


def er_network(N: int, p_edge: float, seed: int | None = None) -> csr_matrix:
    rng = np.random.default_rng(seed)
    upper = (rng.random((N, N)) < p_edge)
    upper = np.triu(upper, k=1).astype(float)
    A = upper + upper.T
    return csr_matrix(A)


if __name__ == "__main__":
    out = degree_behavior_infection_er_pm123_theory_plus_tauss_payoff()
    print("Done.")
    print("Saved figure to:")
    print(" ", out["figure_paths"]["png_path"])
    print(" ", out["figure_paths"]["jpg_path"])
