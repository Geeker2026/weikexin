import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse


def exp5_mechanism_decomposition_aligned_final_theory():
   
    dt = 0.01
    Tmax = 12.0
    t_series = np.arange(0.0, Tmax + dt, dt)

    P = {}
    P["N"] = 1000
    P["k_avg"] = 10

 
    P["aR"] = 2.0
    P["bR"] = 0.5
    P["aI"] = 0.8
    P["betaA"] = 1.2
    P["betaN"] = 1.0

   
    P["kappaN"] = 1.0
    P["kappa_ratio"] = 0.5   # kappaA = kappaN * kappa_ratio
    P["chiA"] = 0.5
    P["chiN"] = 1.0

  
    P["gamma_mem"] = 1.0
    P["uNN"] = 0.1
    P["uNA"] = 0.05
    P["uAA"] = 0.01
    P["c"] = 0.02
    P["behavior_dt"] = 1.0

 
    P["init_rho"] = 0.05
    P["init_p"] = 0.05


    experiments = []

    # 1. Full Model
    experiments.append({
        "name": "Full Model",
        "params_override": {}
    })

    # 2. No Game
    experiments.append({
        "name": "No Game (Fixed Behavior)",
        "params_override": {"no_game": True}
    })

    # 3. Markovian Spread
    mean_tau_A = P["betaA"] * math.gamma(1.0 + 1.0 / P["aI"])
    mean_tau_N = P["betaN"] * math.gamma(1.0 + 1.0 / P["aI"])
    experiments.append({
        "name": "Markovian Spread (alpha_I=1)",
        "params_override": {
            "aI": 1.0,
            "betaA": mean_tau_A,
            "betaN": mean_tau_N
        }
    })

    # 4. Instantaneous Risk
    experiments.append({
        "name": "Instantaneous Risk (gamma->infinity)",
        "params_override": {"gamma_mem": 1e9}
    })

    # 5. Self-interest Only
    experiments.append({
        "name": "Self-interest Only",
        "params_override": {
            "kappa_ratio": 1.0,
            "betaA": P["betaN"]
        }
    })

    # 6. Altruism Only
    experiments.append({
        "name": "Altruism Only",
        "params_override": {
            "chiA": P["chiN"]
        }
    })


    results = {}
    num_exps = len(experiments)


    rng_net = np.random.default_rng(1)
    Adj_Fixed = ER_network(P["N"], P["k_avg"], rng=rng_net)

    for i, exp_cfg in enumerate(experiments, start=1):
        exp_name = exp_cfg["name"]
        print(f"Solving ({i}/{num_exps}): {exp_name} ...")

        CurrentP = P.copy()
        CurrentP.update(exp_cfg["params_override"])

        rho, x = solve_theory_ablation_aligned(dt, Tmax, CurrentP, Adj_Fixed)

        vname = make_valid_name(exp_name)
        results[vname] = {
            "rho": rho,
            "x": x,
            "display_name": exp_name
        }

  
    print("Plotting results...")

    fig, axes = plt.subplots(2, 1, figsize=(10, 9), facecolor="white")
    ax1, ax2 = axes

    cmap = plt.get_cmap("tab10")
    colors = [cmap(i) for i in range(num_exps)]
    linestyles = ['-', '--', ':', '-.', '-', ':']
    linewidths = [2.5] * num_exps


    all_rho = []
    for i, exp_cfg in enumerate(experiments):
        vname = make_valid_name(exp_cfg["name"])
        rr = results[vname]["rho"].reshape(-1)
        all_rho.append(rr)

        ax1.plot(
            t_series,
            rr,
            label=exp_cfg["name"],
            color=colors[i],
            linestyle=linestyles[i],
            linewidth=linewidths[i]
        )

    all_rho_concat = np.concatenate(all_rho)
    ax1.set_title("Mechanism Ablation Study", fontsize=16)
    ax1.set_ylabel(r"Infection Density $\rho(t)$", fontsize=14)
    ax1.set_xlim(0, Tmax)
    ax1.set_ylim(0, min(1.0, 1.15 * np.max(all_rho_concat)))
    ax1.grid(True)
    ax1.legend(loc="lower right", fontsize=10, ncol=2)
    ax1.tick_params(labelsize=12)

 
    all_x = []
    for i, exp_cfg in enumerate(experiments):
        vname = make_valid_name(exp_cfg["name"])
        xx = results[vname]["x"].reshape(-1)
        all_x.append(xx)

        ax2.plot(
            t_series,
            xx,
            label=exp_cfg["name"],
            color=colors[i],
            linestyle=linestyles[i],
            linewidth=linewidths[i]
        )

    all_x_concat = np.concatenate(all_x)
    ax2.set_ylabel(r"Protection Fraction $x(t)$", fontsize=14)
    ax2.set_xlabel(r"Time $t$", fontsize=14)
    ax2.set_xlim(0, Tmax)
    ax2.set_ylim(0, min(1.0, 1.15 * np.max(all_x_concat)))
    ax2.grid(True)
    ax2.tick_params(labelsize=12)

    plt.tight_layout()

    out_dir = Path("AAA")
    out_dir.mkdir(parents=True, exist_ok=True)

    fig.savefig(out_dir / "机制分解.png", dpi=300, bbox_inches="tight")
    fig.savefig(out_dir / "机制分解.jpg", dpi=300, bbox_inches="tight")

    print("\nAll variables have been returned from the function.")
    return results, experiments, P, t_series, Adj_Fixed



def solve_theory_ablation_aligned(dt, Tmax, P, Adj):
    """
    Parameters
    ----------
    dt : float
    Tmax : float
    P : dict
    Adj : scipy.sparse matrix

    Returns
    -------
    rho_series : np.ndarray, shape (nSteps+1,)
    x_series   : np.ndarray, shape (nSteps+1,)
    """

 
    rng = np.random.default_rng(1)

    n_steps = int(np.ceil(Tmax / dt))
    rho_series = np.zeros(n_steps + 1, dtype=float)
    x_series = np.zeros(n_steps + 1, dtype=float)

    kappaA = P["kappaN"] * P["kappa_ratio"]
    kappaN = P["kappaN"]
    game_on = not (P.get("no_game", False) is True)

    deg = np.asarray(Adj.sum(axis=1)).ravel()
    deg = np.maximum(deg, 1e-20)

    # --- Infection-age truncation from recovery survival ---
    eps_tail = 1e-8
    tauI_max = P["bR"] * (np.log(1.0 / eps_tail)) ** (1.0 / P["aR"])
    L_I = int(np.ceil(min(Tmax, tauI_max) / dt)) + 1

    # Recovery conditional probability per dt interval
    p_rec = weibull_condprob(L_I, dt, P["aR"], P["bR"])
    sRec = 1.0 - p_rec
    sRec_row = sRec.reshape(1, -1)

    # Strategy-dependent infection-age kernel eta(tau_I | X)
    eta_rate_A = renewal_attempt_kernel(L_I, dt, P["aI"], P["betaA"])
    eta_rate_N = renewal_attempt_kernel(L_I, dt, P["aI"], P["betaN"])
    etaA = eta_rate_A.reshape(-1)
    etaN = eta_rate_N.reshape(-1)

    # --- Initialization ---
    PA = np.zeros(P["N"], dtype=float)
    num_init_p = max(1, int(np.round(P["init_p"] * P["N"])))
    PA[rng.permutation(P["N"])[:num_init_p]] = 1.0

    IA_age = np.zeros((P["N"], L_I), dtype=float)
    IN_age = np.zeros((P["N"], L_I), dtype=float)

    num_init_inf = max(1, int(np.round(P["init_rho"] * P["N"])))
    init_inf_idx = rng.permutation(P["N"])[:num_init_inf]

    IA_age[init_inf_idx, 0] = PA[init_inf_idx]
    IN_age[init_inf_idx, 0] = 1.0 - PA[init_inf_idx]

    # Memory state H only
    H = np.zeros(P["N"], dtype=float)
    next_update_time = P["behavior_dt"] * rng.random(P["N"])

    rho_series[0] = np.mean(IA_age.sum(axis=1) + IN_age.sum(axis=1))
    x_series[0] = np.mean(PA)

    if P["gamma_mem"] > 1e6:
        decayH = 0.0
        addH = 1.0
    elif P["gamma_mem"] > 0:
        decayH = np.exp(-P["gamma_mem"] * dt)
        addH = 1.0 - decayH
    else:
        decayH = 0.0
        addH = 1.0

    t_now = 0.0

    for step in range(n_steps):
        t_end = t_now + dt

        # ---------------- (1) Current infected masses ----------------
        IA_before = IA_age.sum(axis=1)
        IN_before = IN_age.sum(axis=1)
        I_before = IA_before + IN_before

        # ---------------- (2) Source-side pressure ----------------
        phi_A = kappaA * (IA_age @ etaA)
        phi_N = kappaN * (IN_age @ etaN)
        Phi = phi_A + phi_N

        # ---------------- (3) Spatial aggregation ----------------
        Lambda = Adj @ Phi

        # ---------------- (4) Memory evolution ----------------
        if P["gamma_mem"] > 1e6 or P["gamma_mem"] <= 0:
            H = np.asarray(Lambda).ravel()
        else:
            H = decayH * H + addH * np.asarray(Lambda).ravel()

        H = np.maximum(H, 0.0)

        # ---------------- (5) Infection: NO Jensen correction ----------------
        SA = np.maximum(0.0, PA - IA_before)
        SN = np.maximum(0.0, (1.0 - PA) - IN_before)

        p_inf_A = 1.0 - np.exp(-P["chiA"] * H * dt)
        p_inf_N = 1.0 - np.exp(-P["chiN"] * H * dt)
        p_inf_A = np.clip(p_inf_A, 0.0, 1.0)
        p_inf_N = np.clip(p_inf_N, 0.0, 1.0)

        newA = SA * p_inf_A
        newN = SN * p_inf_N

        # ---------------- (6) Recovery + infection-age shift ----------------
        IA_surv = IA_age * sRec_row
        IN_surv = IN_age * sRec_row

        IA_next = np.zeros((P["N"], L_I), dtype=float)
        IN_next = np.zeros((P["N"], L_I), dtype=float)
        IA_next[:, 0] = newA
        IN_next[:, 0] = newN

        if L_I > 1:
            IA_next[:, 1:] = IA_surv[:, :-1]
            IN_next[:, 1:] = IN_surv[:, :-1]

        IA_age = IA_next
        IN_age = IN_next

        IA_after = IA_age.sum(axis=1)
        IN_after = IN_age.sum(axis=1)
        I_after = IA_after + IN_after

        # ---------------- (7) Game update ----------------
        due = next_update_time <= (t_end + 1e-12)
        if np.any(due):
            if game_on:
                neigh_A = Adj @ PA
                neigh_A = np.asarray(neigh_A).ravel()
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

                # Repartition infection-age mass by CURRENT strategy state
                I_age_total = IA_age[idx_due, :] + IN_age[idx_due, :]
                IA_age[idx_due, :] = I_age_total * prob_due[:, None]
                IN_age[idx_due, :] = I_age_total * (1.0 - prob_due)[:, None]

            next_update_time[due] += P["behavior_dt"]

        # ---------------- (8) Record ----------------
        rho_series[step + 1] = np.mean(IA_age.sum(axis=1) + IN_age.sum(axis=1))
        x_series[step + 1] = np.mean(PA)
        t_now = t_end

    return rho_series, x_series


# ========================================================================
# Helper functions
# ========================================================================
def weibull_condprob(L, dt, alpha, beta):
    tau0 = np.arange(L, dtype=float) * dt
    tau1 = tau0 + dt
    dH = (tau1 / beta) ** alpha - (tau0 / beta) ** alpha
    pcond = -np.expm1(-dH)
    pcond = np.clip(pcond, 0.0, 1.0)
    return pcond


def renewal_attempt_kernel(L, dt, alpha, beta):
    """
    Discrete renewal version of Eq. (10)

      eta(t) = psi(t) + integral_0^t eta(s) psi(t-s) ds

    q_mass(n) = P(T in ((n-1)dt, n dt]) for Weibull waiting-time T
    eta_mass(n) = expected number of attempt events in nth time bin
    eta_rate = eta_mass / dt
    """
    tau0 = np.arange(L, dtype=float) * dt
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


def ER_network(N, k_avg, rng=None):
    """
    MATLAB:
        A = sprand(N, N, k_avg/(N-1));
        A = spones(triu(A,1));
        A = A + A';
    """
    if rng is None:
        rng = np.random.default_rng()

    p = k_avg / (N - 1)

    upper_mask = rng.random((N, N)) < p
    upper_mask = np.triu(upper_mask, k=1)

    rows, cols = np.where(upper_mask)
    data = np.ones(len(rows), dtype=float)

    A_upper = sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    A = A_upper + A_upper.T
    return A.tocsr()


def make_valid_name(name):
    
    s = name.strip()
    s = s.replace(" ", "_")
    s = s.replace("-", "_")
    s = s.replace("(", "")
    s = s.replace(")", "")
    s = s.replace(",", "")
    s = s.replace(".", "")
    s = s.replace("$", "")
    s = s.replace("\\", "")
    s = s.replace("{", "")
    s = s.replace("}", "")
    s = s.replace(">", "gt")
    s = s.replace("<", "lt")
    s = s.replace("=", "eq")
    s = s.replace(":", "_")
    while "__" in s:
        s = s.replace("__", "_")
    return s


if __name__ == "__main__":
    results, experiments, P, t_series, Adj_Fixed = (
        exp5_mechanism_decomposition_aligned_final_theory()
    )

    print("\nDone.")
    print("Experiments:")
    for exp_cfg in experiments:
        print(" -", exp_cfg["name"])

    print("\nReturned keys in results:")
    for k in results.keys():
        print(" -", k)
