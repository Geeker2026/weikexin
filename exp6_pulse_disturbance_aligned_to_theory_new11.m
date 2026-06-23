import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse


def exp6_pulse_disturbance_aligned_to_theory_new11():
  
    dt = 0.01
    Tmax = 40.0
    n_steps = int(np.ceil(Tmax / dt))
    t_series = np.arange(n_steps + 1) * dt


    T_early_step = 3.0
    T_steady_start = 20.0
    T_pulse_duration = 5.0
    T_steady_pulse_end = T_steady_start + T_pulse_duration

   
    pulse_kappaN_factor = 2.0
    pulse_c_factor = 3.0

  
    N = 1000
    k_avg = 10
    aR = 2.0
    bR = 0.5
    aI = 0.8
    betaA = 1.2
    betaN = 1.0

    kappaN_base = 1.0
    kappa_ratio = 0.5
    kappaA_base = kappa_ratio * kappaN_base

    chiA = 0.4
    chiN = 1.0
    gamma_mem = 1.0
    behavior_dt = 1.0
    eps_tail = 1e-8

   
    init_rho = 0.05
    init_p = 0.05

    
    PMs = [
        {
            "name": "PM1 (Prisoner's Dilemma)",
            "uAA": 0.01,
            "uNA": 0.05,
            "uNN": 0.10,
            "c": 0.02,
        },
        {
            "name": "PM2 (Intermediate)",
            "uAA": 0.05,
            "uNA": 0.05,
            "uNN": 0.10,
            "c": 0.01,
        },
        {
            "name": "PM3 (Coordination)",
            "uAA": 0.10,
            "uNA": 0.05,
            "uNN": 0.01,
            "c": 0.01,
        },
    ]

 
    rng = np.random.default_rng(1)

    Adj = ER_network(N, k_avg, rng)
    deg = np.asarray(Adj.sum(axis=1)).ravel()
    deg = np.maximum(deg, 1e-20)

    print(f"Theory engine initialized. N={N}, <k>={k_avg:.1f}")

    all_results = {
        "t_series": t_series,
        "PM_results": []
    }


    for pm_idx, current_pm in enumerate(PMs, start=1):
        print(f"\nProcessing {current_pm['name']} ...")

        uAA = current_pm["uAA"]
        uNA = current_pm["uNA"]
        uNN = current_pm["uNN"]
        c_base = current_pm["c"]

        kappaN_high = kappaN_base * pulse_kappaN_factor
        kappaA_high = kappa_ratio * kappaN_high
        c_high = c_base * pulse_c_factor

        P_stat = {
            "N": N,
            "deg": deg,
            "Adj": Adj,
            "dt": dt,
            "Tmax": Tmax,
            "aR": aR,
            "bR": bR,
            "aI": aI,
            "betaA": betaA,
            "betaN": betaN,
            "chiA": chiA,
            "chiN": chiN,
            "gamma_mem": gamma_mem,
            "uNN": uNN,
            "uNA": uNA,
            "uAA": uAA,
            "behavior_dt": behavior_dt,
            "epsTail": eps_tail,
        }

        print("  Calculating scenarios...")

        # [1] Baseline
        R_base, X_base = solve_theory_scenario_aligned(
            P_stat, init_rho, init_p,
            0.0, 0.0,
            kappaA_base, kappaN_base, c_base,
            0.0, 0.0, 0.0,
            rng
        )

        # [2] Holiday Temp
        R_hol_temp, X_hol_temp = solve_theory_scenario_aligned(
            P_stat, init_rho, init_p,
            T_steady_start, T_steady_pulse_end,
            kappaA_base, kappaN_base, c_base,
            kappaA_high, kappaN_high, c_base,
            rng
        )

        # [3] Fatigue Temp
        R_fat_temp, X_fat_temp = solve_theory_scenario_aligned(
            P_stat, init_rho, init_p,
            T_steady_start, T_steady_pulse_end,
            kappaA_base, kappaN_base, c_base,
            kappaA_base, kappaN_base, c_high,
            rng
        )

        # [4] Holiday Perm Early
        R_hol_early, X_hol_early = solve_theory_scenario_aligned(
            P_stat, init_rho, init_p,
            T_early_step, Tmax + 1.0,
            kappaA_base, kappaN_base, c_base,
            kappaA_high, kappaN_high, c_base,
            rng
        )

        # [5] Fatigue Perm Early
        R_fat_early, X_fat_early = solve_theory_scenario_aligned(
            P_stat, init_rho, init_p,
            T_early_step, Tmax + 1.0,
            kappaA_base, kappaN_base, c_base,
            kappaA_base, kappaN_base, c_high,
            rng
        )

        # [6] Holiday Perm Steady
        R_hol_steady, X_hol_steady = solve_theory_scenario_aligned(
            P_stat, init_rho, init_p,
            T_steady_start, Tmax + 1.0,
            kappaA_base, kappaN_base, c_base,
            kappaA_high, kappaN_high, c_base,
            rng
        )

        # [7] Fatigue Perm Steady
        R_fat_steady, X_fat_steady = solve_theory_scenario_aligned(
            P_stat, init_rho, init_p,
            T_steady_start, Tmax + 1.0,
            kappaA_base, kappaN_base, c_base,
            kappaA_base, kappaN_base, c_high,
            rng
        )

      
        pm_result = {
            "name": current_pm["name"],
            "baseline": {"R": R_base, "X": X_base},
            "holiday_temp": {"R": R_hol_temp, "X": X_hol_temp},
            "fatigue_temp": {"R": R_fat_temp, "X": X_fat_temp},
            "holiday_early": {"R": R_hol_early, "X": X_hol_early},
            "fatigue_early": {"R": R_fat_early, "X": X_fat_early},
            "holiday_steady": {"R": R_hol_steady, "X": X_hol_steady},
            "fatigue_steady": {"R": R_fat_steady, "X": X_fat_steady},
        }
        all_results["PM_results"].append(pm_result)

        
        print(f"  Plotting results for {current_pm['name']}...")

        fig, axes = plt.subplots(2, 2, figsize=(12, 8), facecolor="white")

        col_base = (0.2, 0.2, 0.2)
        col_temp = (0.0, 0.5, 0.0)
        col_perm_early = (1.0, 0.6, 0.0)
        col_perm_steady = (0.8, 0.0, 0.0)
        col_shadow = (0.92, 0.92, 0.92)
        col_pulse_line = (0.35, 0.35, 0.35)

      
        ax = axes[0, 0]
        ax.grid(True)
        ax.set_axisbelow(True)

        all_R_hol = np.concatenate([
            R_base, R_hol_temp, R_hol_early, R_hol_steady
        ])
        y_max = max(float(np.max(all_R_hol)) * 1.1, 1e-8)
        ax.set_ylim(0, y_max)

        ax.axvspan(T_steady_start, T_steady_pulse_end, color=col_shadow, alpha=0.5)
        ax.axvline(T_early_step, linestyle="--", color=col_pulse_line, linewidth=1.6)
        ax.axvline(T_steady_start, linestyle="--", color=col_pulse_line, linewidth=1.6)

        p1, = ax.plot(t_series, R_base, color=col_base, linewidth=2, label="Baseline")
        p2, = ax.plot(t_series, R_hol_temp, "--", color=col_temp, linewidth=2, label="Temp Pulse (Steady)")
        p3, = ax.plot(t_series, R_hol_early, "-.", color=col_perm_early, linewidth=2, label="Perm Step (Early)")
        p4, = ax.plot(t_series, R_hol_steady, ":", color=col_perm_steady, linewidth=3, label="Perm Step (Steady)")

        ax.set_ylabel(r"Infection $\rho(t)$", fontsize=12)
        ax.set_title("Scenario A: Holiday Gathering (Increased κ)", fontsize=12, fontweight="bold")
        ax.legend(handles=[p1, p2, p3, p4], loc="best", fontsize=9)

        
        ax = axes[1, 0]
        ax.grid(True)
        ax.set_axisbelow(True)

        all_X_hol = np.concatenate([
            X_base, X_hol_temp, X_hol_early, X_hol_steady
        ])
        y_max = max(float(np.max(all_X_hol)) * 1.1, 1e-8)
        ax.set_ylim(0, y_max)

        ax.axvspan(T_steady_start, T_steady_pulse_end, color=col_shadow, alpha=0.5)
        ax.axvline(T_early_step, linestyle="--", color=col_pulse_line, linewidth=1.6)
        ax.axvline(T_steady_start, linestyle="--", color=col_pulse_line, linewidth=1.6)

        ax.plot(t_series, X_base, color=col_base, linewidth=2)
        ax.plot(t_series, X_hol_temp, "--", color=col_temp, linewidth=2)
        ax.plot(t_series, X_hol_early, "-.", color=col_perm_early, linewidth=2)
        ax.plot(t_series, X_hol_steady, ":", color=col_perm_steady, linewidth=3)

        ax.set_ylabel(r"Adoption $x(t)$", fontsize=12)
        ax.set_xlabel("Time", fontsize=12)

       
        ax = axes[0, 1]
        ax.grid(True)
        ax.set_axisbelow(True)

        all_R_fat = np.concatenate([
            R_base, R_fat_temp, R_fat_early, R_fat_steady
        ])
        y_max = max(float(np.max(all_R_fat)) * 1.1, 1e-8)
        ax.set_ylim(0, y_max)

        ax.axvspan(T_steady_start, T_steady_pulse_end, color=col_shadow, alpha=0.5)
        ax.axvline(T_early_step, linestyle="--", color=col_pulse_line, linewidth=1.6)
        ax.axvline(T_steady_start, linestyle="--", color=col_pulse_line, linewidth=1.6)

        ax.plot(t_series, R_base, color=col_base, linewidth=2)
        ax.plot(t_series, R_fat_temp, "--", color=col_temp, linewidth=2)
        ax.plot(t_series, R_fat_early, "-.", color=col_perm_early, linewidth=2)
        ax.plot(t_series, R_fat_steady, ":", color=col_perm_steady, linewidth=3)

        ax.set_ylabel(r"Infection $\rho(t)$", fontsize=12)
        ax.set_title("Scenario B: Protection Fatigue (Increased Cost c)", fontsize=12, fontweight="bold")

      
        ax = axes[1, 1]
        ax.grid(True)
        ax.set_axisbelow(True)

        all_X_fat = np.concatenate([
            X_base, X_fat_temp, X_fat_early, X_fat_steady
        ])
        y_max = max(float(np.max(all_X_fat)) * 1.1, 1e-8)
        ax.set_ylim(0, y_max)

        ax.axvspan(T_steady_start, T_steady_pulse_end, color=col_shadow, alpha=0.5)
        ax.axvline(T_early_step, linestyle="--", color=col_pulse_line, linewidth=1.6)
        ax.axvline(T_steady_start, linestyle="--", color=col_pulse_line, linewidth=1.6)

        ax.plot(t_series, X_base, color=col_base, linewidth=2)
        ax.plot(t_series, X_fat_temp, "--", color=col_temp, linewidth=2)
        ax.plot(t_series, X_fat_early, "-.", color=col_perm_early, linewidth=2)
        ax.plot(t_series, X_fat_steady, ":", color=col_perm_steady, linewidth=3)

        ax.set_ylabel(r"Adoption $x(t)$", fontsize=12)
        ax.set_xlabel("Time", fontsize=12)

        fig.suptitle(
            f"System Resilience vs. Regime Shift ({current_pm['name']})",
            fontsize=16,
            fontweight="bold"
        )

        fig.tight_layout(rect=[0, 0, 1, 0.96])

        #
        fig.savefig(f"PulseDisturbance_PM{pm_idx}_aligned_to_theory_code1.png", dpi=300)
        fig.savefig(f"PulseDisturbance_PM{pm_idx}_aligned_to_theory_code1.jpg", dpi=300)
        plt.close(fig)

    return all_results




def solve_theory_scenario_aligned(
    P,
    init_rho,
    init_p,
    t_mod_start,
    t_mod_end,
    kB_A,
    kB_N,
    c_base,
    kP_A,
    kP_N,
    c_pulse,
    rng=None
):
    if rng is None:
        rng = np.random.default_rng()

    # ---- Unpack ----
    dt = P["dt"]
    Tmax = P["Tmax"]
    N = P["N"]
    deg = P["deg"]
    Adj = P["Adj"]

    aR = P["aR"]
    bR = P["bR"]
    aI = P["aI"]
    betaA = P["betaA"]
    betaN = P["betaN"]

    chiA = P["chiA"]
    chiN = P["chiN"]
    gamma_mem = P["gamma_mem"]

    uNN = P["uNN"]
    uNA = P["uNA"]
    uAA = P["uAA"]
    behavior_dt = P["behavior_dt"]
    eps_tail = P["epsTail"]

    n_steps = int(np.ceil(Tmax / dt))

    
    tauI_max = bR * (np.log(1.0 / eps_tail)) ** (1.0 / aR)
    L_I = int(np.ceil(min(Tmax, tauI_max) / dt)) + 1

    p_rec = weibull_condprob(L_I, dt, aR, bR)
    s_rec = 1.0 - p_rec

    eta_rate_A = renewal_attempt_kernel(L_I, dt, aI, betaA)
    eta_rate_N = renewal_attempt_kernel(L_I, dt, aI, betaN)
    etaA = eta_rate_A
    etaN = eta_rate_N


    if gamma_mem > 0:
        decayH = np.exp(-gamma_mem * dt)
        addH = 1.0 - decayH
    else:
        decayH = 0.0
        addH = 1.0

    
    PA = np.zeros(N, dtype=float)
    num_init_p = max(1, int(np.round(init_p * N)))
    PA[rng.permutation(N)[:num_init_p]] = 1.0

    IA_age = np.zeros((N, L_I), dtype=float)
    IN_age = np.zeros((N, L_I), dtype=float)

    num_init_inf = max(1, int(np.round(init_rho * N)))
    init_inf_idx = rng.permutation(N)[:num_init_inf]
    IA_age[init_inf_idx, 0] = PA[init_inf_idx]
    IN_age[init_inf_idx, 0] = 1.0 - PA[init_inf_idx]

    H = np.zeros(N, dtype=float)
    next_update_time = behavior_dt * rng.random(N)

    rho_res = np.zeros(n_steps + 1, dtype=float)
    x_res = np.zeros(n_steps + 1, dtype=float)
    rho_res[0] = np.mean(IA_age.sum(axis=1) + IN_age.sum(axis=1))
    x_res[0] = np.mean(PA)

    t_now = 0.0
    sRec = s_rec.reshape(1, -1)

    for step in range(n_steps):
        t_end = t_now + dt

       
        if (t_now >= t_mod_start) and (t_now < t_mod_end):
            cur_kA = kP_A
            cur_kN = kP_N
            cur_c = c_pulse
        else:
            cur_kA = kB_A
            cur_kN = kB_N
            cur_c = c_base

      
        IA_before = IA_age.sum(axis=1)
        IN_before = IN_age.sum(axis=1)
        I_before = IA_before + IN_before

        
        phi_A = cur_kA * (IA_age @ etaA)
        phi_N = cur_kN * (IN_age @ etaN)
        Phi = phi_A + phi_N

       
        Lambda = Adj @ Phi

       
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

       
        IA_surv = IA_age * sRec
        IN_surv = IN_age * sRec

        IA_next = np.zeros((N, L_I), dtype=float)
        IN_next = np.zeros((N, L_I), dtype=float)

        IA_next[:, 0] = newA
        IN_next[:, 0] = newN

        if L_I > 1:
            IA_next[:, 1:] = IA_surv[:, :-1]
            IN_next[:, 1:] = IN_surv[:, :-1]

        IA_age = IA_next
        IN_age = IN_next

        I_after = IA_age.sum(axis=1) + IN_age.sum(axis=1)

       
        due = next_update_time <= (t_end + 1e-12)
        if np.any(due):
            neigh_A = Adj @ PA
            neigh_N = deg - neigh_A

            rho_global = np.mean(I_after)
            F_risk = 1.0 / max(1e-5, 1.0 - rho_global)

            pi_N = uNN * neigh_N + uNA * neigh_A
            pi_A = (uNA - cur_c) * neigh_N + uAA * neigh_A

            z_N = pi_N
            z_A = pi_A * F_risk

            max_z = np.maximum(z_N, z_A)
            prob_A = np.exp(z_A - max_z) / (
                np.exp(z_N - max_z) + np.exp(z_A - max_z) + 1e-20
            )

            idx_due = np.where(due)[0]
            prob_due = prob_A[idx_due]
            PA[idx_due] = prob_due

          
            I_age_total = IA_age[idx_due, :] + IN_age[idx_due, :]
            IA_age[idx_due, :] = I_age_total * prob_due[:, None]
            IN_age[idx_due, :] = I_age_total * (1.0 - prob_due)[:, None]

            next_update_time[idx_due] += behavior_dt

     
        rho_res[step + 1] = np.mean(IA_age.sum(axis=1) + IN_age.sum(axis=1))
        x_res[step + 1] = np.mean(PA)

        t_now = t_end

    return rho_res, x_res




def weibull_condprob(L, dt, alpha, beta):
    tau0 = np.arange(L, dtype=float) * dt
    tau1 = tau0 + dt
    dH = (tau1 / beta) ** alpha - (tau0 / beta) ** alpha
    pcond = -np.expm1(-dH)
    pcond = np.clip(pcond, 0.0, 1.0)
    return pcond


def renewal_attempt_kernel(L, dt, alpha, beta):
   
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
    
    if rng is None:
        rng = np.random.default_rng()

    p = k_avg / N

    upper_mask = rng.random((N, N)) < p
    upper_mask = np.triu(upper_mask, k=1)

    rows, cols = np.where(upper_mask)
    data = np.ones(len(rows), dtype=float)

    A_upper = sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    A = A_upper + A_upper.T
    return A.tocsr()


if __name__ == "__main__":
    results = exp6_pulse_disturbance_aligned_to_theory_new11()
    print("\nDone.")
    print("Available PM cases:")
    for item in results["PM_results"]:
        print(" -", item["name"])
```
