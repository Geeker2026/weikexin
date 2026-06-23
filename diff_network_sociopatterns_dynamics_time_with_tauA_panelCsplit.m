import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse


def diff_network_sociopatterns_dynamics_time_with_tauA_panelCsplit(data_file=None):
   
    if data_file is None or data_file == "":
        data_file = "thiers_2012.csv"

   
    params = {}

    
    params["dt"] = 0.01
    params["Tmax"] = 20.0
    params["nSteps"] = int(np.ceil(params["Tmax"] / params["dt"]))
    params["t_series"] = np.arange(params["nSteps"] + 1, dtype=float) * params["dt"]
    params["Tn"] = len(params["t_series"])
    params["steady_frac"] = 0.20

    
    params["aR"] = 2.0
    params["bR"] = 0.5

    params["betaA"] = 1.2
    params["betaN"] = 1.0

  
    params["kappaA"] = 0.5
    params["kappaN"] = 1.0
    params["chiA"] = 0.4
    params["chiN"] = 1.0
    params["gamma_mem"] = 1.0

   
    params["behavior_dt"] = 1.0

  
    params["init_rho"] = 0.05
    params["init_p"] = 0.05

    # PM1 payoff
    params["payoff"] = {
        "name": "PM1",
        "uAA": 0.01,
        "uNA": 0.05,
        "uNN": 0.10,
        "c": 0.02,
    }

   
    params["epsTail"] = 1e-8

    params["num_syn_networks"] = 10
    params["num_theory_reps_syn"] = 10
    params["num_theory_reps_real"] = 100
    params["base_seed"] = 20260418

  
    params["p_rewire_WS"] = 0.10

    params["ss_abs_tol_rho"] = 1e-3
    params["ss_abs_tol_x"] = 1e-3
    params["ss_rel_tol"] = 0.005
    params["ss_window_time"] = 1.0

   
    params["tauA_frac"] = 0.50
    params["tauA_tol"] = 1e-10


    params["save_dir"] = "四月实验结果图"
    params["save_name"] = "diff_network_sociopatterns_dynamics_time_tauA_panelCsplit"

  
    params["zoom_window_time"] = 5.0
    params["inset_pad_frac_rho"] = 0.12
    params["inset_pad_frac_x"] = 0.12
    params["inset_min_span_rho"] = 0.012
    params["inset_min_span_x"] = 0.010

    print("=" * 60)
    print("GSRT-nSIS on matched ER / BA / WS / SocioPatterns")
    print("Theory-only dynamics | bottom solver aligned to theory代码.txt")
    print(f"Data file: {data_file}")
    print("=" * 60)

   
    socio = read_sociopatterns_static_binary(data_file)
    As = socio["A"]
    Ns = socio["N"]
    Es = socio["E"]
    k_avg_s = socio["k_avg"]

    print("SocioPatterns static aggregation finished.")
    print(f"  N_s    = {Ns}")
    print(f"  E_s    = {Es}")
    print(f"  <k>_s  = {k_avg_s:.6f}")
    print(f"  raw IDs= {len(socio['unique_ids'])}")
    print(f"  time   = [{socio['t_min']}, {socio['t_max']}]")

    syn_nets = []
    for net_type_idx in range(1, 4):
        for r in range(1, params["num_syn_networks"] + 1):
            seed_here = params["base_seed"] + 1000 * net_type_idx + r

            if net_type_idx == 1:
                A = ER_exact_edges(Ns, Es, seed_here)
                net_name = "ER"
            elif net_type_idx == 2:
                m_BA = choose_m_BA(Ns, Es)
                A = BA_network(Ns, m_BA, seed_here + 7)
                A = adjust_edge_count(A, Es, seed_here + 11)
                net_name = "BA"
            else:
                K_WS = choose_K_WS(Ns, Es)
                A = WS_network(Ns, K_WS, params["p_rewire_WS"], seed_here + 19)
                A = adjust_edge_count(A, Es, seed_here + 22)
                net_name = "WS"

            syn_nets.append({
                "name": net_name,
                "A": A,
                "N": A.shape[0],
                "E": int(sparse.triu(A, k=1).nnz),
                "k_avg": float(np.asarray(A.sum(axis=1)).ravel().mean()),
            })

    print("Synthetic matched networks prepared.")
    print(
        f"  ER reps = {params['num_syn_networks']}, "
        f"BA reps = {params['num_syn_networks']}, "
        f"WS reps = {params['num_syn_networks']}"
    )
    print(f"  BA uses m = {choose_m_BA(Ns, Es)} (before edge-count adjustment)")
    print(
        f"  WS uses K = {choose_K_WS(Ns, Es)}, "
        f"p_rewire = {params['p_rewire_WS']:.2f} (before edge-count adjustment)"
    )

  

    family_names = ["ER", "BA", "WS", "SocioPatterns"]
    family_code = {name: i + 1 for i, name in enumerate(family_names)}

    task_family = []
    task_seed = []
    task_A = []

    # synthetic families
    for fam_idx in range(3):
        fam_name = family_names[fam_idx]
        net_idx = [i for i, d in enumerate(syn_nets) if d["name"] == fam_name]
        for ii_pos, idx in enumerate(net_idx, start=1):
            A = syn_nets[idx]["A"]
            for rep in range(1, params["num_theory_reps_syn"] + 1):
                seed_run = params["base_seed"] + (fam_idx + 1) * 100000 + ii_pos * 1000 + rep
                task_family.append(family_code[fam_name])
                task_seed.append(seed_run)
                task_A.append(A)

    # SocioPatterns family
    for rep in range(1, params["num_theory_reps_real"] + 1):
        seed_run = params["base_seed"] + 999000 + rep
        task_family.append(family_code["SocioPatterns"])
        task_seed.append(seed_run)
        task_A.append(As)

    nTasks = len(task_seed)
    rho_paths = np.zeros((nTasks, params["Tn"]), dtype=float)
    x_paths = np.zeros((nTasks, params["Tn"]), dtype=float)
    rho_task_ss = np.zeros(nTasks, dtype=float)
    x_task_ss = np.zeros(nTasks, dtype=float)
    tau_task_ss = np.full(nTasks, np.nan, dtype=float)
    tau_task_A = np.full(nTasks, np.nan, dtype=float)


    # MATLAB 用 parfor；这里先给出串行版。若需要可再改成 joblib / multiprocessing 并行版。
    print(f"Running {nTasks} theory tasks ...")
    for tt in range(nTasks):
        A = task_A[tt]
        seed_run = task_seed[tt]
        rho_run, x_run, rho_ss, x_ss, tau_ss, tau_A = run_one_gsrt_nsis_theory_on_fixed_graph(
            A, params, theory_cache, seed_run
        )

        rho_paths[tt, :] = rho_run.reshape(-1)
        x_paths[tt, :] = x_run.reshape(-1)
        rho_task_ss[tt] = rho_ss
        x_task_ss[tt] = x_ss
        tau_task_ss[tt] = tau_ss
        tau_task_A[tt] = tau_A


    rho_mean = np.zeros((4, params["Tn"]), dtype=float)
    x_mean = np.zeros((4, params["Tn"]), dtype=float)
    rho_ss_mean = np.zeros(4, dtype=float)
    x_ss_mean = np.zeros(4, dtype=float)
    tau_ss_mean = np.full(4, np.nan, dtype=float)
    tau_A_mean = np.full(4, np.nan, dtype=float)

    rho_samples = [None] * 4
    x_samples = [None] * 4
    tau_ss_samples = [None] * 4
    tau_A_samples = [None] * 4

    task_family_arr = np.asarray(task_family, dtype=int)

    for fam_idx in range(4):
        mask = task_family_arr == (fam_idx + 1)

        rho_samples[fam_idx] = rho_task_ss[mask]
        x_samples[fam_idx] = x_task_ss[mask]
        tau_ss_samples[fam_idx] = tau_task_ss[mask]
        tau_A_samples[fam_idx] = tau_task_A[mask]

        rho_mean[fam_idx, :] = rho_paths[mask, :].mean(axis=0)
        x_mean[fam_idx, :] = x_paths[mask, :].mean(axis=0)

        rho_ss_mean[fam_idx] = rho_task_ss[mask].mean()
        x_ss_mean[fam_idx] = x_task_ss[mask].mean()

        tau_valid_ss = tau_task_ss[mask]
        tau_valid_ss = tau_valid_ss[~np.isnan(tau_valid_ss)]
        if tau_valid_ss.size > 0:
            tau_ss_mean[fam_idx] = tau_valid_ss.mean()
        else:
            tau_ss_mean[fam_idx] = estimate_tau_ss_joint(
                params["t_series"], rho_mean[fam_idx, :], x_mean[fam_idx, :], params
            )

        tau_valid_A = tau_task_A[mask]
        tau_valid_A = tau_valid_A[~np.isnan(tau_valid_A)]
        if tau_valid_A.size > 0:
            tau_A_mean[fam_idx] = tau_valid_A.mean()
        else:
            tau_A_mean[fam_idx] = estimate_tauA_from_series(
                params["t_series"], x_mean[fam_idx, :], x_ss_mean[fam_idx], params
            )

        print(
            f"  {family_names[fam_idx]:<13s}: rho* = {rho_ss_mean[fam_idx]:.6f} | "
            f"x* = {x_ss_mean[fam_idx]:.6f} | "
            f"tau_ss = {tau_ss_mean[fam_idx]:.4f} | tau_A = {tau_A_mean[fam_idx]:.4f}"
        )


    t = params["t_series"]

    cmap = np.array([
        [53, 98, 232],
        [118, 199, 107],
        [240, 155, 70],
        [227, 113, 195],
    ], dtype=float) / 255.0
    cmap_light = 0.55 + 0.45 * cmap

    fig = plt.figure(figsize=(14.5, 4.6), facecolor="white")
    gs = fig.add_gridspec(1, 3, wspace=0.28)

    # ---- rho(t)
    ax1 = fig.add_subplot(gs[0, 0])
    handles = []
    for fam_idx in range(4):
        line, = ax1.plot(
            t, rho_mean[fam_idx, :],
            "-",
            color=cmap[fam_idx, :],
            linewidth=2.2,
            label=family_names[fam_idx],
        )
        handles.append(line)
    ax1.set_xlabel("t", fontsize=12)
    ax1.set_ylabel(r"$\rho(t)$", fontsize=12)
    ax1.set_title("(a) Infection density", fontsize=12)
    ax1.grid(True)
    ax1.set_ylim(0, min(1.0, 1.08 * np.max(rho_mean) + 1e-3))
    ax1.legend(handles=handles, loc="lower right", frameon=False, fontsize=10)

    # ---- x(t)
    ax2 = fig.add_subplot(gs[0, 1])
    for fam_idx in range(4):
        ax2.plot(
            t, x_mean[fam_idx, :],
            "-",
            color=cmap[fam_idx, :],
            linewidth=2.2,
            label=family_names[fam_idx],
        )
    ax2.set_xlabel("t", fontsize=12)
    ax2.set_ylabel("x(t)", fontsize=12)
    ax2.set_title("(b) Protection level", fontsize=12)
    ax2.grid(True)
    ax2.set_ylim(0, min(1.0, 1.08 * np.max(x_mean) + 1e-3))

    fig.canvas.draw()
    pos1 = ax1.get_position()
    pos2 = ax2.get_position()


    t_zoom_start = max(t[0], t[-1] - params["zoom_window_time"])
    idx_zoom = t >= t_zoom_start
    t_zoom = t[idx_zoom]

    # rho inset
    rho_zoom_all = rho_mean[:, idx_zoom]
    rho_inset_y0, rho_inset_y1 = compute_inset_ylim(
        rho_zoom_all, params["inset_pad_frac_rho"], params["inset_min_span_rho"]
    )
    inset1 = fig.add_axes([
        pos1.x0 + 0.60 * pos1.width,
        pos1.y0 + 0.42 * pos1.height,
        0.25 * pos1.width,
        0.22 * pos1.height,
    ])
    for fam_idx in range(4):
        inset1.plot(
            t_zoom, rho_mean[fam_idx, idx_zoom],
            "-",
            color=cmap[fam_idx, :],
            linewidth=1.7,
        )
    inset1.set_xlim(t_zoom_start, t[-1])
    inset1.set_ylim(rho_inset_y0, rho_inset_y1)
    inset1.grid(True)
    inset1.tick_params(labelsize=8.5, width=0.9)

    # x inset
    x_zoom_all = x_mean[:, idx_zoom]
    x_inset_y0, x_inset_y1 = compute_inset_ylim(
        x_zoom_all, params["inset_pad_frac_x"], params["inset_min_span_x"]
    )
    inset2 = fig.add_axes([
        pos2.x0 + 0.60 * pos2.width,
        pos2.y0 + 0.42 * pos2.height,
        0.25 * pos2.width,
        0.22 * pos2.height,
    ])
    for fam_idx in range(4):
        inset2.plot(
            t_zoom, x_mean[fam_idx, idx_zoom],
            "-",
            color=cmap[fam_idx, :],
            linewidth=1.7,
        )
    inset2.set_xlim(t_zoom_start, t[-1])
    inset2.set_ylim(x_inset_y0, x_inset_y1)
    inset2.grid(True)
    inset2.tick_params(labelsize=8.5, width=0.9)

    # ---- panel (c): vertically stacked tau_ss / tau_A with shared x-axis
    pos3_spec = gs[0, 2].get_position(fig)
    xcat = np.arange(1, 5)

    top_h = 0.40 * pos3_spec.height
    bot_h = 0.40 * pos3_spec.height
    gap_h = 0.06 * pos3_spec.height

    ax3_top = fig.add_axes([
        pos3_spec.x0,
        pos3_spec.y0 + bot_h + gap_h,
        pos3_spec.width,
        top_h,
    ])
    bars1 = ax3_top.bar(xcat, tau_ss_mean, width=0.62, linewidth=0.9, edgecolor=(0.25, 0.25, 0.25))
    for i, b in enumerate(bars1):
        b.set_facecolor(cmap[i, :])
    yshift1 = 0.02 * max(np.max(tau_ss_mean), 1e-12)
    for i in range(len(xcat)):
        ax3_top.text(
            xcat[i], tau_ss_mean[i] + yshift1, f"{tau_ss_mean[i]:.2f}",
            ha="center", va="bottom", fontsize=9, color=(0.15, 0.15, 0.15)
        )
    ax3_top.set_xlim(0.4, 4.6)
    ax3_top.set_ylabel(r"$\tau_{ss}$", fontsize=11)
    ax3_top.set_title("(c) Arrival times", fontsize=12)
    ax3_top.grid(True)
    ax3_top.set_xticks(xcat)
    ax3_top.set_xticklabels([])
    ax3_top.set_ylim(
        max(0.0, np.min(tau_ss_mean) - 0.12),
        np.max(tau_ss_mean) + 0.20 * max(1.0, np.max(tau_ss_mean))
    )

    ax3_bot = fig.add_axes([
        pos3_spec.x0,
        pos3_spec.y0,
        pos3_spec.width,
        bot_h,
    ], sharex=ax3_top)
    bars2 = ax3_bot.bar(xcat, tau_A_mean, width=0.62, linewidth=0.9, edgecolor=(0.25, 0.25, 0.25))
    for i, b in enumerate(bars2):
        b.set_facecolor(cmap_light[i, :])
    yshift2 = 0.02 * max(np.max(tau_A_mean), 1e-12)
    for i in range(len(xcat)):
        ax3_bot.text(
            xcat[i], tau_A_mean[i] + yshift2, f"{tau_A_mean[i]:.2f}",
            ha="center", va="bottom", fontsize=9, color=(0.15, 0.15, 0.15)
        )
    ax3_bot.set_xlim(0.4, 4.6)
    ax3_bot.set_xticks(xcat)
    ax3_bot.set_xticklabels(family_names, rotation=18)
    ax3_bot.set_xlabel("network family", fontsize=11)
    ax3_bot.set_ylabel(r"$\tau_A$", fontsize=11)
    ax3_bot.grid(True)
    ax3_bot.set_ylim(
        max(0.0, np.min(tau_A_mean) - 0.08),
        np.max(tau_A_mean) + 0.24 * max(1.0, np.max(tau_A_mean))
    )

    fig.suptitle(
        "GSRT-nSIS on matched ER / BA / WS / SocioPatterns | PM1 + Weibull\n"
        f"Theory-only dynamics, N_s = {Ns}, E_s = {Es}, <k>_s = {k_avg_s:.4f}",
        fontsize=12,
    )


    save_dir = Path(params["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    png_path = save_dir / f"{params['save_name']}.png"
    jpg_path = save_dir / f"{params['save_name']}.jpg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    fig.savefig(jpg_path, dpi=300, bbox_inches="tight")
    print("Saved figure to:")
    print(f"  {png_path}")
    print(f"  {jpg_path}")


    out = {
        "params": params,
        "sociopatterns": socio,
        "As": As,
        "Ns": Ns,
        "Es": Es,
        "k_avg_s": k_avg_s,
        "synthetic_networks": syn_nets,
        "family_names": family_names,
        "task_family": np.asarray(task_family, dtype=int),
        "task_seed": np.asarray(task_seed, dtype=int),
        "rho_paths": rho_paths,
        "x_paths": x_paths,
        "rho_mean": rho_mean,
        "x_mean": x_mean,
        "rho_ss_mean": rho_ss_mean,
        "x_ss_mean": x_ss_mean,
        "tau_ss_mean": tau_ss_mean,
        "tau_A_mean": tau_A_mean,
        "tau_ss_samples": tau_ss_samples,
        "tau_A_samples": tau_A_samples,
        "fig": fig,
        "fig_path": png_path,
        "jpg_path": jpg_path,
    }
    return out


def compute_inset_ylim(Y, pad_frac, min_span):
    y_min = float(np.min(Y))
    y_max = float(np.max(Y))
    y_span = y_max - y_min

    if y_span < min_span:
        y_center = 0.5 * (y_min + y_max)
        y0 = y_center - 0.5 * min_span
        y1 = y_center + 0.5 * min_span
    else:
        pad = pad_frac * y_span
        y0 = y_min - pad
        y1 = y_max + pad
    return y0, y1


def read_sociopatterns_static_binary(data_file):
    path = Path(data_file)
    if not path.is_file():
        raise FileNotFoundError(f"Cannot find data file: {data_file}")

    data = np.genfromtxt(
        str(path),
        delimiter=None,
        usecols=(0, 1, 2),
        dtype=float,
        invalid_raise=False,
        autostrip=True,
    )
    if data.ndim == 1:
        data = data.reshape(1, -1)
    if data.shape[1] < 3:
        raise ValueError(f"Failed to parse the first three columns from {data_file}")

    t = data[:, 0]
    id1 = data[:, 1]
    id2 = data[:, 2]

    valid = (~np.isnan(id1)) & (~np.isnan(id2)) & (id1 != id2)
    t = t[valid]
    id1 = id1[valid]
    id2 = id2[valid]

    if id1.size == 0:
        raise ValueError(f"No valid contact pairs were read from {data_file}")

    pairs = np.sort(np.column_stack([id1, id2]), axis=1)
    pairs = np.unique(pairs, axis=0)

    ids = np.unique(pairs.ravel())
    N = len(ids)

    id_to_idx = {v: i for i, v in enumerate(ids)}
    u = np.array([id_to_idx[v] for v in pairs[:, 0]], dtype=int)
    v = np.array([id_to_idx[vv] for vv in pairs[:, 1]], dtype=int)

    data_ones = np.ones(len(u), dtype=float)
    A = sparse.csr_matrix((data_ones, (u, v)), shape=(N, N))
    A = A + A.T
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()

    E = int(sparse.triu(A, k=1).nnz)
    k = np.asarray(A.sum(axis=1)).ravel()
    k_avg = float(k.mean())

    return {
        "A": A,
        "N": N,
        "E": E,
        "k": k,
        "k_avg": k_avg,
        "unique_ids": ids,
        "t_min": float(np.min(t)),
        "t_max": float(np.max(t)),
    }


def prepare_theory_cache(params):
    dt = params["dt"]
    Tmax = params["Tmax"]
    aR = params["aR"]
    bR = params["bR"]
    aI = params["aI"]
    betaA = params["betaA"]
    betaN = params["betaN"]
    gamma_mem = params["gamma_mem"]
    epsTail = params["epsTail"]

    tauI_max = bR * (math.log(1.0 / epsTail)) ** (1.0 / aR)
    L_I = int(math.ceil(min(Tmax, tauI_max) / dt)) + 1

    p_rec = weibull_condprob(L_I, dt, aR, bR)
    s_rec = 1.0 - p_rec

    etaA = renewal_attempt_kernel(L_I, dt, aI, betaA)
    etaN = renewal_attempt_kernel(L_I, dt, aI, betaN)

    if gamma_mem > 0:
        decayH = math.exp(-gamma_mem * dt)
        addH = 1.0 - decayH
    else:
        decayH = 0.0
        addH = 1.0

    return {
        "L_I": L_I,
        "sRec": s_rec.reshape(1, -1),
        "etaA": etaA.reshape(-1),
        "etaN": etaN.reshape(-1),
        "decayH": decayH,
        "addH": addH,
    }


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


def ER_exact_edges(N, Etarget, seed):
    rng = np.random.default_rng(seed)
    max_edges = N * (N - 1) // 2
    if Etarget > max_edges:
        raise ValueError("Etarget exceeds the number of possible undirected edges.")

    iu, ju = np.triu_indices(N, k=1)
    sel = rng.choice(len(iu), size=Etarget, replace=False)
    ii = iu[sel]
    jj = ju[sel]

    data = np.ones(Etarget, dtype=float)
    A = sparse.csr_matrix((data, (ii, jj)), shape=(N, N))
    A = A + A.T
    A.data[:] = 1.0
    return A


def choose_m_BA(N, Etarget):
    best_gap = float("inf")
    m_best = 1
    for m in range(1, max(1, (N - 1) // 2) + 1):
        m0 = m + 1
        E = m0 * (m0 - 1) / 2 + m * (N - m0)
        gap = abs(E - Etarget)
        if gap < best_gap:
            best_gap = gap
            m_best = m
    return m_best


def choose_K_WS(N, Etarget):
    k_target = 2.0 * Etarget / N
    max_even = N - 1 - ((N - 1) % 2)
    cand = np.arange(2, max_even + 1, 2, dtype=int)
    idx = int(np.argmin(np.abs(cand - k_target)))
    return int(cand[idx])


def BA_network(N, m, seed):
    rng = np.random.default_rng(seed)

    if m < 1:
        raise ValueError("BA parameter m must be >= 1.")
    if N <= m + 1:
        A = np.ones((N, N), dtype=float) - np.eye(N, dtype=float)
        return sparse.csr_matrix(A)

    m0 = m + 1
    A = sparse.lil_matrix((N, N), dtype=float)


    for i in range(m0):
        for j in range(i + 1, m0):
            A[i, j] = 1.0
            A[j, i] = 1.0

    deg = np.asarray(A.sum(axis=1)).ravel()

    for new_node in range(m0, N):
        targets = np.zeros(m, dtype=int)
        chosen = np.zeros(new_node, dtype=bool)

        for kk in range(m):
            prob = deg[:new_node].copy()
            prob[chosen] = 0.0
            s = prob.sum()
            if s <= 0:
                candidates = np.where(~chosen)[0]
                pick = rng.choice(candidates)
            else:
                prob = prob / s
                pick = weighted_pick(prob, rng)
                while chosen[pick]:
                    pick = weighted_pick(prob, rng)
            targets[kk] = pick
            chosen[pick] = True

        for tar in targets:
            A[new_node, tar] = 1.0
            A[tar, new_node] = 1.0

        deg[new_node] = m
        deg[targets] += 1.0

    A = A.tocsr()
    A.data[:] = 1.0
    return A


def WS_network(N, K, p_rewire, seed):
    rng = np.random.default_rng(seed)

    if K % 2 != 0:
        raise ValueError("WS parameter K must be even.")
    if K >= N:
        raise ValueError("WS parameter K must satisfy K < N.")

    A = sparse.lil_matrix((N, N), dtype=float)
    halfK = K // 2

    for i in range(N):
        for d in range(1, halfK + 1):
            j = i + d
            if j >= N:
                j -= N
            A[i, j] = 1.0
            A[j, i] = 1.0

    for i in range(N):
        for d in range(1, halfK + 1):
            j = i + d
            if j >= N:
                j -= N

            if rng.random() < p_rewire:
                A[i, j] = 0.0
                A[j, i] = 0.0

                forbidden = A.rows[i].copy() if hasattr(A, "rows") else list(A.getrow(i).indices)
                forbidden = np.unique(np.array(forbidden + [i], dtype=int))
                candidates = np.setdiff1d(np.arange(N), forbidden, assume_unique=False)

                if candidates.size == 0:
                    A[i, j] = 1.0
                    A[j, i] = 1.0
                else:
                    newj = int(rng.choice(candidates))
                    A[i, newj] = 1.0
                    A[newj, i] = 1.0

    A = A.tocsr()
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def adjust_edge_count(A, Etarget, seed):
    rng = np.random.default_rng(seed)

    N = A.shape[0]
    A = sparse.triu(A, k=1).tocsr()
    A.data[:] = 1.0
    A = A + A.T
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()

    currE = int(sparse.triu(A, k=1).nnz)

    A = A.tolil()
    while currE > Etarget:
        U = sparse.triu(A.tocsr(), k=1).tocoo()
        u_all = U.row
        v_all = U.col
        deg = np.asarray(A.sum(axis=1)).ravel()
        removable = np.where((deg[u_all] > 1) & (deg[v_all] > 1))[0]
        if removable.size == 0:
            removable = np.arange(len(u_all))
        pick = int(rng.choice(removable))
        u = int(u_all[pick])
        v = int(v_all[pick])
        A[u, v] = 0.0
        A[v, u] = 0.0
        currE -= 1

    while currE < Etarget:
        u = int(rng.integers(N))
        v = int(rng.integers(N))
        if u != v and A[u, v] == 0:
            A[u, v] = 1.0
            A[v, u] = 1.0
            currE += 1

    A = A.tocsr()
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    return A


def weighted_pick(prob, rng):
    c = np.cumsum(np.asarray(prob, dtype=float).ravel())
    if c[-1] <= 0:
        return int(rng.integers(len(prob)))
    r = rng.random() * c[-1]
    idx = int(np.searchsorted(c, r, side="left"))
    if idx >= len(prob):
        idx = len(prob) - 1
    return idx


def run_one_gsrt_nsis_theory_on_fixed_graph(Adj, params, cache, seed):
    rng = np.random.default_rng(seed)

    N = Adj.shape[0]
    deg = np.asarray(Adj.sum(axis=1)).ravel()
    deg = np.maximum(deg, 1e-20)

    dt = params["dt"]
    nSteps = params["nSteps"]
    steady_frac = params["steady_frac"]
    behavior_dt = params["behavior_dt"]
    gamma_mem = params["gamma_mem"]
    init_rho = params["init_rho"]
    init_p = params["init_p"]
    payoff = params["payoff"]

    kappaA = params["kappaA"]
    kappaN = params["kappaN"]
    chiA = params["chiA"]
    chiN = params["chiN"]

    L_I = cache["L_I"]
    sRec = cache["sRec"]
    etaA = cache["etaA"]
    etaN = cache["etaN"]
    decayH = cache["decayH"]
    addH = cache["addH"]

    PA = np.zeros(N, dtype=float)
    num_init_A = max(1, int(round(init_p * N)))
    idxA0 = rng.choice(N, size=num_init_A, replace=False)
    PA[idxA0] = 1.0

    IA_age = np.zeros((N, L_I), dtype=float)
    IN_age = np.zeros((N, L_I), dtype=float)
    num_init_I = max(1, int(round(init_rho * N)))
    idxI0 = rng.choice(N, size=num_init_I, replace=False)
    IA_age[idxI0, 0] = PA[idxI0]
    IN_age[idxI0, 0] = 1.0 - PA[idxI0]

    H = np.zeros(N, dtype=float)
    next_update_time = behavior_dt * rng.random(N)

    rho_run = np.zeros(nSteps + 1, dtype=float)
    x_run = np.zeros(nSteps + 1, dtype=float)

    rho_run[0] = np.mean(IA_age.sum(axis=1) + IN_age.sum(axis=1))
    x_run[0] = np.mean(PA)

    t_now = 0.0

    for step in range(nSteps):
        t_end = t_now + dt

        IA_before = IA_age.sum(axis=1)
        IN_before = IN_age.sum(axis=1)

        phi_A = kappaA * (IA_age @ etaA)
        phi_N = kappaN * (IN_age @ etaN)
        Phi = phi_A + phi_N

        Lambda = np.asarray(Adj @ Phi).ravel()

        if gamma_mem > 0:
            H = decayH * H + addH * Lambda
        else:
            H = Lambda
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

        IA_after = IA_age.sum(axis=1)
        IN_after = IN_age.sum(axis=1)
        I_after = IA_after + IN_after

        due = next_update_time <= (t_end + 1e-12)
        if np.any(due):
            neigh_A = np.asarray(Adj @ PA).ravel()
            neigh_N = deg - neigh_A

            rho_global = np.mean(I_after)
            F_risk = 1.0 / max(1e-5, 1.0 - rho_global)

            pi_N = payoff["uNN"] * neigh_N + payoff["uNA"] * neigh_A
            pi_A = (payoff["uNA"] - payoff["c"]) * neigh_N + payoff["uAA"] * neigh_A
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

            next_update_time[idx_due] = next_update_time[idx_due] + behavior_dt

        rho_run[step + 1] = np.mean(IA_age.sum(axis=1) + IN_age.sum(axis=1))
        x_run[step + 1] = np.mean(PA)
        t_now = t_end

    ss_start_idx = max(0, int(math.floor((1.0 - steady_frac) * (nSteps + 1))))
    ss_idx = np.arange(ss_start_idx, nSteps + 1)
    rho_ss = float(np.mean(rho_run[ss_idx]))
    x_ss = float(np.mean(x_run[ss_idx]))

    tau_ss = estimate_tau_ss_joint(params["t_series"], rho_run, x_run, params)
    tau_A = estimate_tauA_from_series(params["t_series"], x_run, x_ss, params)

    return rho_run, x_run, rho_ss, x_ss, tau_ss, tau_A


def estimate_tau_ss_joint(t, rho, x, params):
   
    N = len(t)
    ss_start_idx = max(0, int(math.floor((1.0 - params["steady_frac"]) * N)))
    ss_idx = np.arange(ss_start_idx, N)

    rho_ss = float(np.mean(rho[ss_idx]))
    x_ss = float(np.mean(x[ss_idx]))

    rho_range = float(np.max(rho) - np.min(rho))
    x_range = float(np.max(x) - np.min(x))

    tol_rho = max(params["ss_abs_tol_rho"], params["ss_rel_tol"] * max(rho_range, 1e-8))
    tol_x = max(params["ss_abs_tol_x"], params["ss_rel_tol"] * max(x_range, 1e-8))

    dt = max(float(t[1] - t[0]), np.finfo(float).eps)
    win = max(5, int(round(params["ss_window_time"] / dt)))

    tau_ss = np.nan
    for k in range(0, N - win + 1):
        idx_win = np.arange(k, k + win)

        cond_window = (
            np.all(np.abs(rho[idx_win] - rho_ss) <= tol_rho)
            and np.all(np.abs(x[idx_win] - x_ss) <= tol_x)
        )

        cond_remain = (
            np.all(np.abs(rho[k:] - rho_ss) <= 1.5 * tol_rho)
            and np.all(np.abs(x[k:] - x_ss) <= 1.5 * tol_x)
        )

        cond_flat = (
            (np.max(rho[idx_win]) - np.min(rho[idx_win]) <= tol_rho)
            and (np.max(x[idx_win]) - np.min(x[idx_win]) <= tol_x)
        )

        if cond_window and cond_remain and cond_flat:
            tau_ss = t[k]
            return float(tau_ss)

    if np.isnan(tau_ss):
        tau_ss = t[-1]
    return float(tau_ss)


def estimate_tauA_from_series(t, x, x_ss, params):
    """
    tau_A = inf { t : x(t) >= x(0) + frac * [x* - x(0)] }
    """
    x0 = float(x[0])
    dx = float(x_ss - x0)

    if dx <= params["tauA_tol"]:
        return np.nan

    target = x0 + params["tauA_frac"] * dx
    idx = np.where(x >= target)[0]
    if idx.size == 0:
        return np.nan
    return float(t[idx[0]])


if __name__ == "__main__":
    # out = diff_network_sociopatterns_dynamics_time_with_tauA_panelCsplit()
    pass
