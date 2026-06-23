```python
import numpy as np
from scipy import sparse
from joblib import Parallel, delayed


def build_er_network(N, k_avg, seed=1):
    
    rng = np.random.default_rng(seed)
    p_edge = k_avg / (N - 1)

    upper_mask = rng.random((N, N)) < p_edge
    upper_mask = np.triu(upper_mask, k=1)

    rows, cols = np.where(upper_mask)
    data = np.ones(len(rows), dtype=float)

    A_upper = sparse.csr_matrix((data, (rows, cols)), shape=(N, N))
    Adj = A_upper + A_upper.T
    Adj.setdiag(0)
    Adj.eliminate_zeros()
    return Adj.tocsr()


def preprocess_out_edges(Adj):
    
    Adj_coo = Adj.tocoo()
    src = Adj_coo.row.astype(np.int64)
    dst = Adj_coo.col.astype(np.int64)
    E = len(src)

    out_edges = [[] for _ in range(Adj.shape[0])]
    for e in range(E):
        out_edges[src[e]].append(e)

    out_edges = [np.array(x, dtype=np.int64) if len(x) > 0 else np.array([], dtype=np.int64)
                 for x in out_edges]
    return src, dst, out_edges


def _single_rep_simulation(
    rep_seed,
    aI,
    Adj,
    deg,
    src,
    dst,
    out_edges,
    N,
    Tn,
    dt,
    Tmax,
    aR,
    bR,
    betaA,
    betaN,
    kappaA,
    kappaN,
    chiA,
    chiN,
    gamma_mem,
    c,
    uNN,
    uNA,
    uAA,
    behavior_dt,
    init_rho,
    init_p,
):
    rng = np.random.default_rng(rep_seed)

    E = len(src)

    
    state = np.zeros(N, dtype=np.int8)      # 0:S, 1:I
    X_celue = np.zeros(N, dtype=np.int8)    # 0:N, 1:A

  
    num_init_p = int(np.round(init_p * N))
    if num_init_p > 0:
        X_init_indices = rng.permutation(N)[:num_init_p]
        X_celue[X_init_indices] = 1

  
    num_init_i = int(np.round(init_rho * N))
    if num_init_i > 0:
        initI = rng.permutation(N)[:num_init_i]
        state[initI] = 1

    
    inf_age = np.zeros(N, dtype=float)

    
    tau_e = np.zeros(E, dtype=float)

  
    H = np.zeros(N, dtype=float)

  
    next_update_time = behavior_dt * rng.random(N)

   
    rho_run = np.zeros(Tn, dtype=float)
    x_run = np.zeros(Tn, dtype=float)

    rho_run[0] = np.mean(state)
    x_run[0] = np.mean(X_celue)

    t_now = 0.0

    for ti in range(1, Tn):
        t_end = t_now + dt

        
        infected_nodes_mask = (state == 1)

        
        active_e_mask = infected_nodes_mask[src]

        Lambda_count = np.zeros(N, dtype=float)

        if np.any(active_e_mask):
            active_idx_global = np.flatnonzero(active_e_mask)

            tau_old = tau_e[active_idx_global]
            tau_new = tau_old + dt

            
            Xs = X_celue[src[active_idx_global]].astype(float)
            beta_eff = betaN + (betaA - betaN) * Xs
            kappa_eff = kappaN + (kappaA - kappaN) * Xs

            
            dH = (tau_new / beta_eff) ** aI - (tau_old / beta_eff) ** aI
            p_att = -np.expm1(-dH)
            p_att = np.clip(p_att, 0.0, 1.0)

            
            u_rand = rng.random(len(active_idx_global))
            did_att = (u_rand < p_att)

            
            tau_e[active_idx_global] = tau_new
            tau_e[active_idx_global[did_att]] = 0.0

          
            if np.any(did_att):
                edge_fired = active_idx_global[did_att]
                target_nodes = dst[edge_fired]
                weights = kappa_eff[did_att]

                Lambda_count = np.bincount(
                    target_nodes,
                    weights=weights,
                    minlength=N
                ).astype(float)

       
        Lambda_rate = Lambda_count / dt
        if gamma_mem > 0:
            decay = np.exp(-gamma_mem * dt)
            H = H * decay + Lambda_rate * ((1.0 - decay) / gamma_mem)
        else:
            H = Lambda_rate.copy()

        
        chi_vec = np.full(N, chiN, dtype=float)
        chi_vec[X_celue == 1] = chiA

        sus_mask = (state == 0)
        new_infected = np.array([], dtype=np.int64)

        if np.any(sus_mask):
            lam = chi_vec[sus_mask] * H[sus_mask]
            p_inf = -np.expm1(-lam * dt)
            p_inf = np.clip(p_inf, 0.0, 1.0)

            u2 = rng.random(np.sum(sus_mask))
            sus_indices = np.flatnonzero(sus_mask)
            new_infected = sus_indices[u2 < p_inf]

        
        if new_infected.size > 0:
            state[new_infected] = 1
            inf_age[new_infected] = 0.0

            for v_node in new_infected:
                e_ids = out_edges[v_node]
                if e_ids.size > 0:
                    tau_e[e_ids] = 0.0

       
        if np.any(infected_nodes_mask):
            idxI = np.flatnonzero(infected_nodes_mask)
            age0 = inf_age[idxI]
            age1 = age0 + dt

            dR = (age1 / bR) ** aR - (age0 / bR) ** aR
            p_rec = -np.expm1(-dR)
            p_rec = np.clip(p_rec, 0.0, 1.0)

            u3 = rng.random(len(idxI))
            rec_nodes = idxI[u3 < p_rec]

       
            inf_age[idxI] = age1

            if rec_nodes.size > 0:
                state[rec_nodes] = 0
                inf_age[rec_nodes] = 0.0
              

        
        due_mask = next_update_time <= (t_end + 1e-12)
        if np.any(due_mask):
            rho_global = np.mean(state)
            F_risk = 1.0 / max(1e-5, 1.0 - rho_global)

            idx_due = np.flatnonzero(due_mask)

            curr_strat = X_celue

            neigh_A_count = Adj[idx_due, :] @ (curr_strat == 1).astype(float)
            neigh_A_count = np.asarray(neigh_A_count).ravel()

            neigh_total = deg[idx_due]
            neigh_N_count = neigh_total - neigh_A_count

            pi_N = uNN * neigh_N_count + uNA * neigh_A_count
            pi_A = (uNA - c) * neigh_N_count + uAA * neigh_A_count

            z_N = pi_N
            z_A = pi_A * F_risk

            max_z = np.maximum(z_N, z_A)
            exp_N = np.exp(z_N - max_z)
            exp_A = np.exp(z_A - max_z)

            prob_choose_A = exp_A / (exp_N + exp_A + 1e-20)

            r_behav = rng.random(len(idx_due))
            new_strat = (r_behav < prob_choose_A).astype(np.int8)

            X_celue[idx_due] = new_strat
            next_update_time[due_mask] += behavior_dt

        
        rho_run[ti] = np.mean(state)
        x_run[ti] = np.mean(X_celue)

        t_now = t_end

    return rho_run, x_run


def simulation_paper2_final(n_jobs=-1):
    
    dt = 0.01
    Tmax = 12.0
    t_series = np.arange(0.0, Tmax + dt, dt)
    Tn = len(t_series)

   
    N = 1000
    k_avg = 10

    # (Weibull Recovery)
    aR = 2.0
    bR = 0.5

    # (Weibull Attempt)
    aI_list = np.array([0.6, 0.8, 1.0, 1.2], dtype=float)

    
    betaA = 1.2
    betaN = 1.0
    kappaA = 0.5
    kappaN = 1.0
    chiA = 0.4
    chiN = 1.0

    gamma_mem = 1.0

  
    c = 0.02
    uNN = 0.1
    uNA = 0.05
    uAA = 0.01
    behavior_dt = 1.0

    
    init_rho = 0.05
    init_p = 0.05

    
    run_reps = 50
    base_seed = 1

    print(f"SIMULATION START: N={N}, <k>={k_avg:.1f}, dt={dt:.3g}, Reps={run_reps}")

    
    Adj = build_er_network(N, k_avg, seed=base_seed)
    deg = np.asarray(Adj.sum(axis=1)).ravel()

  
    src, dst, out_edges = preprocess_out_edges(Adj)

    
    num_alpha = len(aI_list)
    rho_mean_mat = np.zeros((Tn, num_alpha), dtype=float)
    x_mean_mat = np.zeros((Tn, num_alpha), dtype=float)

    for ai_idx, aI in enumerate(aI_list):
        print(f"  Processing alpha_I = {aI:.2f} ...")

        results = Parallel(n_jobs=n_jobs, backend="loky")(
            delayed(_single_rep_simulation)(
                rep_seed=base_seed + 10000 + rep,
                aI=aI,
                Adj=Adj,
                deg=deg,
                src=src,
                dst=dst,
                out_edges=out_edges,
                N=N,
                Tn=Tn,
                dt=dt,
                Tmax=Tmax,
                aR=aR,
                bR=bR,
                betaA=betaA,
                betaN=betaN,
                kappaA=kappaA,
                kappaN=kappaN,
                chiA=chiA,
                chiN=chiN,
                gamma_mem=gamma_mem,
                c=c,
                uNN=uNN,
                uNA=uNA,
                uAA=uAA,
                behavior_dt=behavior_dt,
                init_rho=init_rho,
                init_p=init_p,
            )
            for rep in range(run_reps)
        )

        rho_runs = np.array([r[0] for r in results], dtype=float)
        x_runs = np.array([r[1] for r in results], dtype=float)

        rho_mean_mat[:, ai_idx] = rho_runs.mean(axis=0)
        x_mean_mat[:, ai_idx] = x_runs.mean(axis=0)

   
    sim_out = {
        "t_series": t_series.reshape(-1, 1),
        "aI_list": aI_list,
        "rho_mean": rho_mean_mat,
        "x_mean": x_mean_mat,
        "params": {
            "N": N,
            "k_avg": k_avg,
            "dt": dt,
            "aR": aR,
            "bR": bR,
            "betaA": betaA,
            "betaN": betaN,
            "kappaA": kappaA,
            "kappaN": kappaN,
            "chiA": chiA,
            "chiN": chiN,
            "gamma": gamma_mem,
            "reps": run_reps,
        },
    }

    return sim_out


if __name__ == "__main__":
    sim_out = simulation_paper2_final(n_jobs=-1)

    print("\nDone.")
    print("t_series shape:", sim_out["t_series"].shape)
    print("aI_list:", sim_out["aI_list"])
    print("rho_mean shape:", sim_out["rho_mean"].shape)
    print("x_mean shape:", sim_out["x_mean"].shape)
```
