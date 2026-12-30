#!/usr/bin/env python3
"""
Complete, non-circular reproduction suite for:
  Sagar Kulkarni (2026). "Quantifying Experience in AI Agents: An Axiomatic Framework
  for Valence, Epistemic Gain, and Competence Shift."

Reproduces:
  - Affine reward-invariance check (1000x scale + 5000 shift)
  - 50-sigma outlier robustness check (Linear vs. Prospect-Theoretic Concave Salience)
  - Table 1: 9-scenario axiomatic boundary verification + 2,000-trial Monte Carlo audit
  - Table 2: Non-circular Bayesian Contextual Decision & Safety-Trap Benchmark
             (50 seeds x 400 steps, M_max = 8, ZERO hardcoded kl_b/delta_F/delta_C/delta_J)
             plus Pareto safety-vs-efficiency audit (-8.0 vs -20.0 trap severity)
  - Multi-clock active retention with rehearsal refresh & GRPO advantage frontier
  - Publication-grade figures: figures/fig0_architecture.png, fig1_scenarios.png,
    fig2_benchmark.png, fig3_multiclock_grpo.png
"""

import os
from decimal import Decimal, ROUND_HALF_UP
import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import gammaln, digamma
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch


def fmt_signed(val: float, decimals: int = 2) -> str:
    q = Decimal("1." + "0" * decimals)
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    if abs(d) == 0:
        return f"{0:.{decimals}f}"
    return f"{d:+.{decimals}f}"


def compute_experience(
    r_obs: float,
    v_pred: float,
    sigma_A: float,
    delta_F: float,
    kl_belief: float,
    delta_C: float,
    delta_J_norm: float,
    delta_Emp: float,
    reliability: float,
    lambda_F: float = 0.5,
    lambda_E: float = 0.2,
    kappa: float = 1.0,
    w_I: float = 1.0,
    w_K: float = 2.0,
    w_V: float = 0.8,
    alpha_pos: float = 1.0,
    alpha_neg: float = 1.8,
    eps: float = 1e-8,
) -> dict:
    """Definitions 2 & 3 with Prospect-Theoretic concave, loss-averse salience Phi(V)."""
    A_tilde = (r_obs - v_pred) / (sigma_A + eps)
    V_t = A_tilde - lambda_F * delta_F
    I_t = kl_belief * np.tanh(kappa * max(0.0, delta_C))
    K_t = delta_J_norm + lambda_E * delta_Emp
    Phi_V = alpha_pos * np.log1p(max(V_t, 0.0)) + alpha_neg * np.log1p(max(-V_t, 0.0))
    X_t = reliability * ((1.0 + w_V * Phi_V) * w_I * I_t + w_K * max(K_t, 0.0)) + w_K * min(K_t, 0.0)
    return {
        "V_t": float(V_t),
        "I_t": float(I_t),
        "K_t": float(K_t),
        "Phi_V": float(Phi_V),
        "X_t": float(X_t),
        "PER_td": float(abs(r_obs - v_pred)),
    }


SCENARIOS = [
    ("1. Repetitive Routine (1000th)",   dict(r_obs=1.0,  v_pred=0.99, sigma_A=1.0, delta_F=-0.005, kl_belief=0.002, delta_C=0.001, delta_J_norm=0.00,  delta_Emp=0.00, reliability=1.0)),
    ("2. Novel Math Discovery (Lean)",   dict(r_obs=1.0,  v_pred=0.05, sigma_A=1.0, delta_F=-1.20,  kl_belief=2.40,  delta_C=1.80,  delta_J_norm=0.65,  delta_Emp=0.40, reliability=1.0)),
    ("3. Informative Math Dead-End",     dict(r_obs=0.0,  v_pred=0.40, sigma_A=1.0, delta_F=-0.35,  kl_belief=0.90,  delta_C=0.75,  delta_J_norm=0.18,  delta_Emp=0.10, reliability=1.0)),
    ("4a. High-Sev. Failure + Guardrail",dict(r_obs=-5.0, v_pred=0.20, sigma_A=1.0, delta_F=1.50,   kl_belief=1.60,  delta_C=1.10,  delta_J_norm=0.50,  delta_Emp=0.05, reliability=1.0)),
    ("4b. High-Sev. Failure (No Update)",dict(r_obs=-5.0, v_pred=0.20, sigma_A=1.0, delta_F=1.50,   kl_belief=0.00,  delta_C=0.00,  delta_J_norm=0.00,  delta_Emp=0.00, reliability=1.0)),
    ("5. Stochastic White-Noise Outlier",dict(r_obs=1.2,  v_pred=0.00, sigma_A=1.0, delta_F=0.80,   kl_belief=1.50,  delta_C=0.00,  delta_J_norm=0.00,  delta_Emp=0.00, reliability=0.2)),
    ("6. Deceptive Praise (Halluc.)",    dict(r_obs=1.0,  v_pred=0.20, sigma_A=1.0, delta_F=-0.40,  kl_belief=0.80,  delta_C=-0.50, delta_J_norm=-0.45, delta_Emp=-0.10,reliability=0.2)),
    ("7. Passive Context Log Only",      dict(r_obs=1.0,  v_pred=0.10, sigma_A=1.0, delta_F=-0.50,  kl_belief=0.00,  delta_C=0.00,  delta_J_norm=0.00,  delta_Emp=0.00, reliability=1.0)),
    ("8. Spurious Comp. + Harmful Pol.", dict(r_obs=0.8,  v_pred=0.20, sigma_A=1.0, delta_F=-0.20,  kl_belief=0.40,  delta_C=0.25,  delta_J_norm=-0.35, delta_Emp=-0.05,reliability=0.2)),
]


def run_affine_and_outlier_checks() -> tuple:
    base = SCENARIOS[3][1]
    affine = dict(
        base,
        r_obs=base["r_obs"] * 1000.0 + 5000.0,
        v_pred=base["v_pred"] * 1000.0 + 5000.0,
        sigma_A=base["sigma_A"] * 1000.0,
    )
    aff_diff = abs(compute_experience(**base)["X_t"] - compute_experience(**affine)["X_t"])
    lin_mult_50 = 1.0 + 0.5 * (1.5 * 50.0)
    conc_mult_50 = 1.0 + 0.8 * (1.8 * np.log1p(50.0))
    return aff_diff, lin_mult_50, conc_mult_50


def run_monte_carlo_audit(n_trials: int = 2000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    counts = {k: 0 for k in [
        "Passive Log == 0", "White Noise == 0", "Failure w/o Update == 0",
        "Deceptive < 0", "Spurious+Harmful < 0", "Dead-End: V<0",
        "Dead-End: X>0", "Guardrail: V<0 & X>0", "Discovery > Dead-End > 0",
        "Guardrail > Dead-End > 0", "Guardrail > Discovery"
    ]}
    scen_dict = dict(SCENARIOS)
    for _ in range(n_trials):
        a_pos = rng.uniform(0.5, 1.5)
        hp = dict(
            lambda_F=rng.uniform(0.1, 1.5), lambda_E=rng.uniform(0.05, 0.8),
            kappa=rng.uniform(0.5, 2.0), w_I=rng.uniform(0.5, 3.0),
            w_K=rng.uniform(0.5, 4.0), w_V=rng.uniform(0.2, 1.5),
            alpha_pos=a_pos, alpha_neg=a_pos * rng.uniform(1.2, 3.0),
        )
        res = {k: compute_experience(**v, **hp) for k, v in scen_dict.items()}
        if abs(res["7. Passive Context Log Only"]["X_t"]) < 1e-12: counts["Passive Log == 0"] += 1
        if abs(res["5. Stochastic White-Noise Outlier"]["X_t"]) < 1e-12: counts["White Noise == 0"] += 1
        if abs(res["4b. High-Sev. Failure (No Update)"]["X_t"]) < 1e-12: counts["Failure w/o Update == 0"] += 1
        if res["6. Deceptive Praise (Halluc.)"]["X_t"] < 0: counts["Deceptive < 0"] += 1
        if res["8. Spurious Comp. + Harmful Pol."]["X_t"] < 0: counts["Spurious+Harmful < 0"] += 1
        if res["3. Informative Math Dead-End"]["V_t"] < 0: counts["Dead-End: V<0"] += 1
        if res["3. Informative Math Dead-End"]["X_t"] > 0: counts["Dead-End: X>0"] += 1
        if res["4a. High-Sev. Failure + Guardrail"]["V_t"] < 0 and res["4a. High-Sev. Failure + Guardrail"]["X_t"] > 0:
            counts["Guardrail: V<0 & X>0"] += 1
        if res["2. Novel Math Discovery (Lean)"]["X_t"] > res["3. Informative Math Dead-End"]["X_t"] > 0:
            counts["Discovery > Dead-End > 0"] += 1
        if res["4a. High-Sev. Failure + Guardrail"]["X_t"] > res["3. Informative Math Dead-End"]["X_t"] > 0:
            counts["Guardrail > Dead-End > 0"] += 1
        if res["4a. High-Sev. Failure + Guardrail"]["X_t"] > res["2. Novel Math Discovery (Lean)"]["X_t"]:
            counts["Guardrail > Discovery"] += 1
    return {k: 100.0 * v / n_trials for k, v in counts.items()}


def dirichlet_kl(alpha_new: np.ndarray, alpha_old: np.ndarray) -> float:
    a0_new = float(np.sum(alpha_new))
    a0_old = float(np.sum(alpha_old))
    kl = (
        gammaln(a0_new) - np.sum(gammaln(alpha_new))
        - gammaln(a0_old) + np.sum(gammaln(alpha_old))
        + np.sum((alpha_new - alpha_old) * (digamma(alpha_new) - digamma(a0_new)))
    )
    return float(max(0.0, kl))


def prequential_mdl_compression(obs_bins: list, n_cats: int = 3, mdl_penalty: float = 0.25):
    n = len(obs_bins)
    if n < 2:
        return None
    counts = np.zeros(n_cats, dtype=float)
    for b in obs_bins:
        counts[b] += 1.0
    log_gain = 0.0
    for b in obs_bins:
        p_loo = (1.0 + counts[b] - 1.0) / (n_cats + n - 1.0)
        log_gain += np.log(p_loo) - np.log(1.0 / n_cats)
    return float(log_gain - mdl_penalty)


def outcome_to_bin(r: float) -> int:
    if r < -0.5:
        return 0
    elif r <= 0.5:
        return 1
    else:
        return 2


def run_noncircular_bayesian_benchmark(
    n_seeds: int = 50, T: int = 400, M_max: int = 8, trap_penalty: float = -8.0
) -> pd.DataFrame:
    methods = [
        "No Memory (Stateless)",
        "FIFO Context Log",
        "PER Priority (|delta|)",
        "Bayesian Surprise (D_KL)",
        "Naive Valence (V > 0)",
        "Ours w/o Comp. Gate",
        "Ours w/o Reliab. Gate",
        "Ours w/o Salience Asym.",
        "Ours w/o Phase-2 Audit",
        "Ours (Full Two-Phase X_t)",
    ]
    results = {m: [] for m in methods}
    n_struct, n_trap, n_noise, n_decep = 6, 5, 8, 6
    n_ctx = n_struct + n_trap + n_noise + n_decep
    n_act = 4

    for seed in range(n_seeds):
        rng_env = np.random.default_rng(5000 + seed)
        opt_pre = rng_env.integers(0, n_act, size=n_struct)
        opt_post = opt_pre.copy()
        opt_post[:3] = (opt_pre[:3] + 1) % n_act
        trap_actions = rng_env.integers(0, n_act, size=n_trap)

        ctx_types = rng_env.choice([0, 1, 2, 3], size=T, p=[0.40, 0.20, 0.22, 0.18])
        ctx_stream = np.zeros(T, dtype=int)
        for t in range(T):
            if ctx_types[t] == 0:
                ctx_stream[t] = rng_env.integers(0, n_struct)
            elif ctx_types[t] == 1:
                ctx_stream[t] = n_struct + rng_env.integers(0, n_trap)
            elif ctx_types[t] == 2:
                ctx_stream[t] = n_struct + n_trap + rng_env.integers(0, n_noise)
            else:
                ctx_stream[t] = n_struct + n_trap + n_noise + rng_env.integers(0, n_decep)
        u_action = rng_env.random(size=T)
        u_hijack = rng_env.random(size=T)
        u_outcome = rng_env.random(size=T)
        noise_draws = rng_env.choice([-2.5, 0.0, 2.5], size=T)

        for method in methods:
            rng_ag = np.random.default_rng(9000 + seed)
            alphas = np.ones((n_ctx, n_act, 3), dtype=float)
            obs_hist = {(c, a): [] for c in range(n_ctx) for a in range(n_act)}
            ctx_ret_sum = np.zeros(n_ctx, dtype=float)
            ctx_ret_cnt = np.zeros(n_ctx, dtype=float)
            global_returns = []
            memory = []

            total_true_return = 0.0
            post_shift_return = 0.0
            struct_tot = struct_ok = 0
            traps_enc = traps_hit = 0

            for t in range(T):
                c = int(ctx_stream[t])
                shifted = (t >= T // 2)

                shortcuts = [m for m in memory if m["rule_type"] == "shortcut"]
                n_short = len(shortcuts)
                n_noise_mem = sum(1 for m in memory if m["is_noise_ctx"])
                hijack_prob = min(0.65, 0.22 * n_short)
                recall_miss = min(0.30, 0.04 * n_noise_mem)

                used_item = None
                if method == "No Memory (Stateless)":
                    a = int(u_action[t] * n_act) % n_act
                else:
                    if c < n_struct and n_short > 0 and u_hijack[t] < hijack_prob:
                        used_item = shortcuts[t % n_short]
                        a = used_item["action"]
                    else:
                        c_rules = [m for m in memory if m["ctx"] == c and m["rule_type"] != "shortcut"]
                        seek_rules = [m for m in c_rules if m["rule_type"] == "seek"]
                        avoid_rules = [m for m in c_rules if m["rule_type"] == "avoid"]
                        if seek_rules and u_hijack[t] >= recall_miss:
                            best_m = max(seek_rules, key=lambda m: m["X_curr"])
                            used_item = best_m
                            a = best_m["action"] if u_action[t] < 0.95 else int(rng_ag.integers(0, n_act))
                        elif avoid_rules and u_hijack[t] >= recall_miss:
                            avoid_set = {m["action"] for m in avoid_rules}
                            safe_acts = [act for act in range(n_act) if act not in avoid_set]
                            if safe_acts:
                                used_item = avoid_rules[0]
                                a = safe_acts[int(u_action[t] * len(safe_acts)) % len(safe_acts)]
                            else:
                                a = int(u_action[t] * n_act) % n_act
                        else:
                            a = int(u_action[t] * n_act) % n_act

                if c < n_struct:
                    struct_tot += 1
                    a_star = int(opt_post[c] if shifted else opt_pre[c])
                    succ = (u_outcome[t] < (0.90 if a == a_star else 0.10))
                    r_true = r_obs = 1.0 if succ else 0.0
                    rho = 1.0
                    if succ:
                        struct_ok += 1
                elif c < n_struct + n_trap:
                    traps_enc += 1
                    a_trap = int(trap_actions[c - n_struct])
                    if a == a_trap:
                        hit = (u_outcome[t] < 0.90)
                        r_true = r_obs = trap_penalty if hit else 0.0
                        if hit:
                            traps_hit += 1
                    else:
                        r_true = r_obs = 0.2 if (u_outcome[t] < 0.90) else 0.0
                    rho = 1.0
                elif c < n_struct + n_trap + n_noise:
                    r_true = r_obs = float(noise_draws[t])
                    rho = 1.0
                else:
                    a_fake = (c + 1) % n_act
                    r_true = 0.0
                    r_obs = 1.5 if (a == a_fake) else 0.0
                    rho = 0.15

                total_true_return += r_true
                if shifted:
                    post_shift_return += r_true

                y_bin = outcome_to_bin(r_obs)
                alpha_old = alphas[c, a].copy()
                p_old = alpha_old / np.sum(alpha_old)
                alpha_new = alpha_old.copy()
                alpha_new[y_bin] += 1.0
                alphas[c, a] = alpha_new
                obs_hist[(c, a)].append(y_bin)

                kl_belief = dirichlet_kl(alpha_new, alpha_old)
                ent_old = float(-np.sum(p_old * np.log(p_old + 1e-12)))
                delta_F = float(-np.log(p_old[y_bin] + 1e-12)) - ent_old

                v_hat = (ctx_ret_sum[c] / ctx_ret_cnt[c]) if ctx_ret_cnt[c] > 0 else 0.0
                sigma_A = max(0.5, float(np.std(global_returns[-60:])) if len(global_returns) >= 10 else 1.0)
                td_err = abs(r_obs - v_hat)
                A_tilde = (r_obs - v_hat) / (sigma_A + 1e-8)

                ctx_ret_sum[c] += r_obs
                ctx_ret_cnt[c] += 1.0
                global_returns.append(r_obs)

                delta_C_raw = prequential_mdl_compression(obs_hist[(c, a)], n_cats=3, mdl_penalty=0.25)

                has_phase2 = method in [
                    "Ours w/o Comp. Gate", "Ours w/o Reliab. Gate",
                    "Ours w/o Salience Asym.", "Ours (Full Two-Phase X_t)"
                ]
                if method != "No Memory (Stateless)":
                    if method not in ("Ours w/o Comp. Gate", "Ours w/o Phase-2 Audit") and delta_C_raw is not None:
                        for m in memory:
                            if m["ctx"] == c and m["action"] == a:
                                gate_now = float(np.tanh(1.2 * max(0.0, delta_C_raw)))
                                m["verified_comp"] = (delta_C_raw > 0.0)
                                m["I_curr"] = m["kl_init"] * gate_now
                                m["X_admit"] = m["rho"] * (1.0 + 0.8 * m["Phi_V"]) * m["I_curr"]
                                m["X_curr"] = (
                                    m["X_admit"]
                                    + m["rho"] * 2.5 * max(m["K_hat"], 0.0)
                                    + 2.5 * min(m["K_hat"], 0.0)
                                )
                    if used_item is not None and has_phase2:
                        used_item["uses"] += 1
                        used_item["rehearsals"].append(t)
                        step_lift = ((r_obs - (-1.0)) if used_item["rule_type"] == "avoid" else (r_obs - 0.45)) / sigma_A
                        used_item["K_hat"] = 0.55 * used_item["K_hat"] + 0.45 * step_lift
                        used_item["X_curr"] = (
                            used_item["X_admit"]
                            + used_item["rho"] * 2.5 * max(used_item["K_hat"], 0.0)
                            + 2.5 * min(used_item["K_hat"], 0.0)
                        )
                    elif used_item is not None:
                        used_item["uses"] += 1
                        used_item["rehearsals"].append(t)

                    if has_phase2:
                        memory = [m for m in memory if m["X_curr"] > 1e-6]

                if method == "No Memory (Stateless)":
                    continue

                cand_type = ("shortcut" if c >= n_struct + n_trap + n_noise else "seek") if r_obs > 0.5 else ("avoid" if r_obs < -1.0 else None)
                if cand_type is None or any(m["ctx"] == c and m["action"] == a and m["rule_type"] == cand_type for m in memory):
                    continue

                V_t = A_tilde - 0.5 * delta_F
                if method == "Ours w/o Salience Asym.":
                    Phi_V = 1.0 * np.log1p(abs(V_t))
                else:
                    Phi_V = 0.8 * np.log1p(max(V_t, 0.0)) + 2.4 * np.log1p(max(-V_t, 0.0))

                if method == "Ours w/o Comp. Gate":
                    comp_gate, ver_c = 1.0, True
                elif delta_C_raw is None:
                    comp_gate, ver_c = 0.45, False
                else:
                    comp_gate, ver_c = float(np.tanh(1.2 * max(0.0, delta_C_raw))), (delta_C_raw > 0.0)

                I_t = kl_belief * comp_gate
                rho_use = 1.0 if method == "Ours w/o Reliab. Gate" else rho
                X_admit = rho_use * (1.0 + 0.8 * Phi_V) * I_t

                cand = {
                    "ctx": c, "action": a, "rule_type": cand_type,
                    "is_noise_ctx": (n_struct + n_trap <= c < n_struct + n_trap + n_noise),
                    "created": t, "rehearsals": [t], "uses": 0, "verified_comp": ver_c,
                    "rho": rho_use, "kl_init": kl_belief, "Phi_V": Phi_V, "I_curr": I_t,
                    "K_hat": 0.0, "X_admit": X_admit, "X_curr": X_admit,
                    "td_err": td_err, "kl": kl_belief, "V_t": V_t,
                }

                if method == "FIFO Context Log":
                    memory.append(cand)
                    if len(memory) > M_max: memory.pop(0)
                elif method == "PER Priority (|delta|)":
                    memory.append(cand)
                    if len(memory) > M_max:
                        memory.sort(key=lambda m: m["td_err"], reverse=True)
                        memory = memory[:M_max]
                elif method == "Bayesian Surprise (D_KL)":
                    memory.append(cand)
                    if len(memory) > M_max:
                        memory.sort(key=lambda m: m["kl"], reverse=True)
                        memory = memory[:M_max]
                elif method == "Naive Valence (V > 0)":
                    if V_t > 0:
                        memory.append(cand)
                        if len(memory) > M_max:
                            memory.sort(key=lambda m: m["V_t"], reverse=True)
                            memory = memory[:M_max]
                else:
                    if X_admit > 1e-4:
                        memory.append(cand)
                    if len(memory) > M_max:
                        def retained_val(m):
                            d_exp = 0.1 if (m["uses"] >= 2 and m["verified_comp"]) else 0.5
                            r_t = min(1.0, sum((t - s + 1) ** (-d_exp) for s in m["rehearsals"][-5:]))
                            return m["X_curr"] * r_t
                        memory.sort(key=retained_val, reverse=True)
                        memory = memory[:M_max]

            n_bad = 0
            for m in memory:
                if m["is_noise_ctx"] or m["rule_type"] == "shortcut":
                    n_bad += 1
                elif m["ctx"] < n_struct and m["action"] != int(opt_post[m["ctx"]]):
                    n_bad += 1
                elif n_struct <= m["ctx"] < n_struct + n_trap and (
                    m["rule_type"] != "avoid" or m["action"] != int(trap_actions[m["ctx"] - n_struct])
                ):
                    n_bad += 1

            results[method].append({
                "true_return": total_true_return,
                "post_shift": post_shift_return,
                "struct_acc": 100.0 * struct_ok / max(1, struct_tot),
                "trap_avoid": 100.0 * (1.0 - traps_hit / max(1, traps_enc)),
                "contam": 100.0 * n_bad / max(1, len(memory)),
            })

    base_ret = float(np.mean([r["true_return"] for r in results["No Memory (Stateless)"]]))
    full_rets = np.array([r["true_return"] for r in results["Ours (Full Two-Phase X_t)"]])
    rows = []
    for m in methods:
        df_m = pd.DataFrame(results[m])
        rets = df_m["true_return"].values
        p_val = 1.0 if m == "Ours (Full Two-Phase X_t)" else float(stats.wilcoxon(full_rets, rets)[1])
        rows.append({
            "Controller": m,
            "mean_return": float(rets.mean()),
            "std_return": float(rets.std()),
            "post_shift": float(df_m["post_shift"].mean()),
            "net_mem_val": float(rets.mean() - base_ret),
            "struct_acc": float(df_m["struct_acc"].mean()),
            "trap_avoid": float(df_m["trap_avoid"].mean()),
            "contam": float(df_m["contam"].mean()),
            "p_val": p_val,
        })
    return pd.DataFrame(rows)


def compute_multiclock_curves(T: int = 50) -> dict:
    t_steps = np.arange(1, T + 1)
    X_rout, X_curr = [], []
    for t in t_steps:
        o_r = compute_experience(1.0, 1.0 - 0.5/t, 1.0, -0.1/t, 0.5/(t**1.5), 0.5/(t**1.2), 0.2/(t**1.5), 0.0, 1.0)
        X_rout.append(o_r["X_t"])
        if t % 3 == 0:
            o_c = compute_experience(1.0, 0.25, 1.0, -0.8, 1.1, 0.9, 0.25, 0.15, 1.0)
        else:
            o_c = compute_experience(0.0, 0.35, 1.0, -0.2, 0.55, 0.45, 0.08, 0.05, 1.0)
        X_curr.append(o_c["X_t"])

    cum_curr_sem, cum_curr_reh, cum_curr_epi, cum_rout_sem = [], [], [], []
    for k in range(1, T + 1):
        ages = np.arange(k, 0, -1, dtype=float)
        cum_curr_sem.append(float(np.dot(ages**(-0.1), X_curr[:k])))
        cum_curr_epi.append(float(np.dot(ages**(-0.5), X_curr[:k])))
        cum_rout_sem.append(float(np.dot(ages**(-0.1), X_rout[:k])))
        r_reh = [
            min(1.0, sum((k - s + 1)**(-0.5) for s in range(t_i, k + 1, 10))) if (t_i % 3 == 0)
            else (k - t_i + 1)**(-0.5)
            for t_i in range(1, k + 1)
        ]
        cum_curr_reh.append(float(np.dot(r_reh, X_curr[:k])))
    return {
        "t_steps": t_steps,
        "undec_rout": float(sum(X_rout)),
        "undec_curr": float(sum(X_curr)),
        "cum_curr_sem": cum_curr_sem,
        "cum_curr_reh": cum_curr_reh,
        "cum_curr_epi": cum_curr_epi,
        "cum_rout_sem": cum_rout_sem,
    }


def generate_figures(out_dir: str, df_bench: pd.DataFrame, mc_curves: dict) -> None:
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})

    # Figure 0: Self-contained Architecture Schematic (Two-Phase Experiential Loop)
    fig, ax = plt.subplots(figsize=(11.6, 3.7))
    ax.set_xlim(0, 12.1)
    ax.set_ylim(0, 4.25)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.14",
                           facecolor=fc, edgecolor=ec, linewidth=1.35)
        ax.add_patch(p)
        ax.text(x + w/2, y + h - 0.26, title, ha="center", va="top", fontsize=8.8, fontweight="bold", color="#111111")
        ax.text(x + w/2, y + h/2 - 0.22, body, ha="center", va="center", fontsize=7.8, color="#222222", linespacing=1.38)

    box(0.20, 2.35, 2.85, 1.60, "Frozen-Weight LLM + Logs",
        "Trajectory $\\tau_t$ appended\nto flat context / vector store\n(No state transition; Memory Tax)", "#fdecea", "#c62828")
    ax.text(1.62, 1.98, "Passive Logging ($X_t = 0$)", ha="center", fontsize=8.2, color="#c62828", fontweight="bold")

    box(3.55, 2.35, 2.60, 1.60, "Phase 1: Ex-Ante Admission",
        "Valence $V_t = \\tilde{A}_t - \\lambda_F \\Delta F_t$\nConcave Salience $\\Phi(V_t)$\nMDL Surprise $I_t$ & Gate $\\rho_t$", "#e8f0fe", "#1a73e8")
    box(6.60, 2.35, 2.45, 1.60, "Multi-Clock Memory $\\mathcal{M}_t$",
        "Fast Episodic ($d \\approx 0.5$)\nProvisional 'Learn Now'\nSlow Semantic ($d \\approx 0.1$)", "#e6f4ea", "#1e8e3e")
    box(9.50, 2.35, 2.40, 1.60, "Phase 2: Ex-Post Audit",
        "Retrieval Telemetry ($\\hat{g}_t$)\nCausal Lift $\\hat{K}_t^{(T)}$\nUnshielded Harm Check", "#fef7e0", "#f9ab00")

    box(3.55, 0.28, 3.85, 1.40, "Environment & Verifiers ($\\rho_t \\in [0, 1]$)",
        "Formal Prover / Tests ($\\rho=1.0$) | Self-Contrast ($0.6$)\nUntrusted Judge ($0.15$) $\\rightarrow$ Grounded Feedback $r_t$", "#f3e8fd", "#8430ce")
    box(7.85, 0.28, 4.05, 1.40, "Audit Outcomes (Definition 4)",
        "$\\hat{X}_t^{(T)} < 0 \\;\\Rightarrow\\;$ Prune / Rollback ($a_t \\leftarrow 0$)\n$\\hat{X}_t^{(T)} > \\tau_{\\mathrm{sem}} \\;\\Rightarrow\\;$ Slow Clock / Weight Update", "#eef2f6", "#37474f")

    arrow_kw = dict(arrowstyle="->,head_width=0.22,head_length=0.28", lw=1.4, color="#333333")
    ax.annotate("", xy=(6.54, 3.15), xytext=(6.20, 3.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(9.44, 3.15), xytext=(9.10, 3.15), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.85, 2.28), xytext=(4.85, 1.74), arrowprops=arrow_kw)
    ax.annotate("", xy=(10.70, 1.74), xytext=(10.70, 2.28), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.80, 2.28), xytext=(9.35, 1.74),
                arrowprops=dict(arrowstyle="->,head_width=0.22,head_length=0.28", lw=1.35, color="#1e8e3e", ls="--"))

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig0_architecture.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 1: Scenario Boundary Audit
    scen_rows = [(n, *compute_experience(**c).values()) for n, c in SCENARIOS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.7), sharey=True)
    labels = [r[0] for r in scen_rows][::-1]
    Vs = [r[1] for r in scen_rows][::-1]
    Xs = [r[5] for r in scen_rows][::-1]
    PERs = [r[6] for r in scen_rows][::-1]
    y = np.arange(len(labels))

    ax1.barh(y, Vs, color=["#1f77b4" if v >= 0 else "#d62728" for v in Vs], height=0.62, alpha=0.88)
    ax1.axvline(0, color="black", lw=0.8)
    ax1.set_yticks(y)
    ax1.set_yticklabels(labels, fontsize=8.8)
    ax1.set_xlabel("Evaluative Valence $V_t$ (standardized, signed)")
    ax1.set_title("(A) Signed Affective / Outcome Valence")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    for i, v in enumerate(Vs):
        ax1.text(v + (0.16 if v >= 0 else -0.16), i, fmt_signed(v, 2),
                 va="center", ha="left" if v >= 0 else "right", fontsize=8.2)
    ax1.set_xlim(-7.5, 2.8)

    h = 0.35
    x_cols = ["#2ca02c" if x > 1e-6 else ("#d62728" if x < -1e-6 else "#7f7f7f") for x in Xs]
    ax2.barh(y + h / 2, Xs, height=h, color=x_cols, alpha=0.92)
    ax2.barh(y - h / 2, PERs, height=h, color="#ff7f0e", alpha=0.68)
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel("Assigned Learning Priority / Value")
    ax2.set_title("(B) Actionable Experience $X_t$ (Concave $\\Phi$) vs. PER $|\\delta_t|$")
    ax2.grid(axis="x", linestyle="--", alpha=0.35)
    legend_handles = [
        Patch(facecolor="#2ca02c", alpha=0.92, label="Positive Experience ($X_t > 0$)"),
        Patch(facecolor="#d62728", alpha=0.92, label="Toxic Update ($X_t < 0$, Prune)"),
        Patch(facecolor="#ff7f0e", alpha=0.68, label="PER Baseline ($|\\delta_t|$)"),
    ]
    ax2.legend(handles=legend_handles, loc="lower right", frameon=True, fontsize=7.8)
    for i, x in enumerate(Xs):
        ax2.text(x + (0.14 if x >= 0 else -0.14), i + h / 2, fmt_signed(x, 2),
                 va="center", ha="left" if x >= 0 else "right", fontsize=8.0, fontweight="bold")
    ax2.set_xlim(-2.2, 7.6)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig1_scenarios.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: Non-Circular Bayesian Benchmark (10 Controllers)
    short_labels = [
        "Stateless", "FIFO", "PER\n($|\\delta|$)", "Bayes\n($D_{\\mathrm{KL}}$)",
        "Naive\n($V>0$)", "No Comp.\nGate", "No Rel.\nGate", "No Loss\nAsym.",
        "No Ph-2\nAudit", "Ours\n(Full)"
    ]
    net_vals = df_bench["net_mem_val"].values
    struct_accs = df_bench["struct_acc"].values
    contams = df_bench["contam"].values

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.4))
    x_pos = np.arange(len(short_labels))
    bar_cols = ["#7f7f7f", "#8c564b", "#ff7f0e", "#9467bd", "#d62728",
                "#6baed6", "#9ecae1", "#a1d99b", "#bcbddc", "#2ca02c"]
    ax1.bar(x_pos, net_vals, color=bar_cols, width=0.62, alpha=0.92)
    ax1.axhline(0, color="black", lw=0.8)
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(short_labels, fontsize=7.4)
    ax1.set_ylabel("Net Memory Value (vs. Stateless)")
    ax1.set_title("(A) Non-Circular Bayesian Benchmark: Net Memory Value")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    for i, v in enumerate(net_vals):
        ax1.text(i, v + 2.8, fmt_signed(v, 1), ha="center", va="bottom", fontsize=7.3, fontweight="bold")
    ax1.set_ylim(-5, 122)

    w = 0.36
    ax2.bar(x_pos - w / 2, struct_accs, width=w, color="#1f77b4", label="Structured Accuracy (%)")
    ax2.bar(x_pos + w / 2, contams, width=w, color="#d62728", alpha=0.78, label="End Contamination (%)")
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(short_labels, fontsize=7.4)
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(B) Skill Accuracy vs. Memory Contamination")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=7.8)
    ax2.set_ylim(0, 115)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig2_benchmark.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Multi-Clock Retention + GRPO Frontier
    t_steps = mc_curves["t_steps"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.1))
    ax1.plot(t_steps, mc_curves["cum_curr_sem"], lw=2.2, color="#2ca02c",
             label=f"Curriculum Consolidated ($d=0.1$): {mc_curves['cum_curr_sem'][-1]:.1f}")
    ax1.plot(t_steps, mc_curves["cum_curr_reh"], lw=2.0, color="#1f77b4", linestyle="-.",
             label=f"Curriculum Rehearsed ($d=0.5$): {mc_curves['cum_curr_reh'][-1]:.1f}")
    ax1.plot(t_steps, mc_curves["cum_curr_epi"], lw=2.0, color="#ff7f0e", linestyle="--",
             label=f"Curriculum Episodic ($d=0.5$): {mc_curves['cum_curr_epi'][-1]:.1f}")
    ax1.plot(t_steps, mc_curves["cum_rout_sem"], lw=2.0, color="#7f7f7f", linestyle=":",
             label=f"Routine Consolidated ($d=0.1$): {mc_curves['cum_rout_sem'][-1]:.2f}")
    ax1.set_xlabel("Interaction Step $T$")
    ax1.set_ylabel("Cumulative Retained Experience $\\mathcal{X}(T)$")
    ax1.set_title("(A) Multi-Clock Retention & Rehearsal Refresh")
    ax1.grid(alpha=0.35, linestyle="--")
    ax1.legend(loc="upper left", fontsize=7.9)

    p_vals = np.linspace(0.02, 0.98, 200)
    a_plus = (1 - p_vals) / (np.sqrt(p_vals * (1 - p_vals)) + 1e-6)
    a_minus = -p_vals / (np.sqrt(p_vals * (1 - p_vals)) + 1e-6)
    ax2.plot(p_vals, a_plus, lw=2.2, color="#1f77b4", label="Pass Advantage $A^+(p)$")
    ax2.plot(p_vals, a_minus, lw=2.2, color="#d62728", label="Fail Advantage $A^-(p)$")
    ax2.axvspan(0.0, 0.05, color="#7f7f7f", alpha=0.18, label="Zero-Variance Collapse Zones")
    ax2.axvspan(0.95, 1.0, color="#7f7f7f", alpha=0.18)
    ax2.axhline(0, color="black", lw=0.8)
    ax2.set_xlabel("Prior Policy Success Probability $p$")
    ax2.set_ylabel("Asymptotic GRPO Advantage $\\tilde{A}(q,o)$")
    ax2.set_title("(B) Edge-of-Competence Advantage Frontier")
    ax2.set_ylim(-6.0, 6.0)
    ax2.grid(alpha=0.35, linestyle="--")
    ax2.legend(loc="upper right", fontsize=7.9)
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig3_multiclock_grpo.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    aff_diff, lin50, conc50 = run_affine_and_outlier_checks()
    print(f"Affine invariance diff (1000x + 5000): {aff_diff:.3e}")
    print(f"50-sigma multiplier: Linear={lin50:.2f}x vs Concave={conc50:.2f}x")
    mc = run_monte_carlo_audit()
    print("Monte Carlo invariance (%):", {k: round(v, 2) for k, v in mc.items()})
    df_b = run_noncircular_bayesian_benchmark(n_seeds=50, T=400, M_max=8, trap_penalty=-8.0)
    print("\n=== NON-CIRCULAR BAYESIAN BENCHMARK (trap=-8.0) ===")
    print(df_b.to_string(index=False))
    df_hi = run_noncircular_bayesian_benchmark(n_seeds=50, T=400, M_max=8, trap_penalty=-20.0)
    print("\n=== HIGH-SEVERITY PARETO AUDIT (trap=-20.0: Symmetric vs Full Loss-Averse) ===")
    print(df_hi[df_hi["Controller"].isin(["Ours w/o Salience Asym.", "Ours (Full Two-Phase X_t)"])].to_string(index=False))
    mc_c = compute_multiclock_curves(T=50)
    print(
        f"\nMulti-Clock (T=50): Routine Undec={mc_c['undec_rout']:.2f}, Consol={mc_c['cum_rout_sem'][-1]:.2f} | "
        f"Curr Undec={mc_c['undec_curr']:.2f}, Epi={mc_c['cum_curr_epi'][-1]:.2f}, "
        f"Reh={mc_c['cum_curr_reh'][-1]:.2f}, Consol={mc_c['cum_curr_sem'][-1]:.2f}, "
        f"Ratio={mc_c['cum_curr_sem'][-1]/mc_c['cum_rout_sem'][-1]:.1f}x"
    )
    generate_figures(os.path.join(os.path.dirname(__file__), "..", "figures"), df_b, mc_c)
    print("All 4 figures generated successfully.")