#!/usr/bin/env python3
"""End-to-end runnable quickstart demo for MoER (no GPU or large cache required).

Demonstrates all three capabilities of the MoER framework in ~2 seconds:
  1. MoE-Router Plug-In (Section 4.1): zero-embedding query representation + Jensen cost head
  2. Standalone MoER 3-Hop Cascade (Section 4.2, Algorithm 1):
       - Step 1: Training-free Nadaraya-Watson query retrieval (Eqs. 3, 4a-4b)
       - Step 2: Style-debiased ZCA whitening (Eq. 5) + 0-HP Single-Kernel Verifier (Eq. 6)
       - Step 3: Progressive 3-hop cascade A -> B -> C with exact realized cost billing (Eq. 7)
  3. Zero-Label Newcomer Onboarding (Section 4.3, Eq. 8): 0-Label LOMO on an unseen model
"""

from __future__ import annotations

import numpy as np

from moer import (
    JensenCostHead,
    MoERCascade,
    MoEPlugInEncoder,
    OfflineRoutingBank,
    SingleKernelVerifier,
    ZeroLabelLOMO,
    evaluate_cascade_grid,
    hellinger,
    within_model_auroc,
)


def make_demo_pool(n_tr: int = 240, n_te: int = 120, n_models: int = 5, n_layers: int = 16, n_experts: int = 64, seed: int = 42):
    rng = np.random.default_rng(seed)
    n_all = n_tr + n_te
    skills = rng.integers(0, 4, size=n_all)
    # Complementary 5-model pool spanning 4 latent capability clusters
    skill_acc = np.array(
        [
            [0.88, 0.32, 0.35, 0.72, 0.60],
            [0.30, 0.90, 0.38, 0.50, 0.86],
            [0.34, 0.35, 0.90, 0.84, 0.78],
            [0.62, 0.55, 0.40, 0.88, 0.92],
        ],
        dtype=np.float64,
    )
    base_costs = np.array([0.08, 0.16, 0.25, 0.55, 1.00], dtype=np.float64)
    grades = (rng.random((n_all, n_models)) < skill_acc[skills]).astype(np.float64)
    costs = base_costs[None, :] * rng.uniform(0.85, 1.15, size=(n_all, n_models))

    # Query routing distributions (S0 prompt + Sk short draft)
    q_proto = rng.normal(0.0, 1.6, size=(4, n_layers, n_experts))
    ls0 = q_proto[skills] + rng.normal(0.0, 0.65, size=(n_all, n_layers, n_experts))
    lsk = q_proto[skills] * 1.15 + rng.normal(0.0, 0.65, size=(n_all, n_layers, n_experts))
    p_s0 = np.exp(ls0 - ls0.max(axis=-1, keepdims=True))
    p_s0 = (p_s0 / p_s0.sum(axis=-1, keepdims=True)).astype(np.float32)
    p_sk = np.exp(lsk - lsk.max(axis=-1, keepdims=True))
    p_sk = (p_sk / p_sk.sum(axis=-1, keepdims=True)).astype(np.float32)

    # Response routing distributions: strong model style offset (Obs. 3) + correctness signal (Obs. 2)
    style = rng.normal(0.0, 2.0, size=(n_models, n_layers, n_experts))
    corr_dir = rng.normal(0.0, 1.1, size=(4, n_layers, n_experts))

    def _resp(noise: float) -> tuple[np.ndarray, np.ndarray]:
        lb = np.zeros((n_all, n_models, n_layers, n_experts), dtype=np.float64)
        for m in range(n_models):
            sign = (2.0 * grades[:, m] - 1.0)[:, None, None]
            lb[:, m] = style[m][None] + sign * corr_dir[skills] + rng.normal(0.0, noise, size=(n_all, n_layers, n_experts))
        le = lb + rng.normal(0.0, 0.35, size=lb.shape)
        pb = np.exp(lb - lb.max(axis=-1, keepdims=True))
        pb = (pb / pb.sum(axis=-1, keepdims=True)).astype(np.float32)
        pe = np.exp(le - le.max(axis=-1, keepdims=True))
        pe = (pe / pe.sum(axis=-1, keepdims=True)).astype(np.float32)
        return pb, pe

    pb1, pe1 = _resp(0.8)
    pb2, pe2 = _resp(0.85)
    return {
        "p_s0_tr": p_s0[:n_tr], "p_s0_te": p_s0[n_tr:],
        "p_sk_tr": p_sk[:n_tr], "p_sk_te": p_sk[n_tr:],
        "pb1_tr": pb1[:n_tr], "pb1_te": pb1[n_tr:],
        "pe1_tr": pe1[:n_tr], "pe1_te": pe1[n_tr:],
        "pb2_tr": pb2[:n_tr], "pb2_te": pb2[n_tr:],
        "pe2_tr": pe2[:n_tr], "pe2_te": pe2[n_tr:],
        "y_tr": grades[:n_tr], "y_te": grades[n_tr:],
        "c_tr": costs[:n_tr], "c_te": costs[n_tr:],
    }


def main() -> None:
    print("=" * 72)
    print("  MoER Quickstart Demo (Sections 4.1, 4.2, and 4.3)")
    print("=" * 72)
    d = make_demo_pool()
    v_tr = np.full_like(d["c_tr"], 0.008)
    v_te = np.full_like(d["c_te"], 0.008)

    # 1. Build shared Offline Routing Bank M_train
    bank = OfflineRoutingBank.build(
        d["p_s0_tr"], d["p_sk_tr"],
        [d["pb1_tr"], d["pb2_tr"]],
        [d["pe1_tr"], d["pe2_tr"]],
        d["y_tr"], d["c_tr"],
        verify_costs_tr=v_tr,
        max_dim=128,
    )

    # 2. Fit 0-HP Single-Kernel Verifier (Eq. 6) strictly inside training fold
    verifier, p_oof = SingleKernelVerifier(m_landmarks=400).fit(
        bank.z_train_list, bank.grades, q_train=bank.q_train, return_oof=True
    )
    cascade = MoERCascade(bank, verifier)

    # 3. Online inference: Step 1 -> Step 2 -> Step 3 (T=1 vs T=3)
    q_te, p0_te, c0_te = cascade.predict_step1(d["p_s0_te"], d["p_sk_te"])
    pv_te = cascade.verify_batch(q_te, [d["pb1_te"], d["pb2_te"]], [d["pe1_te"], d["pe2_te"]])

    res_t1 = evaluate_cascade_grid(p0_te, c0_te, pv_te, d["y_te"], d["c_te"], v_te, bank.verify_costs_hat, max_hops=1)
    res_t3 = evaluate_cascade_grid(p0_te, c0_te, pv_te, d["y_te"], d["c_te"], v_te, bank.verify_costs_hat, max_hops=3)

    print(f"\n[Section 4.2] Standalone MoER Cascade (Multi-MoE, 0-HP Single-Kernel):")
    print(f"  Best-Single Reference : Score = {res_t3['best_single_score']:.2f}%  (Cost = {res_t3['best_single_cost']:.3f})")
    print(f"  Step 1 Only (T=1)     : ML-AUROC = {100*within_model_auroc(p0_te, d['y_te']):.2f}% | AIQ = {res_t1['aiq']:.2f}% | Score@BS = {res_t1['score_at_bs']:.2f}% | Sav95% = {res_t1['sav95']:.1f}%")
    print(f"  MoER 3-Hop  (T=3)     : VerAUC   = {res_t3['ver_auc']:.2f}% | AIQ = {res_t3['aiq']:.2f}% | Score@BS = {res_t3['score_at_bs']:.2f}% | Sav95% = {res_t3['sav95']:.1f}%")

    # 4. Section 4.1 MoE-Router Plug-In representation
    plug = MoEPlugInEncoder(svd_dim=64).fit(d["p_s0_tr"], d["p_sk_tr"], d["y_tr"])
    x_tr = plug.transform(d["p_s0_tr"], d["p_sk_tr"])
    x_te = plug.transform(d["p_s0_te"], d["p_sk_te"])
    c_pred = JensenCostHead().fit(x_tr, d["c_tr"]).predict(x_te)
    print(f"\n[Section 4.1] MoE-Router Plug-In (0-Emb): phi_q shape = {x_te.shape}, mean cost MAE = {np.abs(c_pred - d['c_te']).mean():.4f}")

    # 5. Section 4.3 Zero-Label LOMO onboarding holding out model 4
    z_deep = hellinger(d["pb1_tr"][:, :, 8:, :]).reshape(len(d["y_tr"]), 5, -1)
    lomo = ZeroLabelLOMO().fit(z_deep[:, :4, :], d["y_tr"][:, :4])
    r_hat_new = lomo.predict_newcomer_grades(z_deep[:, 4, :], z_deep[:, :4, :], d["y_tr"][:, :4])
    corr = float(np.corrcoef(r_hat_new, d["y_tr"][:, 4])[0, 1])
    print(f"\n[Section 4.3] Zero-Label LOMO Onboarding (held-out model 4, 0 newcomer grades):")
    print(f"  Estimated vs. true grade correlation = {corr:.3f}, mean grade = {r_hat_new.mean():.3f} (true {d['y_tr'][:, 4].mean():.3f})")
    print("=" * 72)


if __name__ == "__main__":
    main()
