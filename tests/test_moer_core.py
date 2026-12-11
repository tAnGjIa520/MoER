"""Unit tests verifying every core equation and invariant of the MoER package."""

from __future__ import annotations

import numpy as np
import pytest

from moer import (
    CascadePolicy,
    JensenCostHead,
    LinearVerifier,
    MoERCascade,
    MoEPlugInEncoder,
    NadarayaWatsonVerifier,
    OfflineRoutingBank,
    QueryEncoder,
    QueryRetriever,
    ResponseDebiaser,
    SingleKernelVerifier,
    ZeroLabelLOMO,
    aiq,
    compute_pareto_frontier,
    evaluate_cascade_grid,
    hellinger,
    normalized_entropy,
    paired_bootstrap_ci,
    sav95,
    within_model_auroc,
)


def _make_synthetic_moe_dataset(
    n_tr: int = 160,
    n_te: int = 100,
    n_models: int = 5,
    n_layers: int = 12,
    n_experts: int = 32,
    seed: int = 7,
) -> dict[str, np.ndarray]:
    """Generate synthetic simplex routing distributions with latent task & correctness signals."""
    rng = np.random.default_rng(seed)
    n_all = n_tr + n_te

    # 3 latent domains/skills
    skills = rng.integers(0, 3, size=n_all)
    # Skill-dependent model accuracy matrix (complementary pool)
    skill_acc = np.array(
        [
            [0.88, 0.30, 0.30, 0.88, 0.55],
            [0.30, 0.88, 0.35, 0.40, 0.92],
            [0.35, 0.30, 0.90, 0.85, 0.90],
        ],
        dtype=np.float64,
    )[:, :n_models]
    base_costs = np.linspace(0.1, 1.0, n_models)

    probs_acc = skill_acc[skills]
    grades = (rng.random((n_all, n_models)) < probs_acc).astype(np.float64)
    costs = base_costs[None, :] * rng.uniform(0.8, 1.2, size=(n_all, n_models))

    # Query routing logits aligned with latent skill
    skill_q_proto = rng.normal(0.0, 1.5, size=(3, n_layers, n_experts))
    logits_s0 = skill_q_proto[skills] + rng.normal(0.0, 0.6, size=(n_all, n_layers, n_experts))
    logits_sk = skill_q_proto[skills] * 1.2 + rng.normal(0.0, 0.6, size=(n_all, n_layers, n_experts))
    p_s0 = np.exp(logits_s0 - logits_s0.max(axis=-1, keepdims=True))
    p_s0 = (p_s0 / p_s0.sum(axis=-1, keepdims=True)).astype(np.float32)
    p_sk = np.exp(logits_sk - logits_sk.max(axis=-1, keepdims=True))
    p_sk = (p_sk / p_sk.sum(axis=-1, keepdims=True)).astype(np.float32)

    # Response routing logits: model-specific style offset (Obs. 3) + correctness vector (Obs. 2)
    style_offset = rng.normal(0.0, 1.8, size=(n_models, n_layers, n_experts))
    correct_dir = rng.normal(0.0, 1.2, size=(3, n_layers, n_experts))

    def _make_resp(scale: float) -> tuple[np.ndarray, np.ndarray]:
        logits_b = np.zeros((n_all, n_models, n_layers, n_experts), dtype=np.float64)
        for m in range(n_models):
            sign = (2.0 * grades[:, m] - 1.0)[:, None, None]
            logits_b[:, m] = (
                style_offset[m][None, :, :]
                + scale * sign * correct_dir[skills]
                + rng.normal(0.0, 0.7, size=(n_all, n_layers, n_experts))
            )
        logits_e = logits_b + rng.normal(0.0, 0.3, size=logits_b.shape)
        pb = np.exp(logits_b - logits_b.max(axis=-1, keepdims=True))
        pb = (pb / pb.sum(axis=-1, keepdims=True)).astype(np.float32)
        pe = np.exp(logits_e - logits_e.max(axis=-1, keepdims=True))
        pe = (pe / pe.sum(axis=-1, keepdims=True)).astype(np.float32)
        return pb, pe

    pb1, pe1 = _make_resp(1.0)
    pb2, pe2 = _make_resp(0.9)
    return {
        "p_s0_tr": p_s0[:n_tr],
        "p_s0_te": p_s0[n_tr:],
        "p_sk_tr": p_sk[:n_tr],
        "p_sk_te": p_sk[n_tr:],
        "pb1_tr": pb1[:n_tr],
        "pb1_te": pb1[n_tr:],
        "pe1_tr": pe1[:n_tr],
        "pe1_te": pe1[n_tr:],
        "pb2_tr": pb2[:n_tr],
        "pb2_te": pb2[n_tr:],
        "pe2_tr": pe2[:n_tr],
        "pe2_te": pe2[n_tr:],
        "y_tr": grades[:n_tr],
        "y_te": grades[n_tr:],
        "c_tr": costs[:n_tr],
        "c_te": costs[n_tr:],
    }


def test_entropy_and_hellinger_invariants() -> None:
    uniform = np.full((4, 16), 1.0 / 16.0, dtype=np.float32)
    onehot = np.zeros((4, 16), dtype=np.float32)
    onehot[:, 3] = 1.0
    assert np.allclose(normalized_entropy(uniform), 1.0, atol=1e-5)
    assert np.allclose(normalized_entropy(onehot), 0.0, atol=1e-5)
    h = hellinger(uniform)
    assert np.allclose(np.sum(h**2, axis=-1), 1.0, atol=1e-5)


def test_query_encoder_and_step1_retrieval() -> None:
    d = _make_synthetic_moe_dataset()
    enc = QueryEncoder(idf_pow=0.80)
    q_tr = enc.fit_transform(d["p_s0_tr"], d["p_sk_tr"])
    q_te = enc.transform(d["p_s0_te"], d["p_sk_te"])
    assert np.allclose(np.linalg.norm(q_tr, axis=-1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(q_te, axis=-1), 1.0, atol=1e-5)

    ret = QueryRetriever(tau_q=0.08)
    p0, c0 = ret.predict(q_te, q_tr, d["y_tr"], d["c_tr"])
    assert p0.shape == d["y_te"].shape
    assert np.all((p0 >= 0.0) & (p0 <= 1.0))
    assert np.all(c0 >= 0.0)
    assert within_model_auroc(p0, d["y_te"]) > 0.65


def test_response_debiaser_removes_model_identity_and_preserves_correctness() -> None:
    d = _make_synthetic_moe_dataset()
    deb = ResponseDebiaser(max_dim=64, per_model_center=True, use_whitening=True)
    z_tr = deb.fit_transform(d["pb1_tr"], d["pe1_tr"])
    z_te = deb.transform(d["pb1_te"], d["pe1_te"])
    assert z_tr.shape == (160, 5, 64)
    assert np.allclose(np.linalg.norm(z_te, axis=-1), 1.0, atol=1e-5)
    # Single-model online transform matches batched transform
    z_m2 = deb.transform(d["pb1_te"][:, 2], d["pe1_te"][:, 2], model_idx=2)
    assert np.allclose(z_m2, z_te[:, 2], atol=1e-5)


def test_single_and_multi_moe_cascade_end_to_end() -> None:
    d = _make_synthetic_moe_dataset()
    v_cost_tr = np.full_like(d["c_tr"], 0.01)
    v_cost_te = np.full_like(d["c_te"], 0.01)

    bank = OfflineRoutingBank.build(
        d["p_s0_tr"],
        d["p_sk_tr"],
        [d["pb1_tr"], d["pb2_tr"]],
        [d["pe1_tr"], d["pe2_tr"]],
        d["y_tr"],
        d["c_tr"],
        verify_costs_tr=v_cost_tr,
        max_dim=64,
    )
    verifier, p_oof = SingleKernelVerifier(m_landmarks=200).fit(
        bank.z_train_list, bank.grades, q_train=bank.q_train, return_oof=True
    )
    assert p_oof.shape == d["y_tr"].shape
    assert within_model_auroc(p_oof, d["y_tr"]) > 0.80

    cascade = MoERCascade(bank, verifier)
    q_te, p0_te, c0_te = cascade.predict_step1(d["p_s0_te"], d["p_sk_te"])
    pv_te = cascade.verify_batch(q_te, [d["pb1_te"], d["pb2_te"]], [d["pe1_te"], d["pe2_te"]])
    assert within_model_auroc(pv_te, d["y_te"]) > 0.85

    # Single-model online prediction matches batched prediction
    z_te_m0 = [
        deb.transform(pb[:, 0], pe[:, 0], model_idx=0)
        for deb, pb, pe in zip(bank.response_debiasers, [d["pb1_te"], d["pb2_te"]], [d["pe1_te"], d["pe2_te"]])
    ]
    pv_m0 = verifier.predict(z_te_m0, q_test=q_te, model_idx=0)
    assert np.allclose(pv_m0, pv_te[:, 0], atol=1e-5)

    # Alternative verifiers (MoER-NW and MoER-Linear)
    p_nw = NadarayaWatsonVerifier(k_neighbors=16).fit(bank.z_train_list, bank.grades).predict(
        [deb.transform(pb, pe) for deb, pb, pe in zip(bank.response_debiasers, [d["pb1_te"], d["pb2_te"]], [d["pe1_te"], d["pe2_te"]])]
    )
    p_lin = LinearVerifier().fit(bank.z_train_list, bank.grades).predict(
        [deb.transform(pb, pe) for deb, pb, pe in zip(bank.response_debiasers, [d["pb1_te"], d["pb2_te"]], [d["pe1_te"], d["pe2_te"]])]
    )
    assert within_model_auroc(p_nw, d["y_te"]) > 0.75
    assert within_model_auroc(p_lin, d["y_te"]) > 0.80

    # Algorithm 1 3-hop cascade policy & Pareto evaluation
    pol = CascadePolicy(lam1=0.5, lam2=0.1, lam3=0.015, theta1=0.75, theta2=0.60, tau_skip=0.96, max_hops=3)
    out = MoERCascade.run_policy(p0_te, c0_te, pv_te, d["y_te"], d["c_te"], v_cost_te, bank.verify_costs_hat, pol)
    assert 0.0 <= out["score"] <= 1.0
    assert out["cost"] > 0.0

    summary = evaluate_cascade_grid(p0_te, c0_te, pv_te, d["y_te"], d["c_te"], v_cost_te, bank.verify_costs_hat, max_hops=3)
    assert summary["score_at_bs"] >= summary["best_single_score"] - 1e-6
    assert summary["sav95"] is not None and summary["sav95"] > 0.0


def test_plugin_and_lomo_and_bootstrap() -> None:
    d = _make_synthetic_moe_dataset()
    plug = MoEPlugInEncoder(svd_dim=32)
    x_tr = plug.fit_transform(d["p_s0_tr"], d["p_sk_tr"], d["y_tr"])
    x_te = plug.transform(d["p_s0_te"], d["p_sk_te"])
    assert x_tr.shape == (160, 32)
    assert x_te.shape == (100, 32)

    cost_head = JensenCostHead().fit(x_tr, d["c_tr"])
    c_pred = cost_head.predict(x_te)
    assert c_pred.shape == d["c_te"].shape and np.all(c_pred >= 0.0)

    # Zero-label LOMO onboarding holding out model 4
    z_all_tr = hellinger(d["pb1_tr"][:, :, 6:, :]).reshape(160, 5, -1)
    lomo = ZeroLabelLOMO().fit(z_all_tr[:, :4, :], d["y_tr"][:, :4])
    r_hat_new = lomo.predict_newcomer_grades(z_all_tr[:, 4, :], z_all_tr[:, :4, :], d["y_tr"][:, :4])
    assert r_hat_new.shape == (160,)
    assert np.all((r_hat_new >= 0.0) & (r_hat_new <= 1.0))

    # Pareto + bootstrap helpers
    hc, hs = compute_pareto_frontier([0.2, 0.5, 1.0], [0.6, 0.85, 0.9])
    assert aiq(hc, hs, 0.2, 1.0) > 0.75
    assert sav95(hc, hs, 0.9, 1.0) is not None
    mean_d, lo, hi = paired_bootstrap_ci(np.ones(50), np.zeros(50), n_resamples=200)
    assert pytest.approx(mean_d) == 1.0 and lo <= mean_d <= hi
