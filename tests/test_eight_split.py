import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from moer import RetrievalPlugin, verification_plugin
from moer.replay import replay


def test_verification():
    calls = []

    def answer(model):
        calls.append(model)
        return str(model)

    bank = [[0.0, 0.1, 0.8], [0.2, 0.5, 0.9]]
    win, _, _ = verification_plugin(1, bank, answer, lambda i, a: 0.5, 0.7)
    assert calls == [1, 2] and win == 1
    calls.clear()
    win, _, _ = verification_plugin(0, bank, answer, lambda i, a: 0.7, 0.7)
    assert calls == [0] and win == 0
    win, _, _ = verification_plugin(
        2, bank, answer, lambda i, a: 0.3 if i == 2 else 0.6, 0.7
    )
    assert win == 1


def test_bank():
    q = np.eye(5)
    y = np.eye(5, 2)
    oof = np.full_like(y, 0.5)
    cost = y + 2
    a = RetrievalPlugin(2).fit(q, y, cost, oof)
    b = RetrievalPlugin(5).fit(q, y, cost, oof)
    for x, z in zip(a.predict(q, oof), b.predict(q, oof), strict=True):
        np.testing.assert_allclose(x, z)
    with pytest.raises(ValueError):
        a.fit(q, y, cost, oof[:2])
    with pytest.raises(ValueError):
        a.predict(q, oof[:1])


def test_sample():
    logs = Path(__file__).resolve().parents[1] / "logs"
    p = logs / "sample/openspec_ID.npz"
    assert (
        hashlib.sha256(p.read_bytes()).hexdigest()
        == json.loads((logs / "assets.json").read_text())[p.name]["sha256"]
    )
    r = replay(p, "openspec_ID", "cascade")
    assert (r["folds"], r["rows"]) == (5, 940)
    np.testing.assert_allclose(
        r["methods"]["Multi"], [74.42, 77.98, 92.82, 91.27], atol=0.01
    )


def test_external_replay():
    path = Path(__file__).resolve().parents[1] / "logs/sample/openspec_ID.npz"
    r = replay(path, "openspec_ID", "cascade", cost="external")
    np.testing.assert_allclose(
        r["methods"]["Multi"], [75.80, 78.09, 92.82, 91.27], atol=0.01
    )
    g = replay(path, "openspec_ID", "generative", cost="external")
    assert not g["frozen"]
    for method, expected in [
        ("llm_cost_aware/MoER-Full", [67.32, 74.40, 50.73]),
        ("arch_cost_aware/MoER-Full", [72.43, 77.34, 79.98]),
    ]:
        np.testing.assert_allclose(g["methods"][method], expected, atol=0.01)
    with pytest.raises(ValueError, match="Unknown cost"):
        replay(path, "openspec_ID", cost="typo")
