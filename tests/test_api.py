"""HTTP behaviour of /health, /predict, /explain against a tiny synthetic model.

TestClient calls the app in memory (no server, no network). Using it as a context
manager (`with TestClient(app) as client`) runs the startup code that loads the model.
"""

import json
import math
import shutil
import time

import numpy as np
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("lightgbm")

from fastapi.testclient import TestClient  # noqa: E402

from credit_risk.api.app import create_app  # noqa: E402
from credit_risk.predict import METADATA_FILE  # noqa: E402
from payloads import valid_request  # noqa: E402


@pytest.fixture(scope="module")
def client(served_model_dir):
    with TestClient(create_app(served_model_dir)) as c:
        yield c


def model_variant(src, tmp_path, **changes):
    """Copy of the served model directory with some metadata fields changed."""
    shutil.copytree(src, tmp_path, dirs_exist_ok=True)
    meta = json.loads((tmp_path / METADATA_FILE).read_text())
    meta.update(changes)
    (tmp_path / METADATA_FILE).write_text(json.dumps(meta))
    return tmp_path


# ---------------------------------------------------------------------- health + predict
def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["model_version"] == "test-model" and "scikit-learn" in body["versions"]


@pytest.mark.parametrize("with_bureau", [True, False])
def test_predict_valid(client, with_bureau):
    r = client.post("/predict", json=valid_request(with_bureau))
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 < body["p_default"] < 1.0
    assert body["band"] in {"approve", "review", "decline"}
    assert body["t_low"] < body["t_high"]


def test_predict_equals_direct_model_call(client, served_model_dir):
    """The HTTP layer adds nothing to the number: same as calling the model directly."""
    from credit_risk.api.schemas import ScoringRequest
    from credit_risk.predict import load_model, requests_to_frame

    loaded = load_model(served_model_dir)
    X = requests_to_frame([ScoringRequest.model_validate(valid_request())], loaded.input_columns)
    expected = loaded.model.predict_proba(X)[0, 1]
    assert client.post("/predict", json=valid_request()).json()["p_default"] == pytest.approx(expected)


# ---------------------------------------------------------------------- 422s
def test_missing_field_is_422(client):
    body = valid_request()
    del body["application"]["EXT_SOURCE_3"]
    r = client.post("/predict", json=body)
    assert r.status_code == 422
    assert any("EXT_SOURCE_3" in str(e["loc"]) for e in r.json()["detail"])


@pytest.mark.parametrize("where", ["application", "bureau"])
def test_unknown_field_is_422(client, where):
    body = valid_request()
    body[where]["SURPRISE"] = 1
    assert client.post("/predict", json=body).status_code == 422


def test_protected_attribute_is_rejected(client):
    body = valid_request()
    body["application"]["CODE_GENDER"] = "F"
    assert client.post("/predict", json=body).status_code == 422


def test_inconsistent_bureau_is_422(client):
    body = valid_request()
    body["bureau"]["BUREAU_N_ACTIVE"] = 99
    assert client.post("/explain", json=body).status_code == 422


def test_unseen_category_still_scores(client):
    body = valid_request()
    body["application"]["ORGANIZATION_TYPE"] = "Space agency"
    assert client.post("/predict", json=body).status_code == 200


# ---------------------------------------------------------------------- bands
def test_band_edges(client, served_model_dir, tmp_path):
    """p == t_low -> approve; t_low < p == t_high -> review; p > t_high -> decline."""
    p = client.post("/predict", json=valid_request()).json()["p_default"]
    cases = [
        ({"t_low": p, "t_high": min(p + 0.1, 1.0)}, "approve"),
        ({"t_low": p - 1e-9, "t_high": p}, "review"),
        ({"t_low": p - 2e-9, "t_high": p - 1e-9}, "decline"),
    ]
    for i, (thresholds, band) in enumerate(cases):
        model_dir = model_variant(served_model_dir, tmp_path / str(i), **thresholds)
        with TestClient(create_app(model_dir)) as c:
            assert c.post("/predict", json=valid_request()).json()["band"] == band, thresholds


# ---------------------------------------------------------------------- explain
def test_explain_shape_and_units(client):
    r = client.post("/explain", params={"top_k": 3}, json=valid_request())
    assert r.status_code == 200, r.text
    body = r.json()
    reasons = body["reasons"]
    assert 1 <= len(reasons) <= 3
    pushes = [x["contribution_log_odds"] for x in reasons]
    assert all(v > 0 for v in pushes) and pushes == sorted(pushes, reverse=True)
    for x in reasons:
        assert x["odds_multiplier"] == pytest.approx(math.exp(x["contribution_log_odds"]), rel=1e-3)
    assert body["p_default"] == client.post("/predict", json=valid_request()).json()["p_default"]


def test_explain_shows_category_names_not_codes(client):
    body = valid_request()
    body["application"]["EXT_SOURCE_2"] = 0.01  # very risky: many upward pushes
    reasons = client.post("/explain", params={"top_k": 20}, json=body).json()["reasons"]
    for x in reasons:
        if x["feature"] == "OCCUPATION_TYPE":
            assert x["value"] == "Laborers"
        if x["feature"] == "EXT_SOURCE_1":
            assert x["value"] == "missing"


@pytest.mark.parametrize("top_k", [0, 21])
def test_explain_top_k_bounds(client, top_k):
    assert client.post("/explain", params={"top_k": top_k}, json=valid_request()).status_code == 422


# ---------------------------------------------------------------------- startup failures
def test_startup_fails_without_model(tmp_path):
    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(tmp_path)):
            pass


def test_startup_fails_on_incompatible_library_version(served_model_dir, tmp_path):
    meta = json.loads((served_model_dir / METADATA_FILE).read_text())
    versions = {**meta["versions"], "scikit-learn": "0.24.2"}
    with pytest.raises(RuntimeError, match="scikit-learn"):
        with TestClient(create_app(model_variant(served_model_dir, tmp_path, versions=versions))):
            pass


def test_startup_fails_when_schema_and_model_disagree(served_model_dir, tmp_path):
    meta = json.loads((served_model_dir / METADATA_FILE).read_text())
    cols = meta["input_columns"] + ["NEW_FEATURE"]
    with pytest.raises(RuntimeError, match="NEW_FEATURE"):
        with TestClient(create_app(model_variant(served_model_dir, tmp_path, input_columns=cols))):
            pass


# ---------------------------------------------------------------------- latency (sanity)
def test_latency_sanity(client):
    """Tiny model, in-process: catches accidental slow paths. The real p95 check against
    the production model is scripts/latency_check.py."""
    client.post("/predict", json=valid_request())  # warm-up
    times = []
    for _ in range(30):
        start = time.perf_counter()
        client.post("/predict", json=valid_request())
        times.append(time.perf_counter() - start)
    assert np.quantile(times, 0.95) < 0.3
