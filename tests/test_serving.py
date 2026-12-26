"""Exercise every checked-in cutoff and reject mismatched requests."""

from fastapi.testclient import TestClient

from src.api.main import app


def test_exported_models():
    with TestClient(app) as client:
        samples = client.get("/cells/samples").json()["samples"]
        assert samples
        cell_id = samples[0]["cell_id"]
        observed = set()
        for sample in samples:
            if sample["cell_id"] != cell_id:
                continue
            observed.add(sample["cutoff_k"])
            for coverage in (0.8, 0.9, 0.95):
                result = client.post("/predict", json={**sample, "nominal_coverage": coverage})
                assert result.status_code == 200
                body = result.json()
                assert (
                    body["interval_low_cycles"]
                    <= body["predicted_eol_cycles"]
                    <= body["interval_high_cycles"]
                )
                assert body["cutoff_k"] == sample["cutoff_k"]
                assert body["top_contributions"]
        assert observed == {10, 20, 30, 50, 75, 100}
        for change in ({"cutoff_k": 99}, {"features": {"invalid": 1}}, {"nominal_coverage": 0.93}):
            assert client.post("/predict", json={**samples[0], **change}).status_code == 422
