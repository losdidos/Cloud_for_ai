import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

import app as webapp


@pytest.fixture
def client(tmp_path):
    # small fake model, so the test does not need the real data
    model = make_pipeline(TfidfVectorizer(), LogisticRegression())
    model.fit(["win free money", "claim your prize", "see you at lunch", "call me later"],
              [1, 1, 0, 0])
    joblib.dump(model, tmp_path / "model.pkl")
    webapp.MODEL_PATH = str(tmp_path / "model.pkl")
    return webapp.app.test_client()


def test_homepage_loads(client):
    assert client.get("/").status_code == 200


def test_prediction_is_shown(client):
    page = client.post("/", data={"text": "claim your free prize"}).data
    assert b"SPAM" in page or b"HAM" in page