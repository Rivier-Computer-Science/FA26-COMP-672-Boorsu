from pathlib import Path

import joblib

from predict import predict

bundle = joblib.load(Path(__file__).resolve().parents[1] / "models" / "bigram_lr.joblib")


def test_normal_input():
    assert predict("a wonderful, moving film", bundle)["label"] == "positive"
    assert predict("a dull and stupid mess", bundle)["label"] == "negative"


def test_boundary_input():
    for text in ("", "   ", "?!...", None, "zzzqqq xxyyzz"):
        assert predict(text, bundle)["label"] == "undecided"
    assert predict("a wonderful zzzqqq", bundle)["unknown_words"] == ["zzzqqq"]
