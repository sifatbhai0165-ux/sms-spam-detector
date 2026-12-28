from pathlib import Path

from spam_detector import build_model, load_data, predict, train


def test_load_data():
    texts, labels = load_data(Path(__file__).parents[1] / "data" / "sms.tsv")
    assert len(texts) == len(labels)
    assert len(texts) >= 5500
    assert set(labels) == {"ham", "spam"}


def test_train_and_predict(tmp_path):
    root = Path(__file__).parents[1]
    model_path = tmp_path / "sms_spam.joblib"
    report = train(root / "data" / "sms.tsv", model_path)

    assert report["accuracy"] > 0.90
    assert report["spam"]["recall"] > 0.85

    result = predict(model_path, "URGENT! You have won a free prize. Call now.")
    assert result["label"] in {"ham", "spam"}
    assert 0 <= result["confidence"] <= 1


def test_pipeline_fit():
    model = build_model()
    model.fit(["hello friend", "win cash now"], ["ham", "spam"])
    assert set(model.classes_) == {"ham", "spam"}
