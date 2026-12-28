from pathlib import Path

from termux_spam_detector import fit, load_data, predict


def test_standalone_classifier():
    model = fit(
        [
            "hello, are we still meeting today?",
            "please call me when you arrive",
            "win a free prize now",
            "urgent claim your cash prize",
        ],
        ["ham", "ham", "spam", "spam"],
    )

    assert predict(model, "call me today")["label"] == "ham"
    assert predict(model, "claim your free cash prize")["label"] == "spam"


def test_load_dataset(tmp_path):
    dataset = tmp_path / "sms.tsv"
    dataset.write_text("ham\tHello there\nspam\tWin cash now\n", encoding="utf-8")

    texts, labels = load_data(dataset)

    assert texts == ["Hello there", "Win cash now"]
    assert labels == ["ham", "spam"]
