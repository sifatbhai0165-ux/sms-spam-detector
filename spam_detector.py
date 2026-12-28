import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "sms.tsv"
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "sms_spam.joblib"


def load_data(path: Path) -> tuple[list[str], list[str]]:
    frame = pd.read_csv(path, sep="\t", header=None, names=["label", "text"])
    if set(frame.columns) != {"label", "text"}:
        raise ValueError("Le fichier doit avoir deux colonnes: label et texte")
    if frame["label"].isna().any() or frame["text"].isna().any():
        raise ValueError("Le jeu de données contient des valeurs manquantes")
    invalid = set(frame["label"].unique()) - {"ham", "spam"}
    if invalid:
        raise ValueError(f"Étiquettes invalides: {sorted(invalid)}")
    return frame["text"].astype(str).tolist(), frame["label"].tolist()


def build_model() -> Pipeline:
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    stop_words="english",
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                ),
            ),
            ("classifier", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )


def train(data_path: Path, model_path: Path) -> dict:
    texts, labels = load_data(data_path)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )
    model = build_model()
    model.fit(train_texts, train_labels)

    predictions = model.predict(test_texts)
    report = classification_report(
        test_labels,
        predictions,
        labels=["ham", "spam"],
        target_names=["ham", "spam"],
        output_dict=True,
        zero_division=0,
    )

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    return report


def predict(model_path: Path, text: str) -> dict:
    model = joblib.load(model_path)
    label = model.predict([text])[0]
    probabilities = model.predict_proba([text])[0]
    classes = model.classes_
    score = float(probabilities[list(classes).index(label)])
    return {"label": label, "confidence": round(score, 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Détecteur de SMS spam")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train", help="Entraîner le modèle")
    train_parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    predict_parser = subparsers.add_parser("predict", help="Classifier un SMS")
    predict_parser.add_argument("text", help="Texte du SMS")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)

    args = parser.parse_args()
    if args.command == "train":
        report = train(args.data, args.model)
        print(json.dumps(report, indent=2))
    else:
        print(json.dumps(predict(args.model, args.text), ensure_ascii=False))


if __name__ == "__main__":
    main()
