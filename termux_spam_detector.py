import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "sms.tsv"
DEFAULT_MODEL = ROOT / "models" / "termux_sms_spam.json"
DATA_URL = (
    "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/"
    "master/data/sms.tsv"
)


def load_data(path: Path) -> tuple[list[str], list[str]]:
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=30) as response:
            path.write_bytes(response.read())

    texts = []
    labels = []
    with path.open(encoding="utf-8") as data_file:
        for line_number, line in enumerate(data_file, start=1):
            fields = line.rstrip("\n").split("\t", 1)
            if len(fields) != 2 or fields[0] not in {"ham", "spam"}:
                raise ValueError(f"Invalid dataset row at line {line_number}")
            labels.append(fields[0])
            texts.append(fields[1])
    if not texts:
        raise ValueError("Dataset is empty")
    return texts, labels


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def fit(texts: list[str], labels: list[str]) -> dict:
    label_counts = Counter(labels)
    token_counts = {label: Counter() for label in ("ham", "spam")}
    token_totals = Counter()
    for text, label in zip(texts, labels):
        words = tokenize(text)
        token_counts[label].update(words)
        token_totals[label] += len(words)

    vocabulary = set(token_counts["ham"]) | set(token_counts["spam"])
    return {
        "labels": dict(label_counts),
        "token_counts": {
            label: dict(counts) for label, counts in token_counts.items()
        },
        "token_totals": dict(token_totals),
        "vocabulary_size": len(vocabulary),
    }


def predict(model: dict, text: str) -> dict:
    words = tokenize(text)
    scores = {}
    total_messages = sum(model["labels"].values())
    vocabulary_size = model["vocabulary_size"]
    for label in ("ham", "spam"):
        counts = model["token_counts"][label]
        denominator = model["token_totals"][label] + vocabulary_size
        score = math.log(model["labels"][label] / total_messages)
        score += sum(
            math.log((counts.get(word, 0) + 1) / denominator) for word in words
        )
        scores[label] = score

    winner = max(scores, key=scores.get)
    exp_scores = {
        label: math.exp(score - max(scores.values())) for label, score in scores.items()
    }
    confidence = exp_scores[winner] / sum(exp_scores.values())
    return {"label": winner, "confidence": round(confidence, 4)}


def train(data_path: Path, model_path: Path) -> dict:
    texts, labels = load_data(data_path)
    model = fit(texts, labels)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model_path.write_text(json.dumps(model), encoding="utf-8")
    return {"messages": len(texts), "model": str(model_path)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Termux-friendly SMS spam detector")
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Train the classifier")
    train_parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    train_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    predict_parser = commands.add_parser("predict", help="Classify an SMS")
    predict_parser.add_argument("text")
    predict_parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()

    if args.command == "train":
        print(json.dumps(train(args.data, args.model), indent=2))
    else:
        if not args.model.exists():
            parser.error("Model not found; run the train command first")
        model = json.loads(args.model.read_text(encoding="utf-8"))
        print(json.dumps(predict(model, args.text), ensure_ascii=False))


if __name__ == "__main__":
    main()
