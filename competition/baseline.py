"""Group-isolated word/character TF-IDF + LinearSVC.

Each vectorizer is fitted INSIDE its training fold. The same prompt cannot appear
in training and validation. Synthetic smoke scores are never competition scores.
"""

import argparse
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from researchpilot_rl.io import sha256, write_json


def load_table(path):
    return (
        pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)
    )


def pipeline(kind):
    vectorizer = TfidfVectorizer(
        analyzer="word" if kind == "word" else "char",
        ngram_range=(1, 2) if kind == "word" else (3, 5),
        min_df=1,
        max_features=50000,
        sublinear_tf=True,
    )
    return make_pipeline(vectorizer, LinearSVC(C=1.0, random_state=42))


def decision(model, texts, classes):
    raw = model.decision_function(texts)
    if raw.ndim == 1:
        raw = np.stack((-raw, raw), 1)
    aligned = np.zeros((len(texts), len(classes)))
    for index, label in enumerate(model.classes_):
        aligned[:, classes.index(label)] = raw[:, index]
    # Normalize rowwise margins before a simple fixed blend. No test labels used.
    return aligned / (np.linalg.norm(aligned, axis=1, keepdims=True) + 1e-8)


def train(
    train_path,
    output="kaggle/run01",
    text_col="response",
    target_col="model",
    group_col="prompt_id",
    folds=5,
    synthetic=False,
):
    frame = load_table(train_path)
    for column in (text_col, target_col, group_col):
        if column not in frame or frame[column].isna().any():
            raise ValueError(f"Missing column or nulls: {column}")
    if frame[group_col].nunique() < folds:
        raise ValueError("Not enough prompt groups")
    texts, targets, groups = (
        frame[text_col].astype(str),
        frame[target_col].astype(str),
        frame[group_col],
    )
    classes = sorted(targets.unique().tolist())
    if len(classes) < 2:
        raise ValueError("At least two labels required")
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=42)
    fold_ids = np.full(len(frame), -1)
    oof = {kind: np.zeros((len(frame), len(classes))) for kind in ("word", "char")}
    for fold, (training, validation) in enumerate(
        splitter.split(texts, targets, groups)
    ):
        assert not set(groups.iloc[training]) & set(groups.iloc[validation])
        if set(targets.iloc[training]) != set(classes):
            raise ValueError("Training fold missing a class")
        fold_ids[validation] = fold
        for kind in oof:
            model = pipeline(kind)
            model.fit(texts.iloc[training], targets.iloc[training])
            oof[kind][validation] = decision(model, texts.iloc[validation], classes)
    scores = {}
    candidates = {
        "word": oof["word"],
        "char": oof["char"],
        "blend": 0.5 * (oof["word"] + oof["char"]),
    }
    for kind, values in candidates.items():
        scores[kind] = float(
            balanced_accuracy_score(targets, np.asarray(classes)[values.argmax(1)])
        )
    selected = max(scores, key=scores.get)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    fitted = {kind: pipeline(kind).fit(texts, targets) for kind in ("word", "char")}
    with (output / "models.pkl").open("wb") as stream:
        pickle.dump(
            dict(
                models=fitted,
                classes=classes,
                selected=selected,
                text_col=text_col,
                target_col=target_col,
            ),
            stream,
        )
    pd.DataFrame(dict(row=np.arange(len(frame)), group=groups, fold=fold_ids)).to_csv(
        output / "final_split.csv", index=False
    )
    predictions = np.asarray(classes)[candidates[selected].argmax(1)]
    pd.DataFrame(dict(expected=targets, predicted=predictions, fold=fold_ids)).to_csv(
        output / "oof.csv", index=False
    )
    pd.DataFrame(
        confusion_matrix(targets, predictions, labels=classes),
        index=classes,
        columns=classes,
    ).to_csv(output / "confusion.csv")
    result = dict(
        source=str(train_path),
        source_sha256=sha256(train_path),
        rows=len(frame),
        groups=int(groups.nunique()),
        classes=classes,
        folds=folds,
        seed=42,
        balanced_accuracy=scores,
        selected=selected,
        synthetic=synthetic,
        score_note="Synthetic fixture only, NOT a Kaggle score"
        if synthetic
        else "OOF model selection scores; selecting the maximum introduces selection optimism, not an unbiased final estimate",
        competition_submitted=False,
    )
    write_json(output / "result.json", result)
    return result


def predict(model_dir, test_path, output, id_col="id", sample_path=None):
    # Pickle can execute Python; accept only this project's trusted local artifact.
    with Path(model_dir, "models.pkl").open("rb") as stream:
        payload = pickle.load(stream)
    frame = load_table(test_path)
    values = {
        kind: decision(
            model, frame[payload["text_col"]].astype(str), payload["classes"]
        )
        for kind, model in payload["models"].items()
    }
    scores = (
        0.5 * (values["word"] + values["char"])
        if payload["selected"] == "blend"
        else values[payload["selected"]]
    )
    prediction = pd.DataFrame(
        {
            id_col: frame[id_col],
            payload["target_col"]: np.asarray(payload["classes"])[scores.argmax(1)],
        }
    )
    if sample_path:
        sample = load_table(sample_path)
        if list(sample.columns) != list(prediction.columns) or not sample[
            id_col
        ].equals(prediction[id_col]):
            raise ValueError(
                "Prediction schema/order differs from competition sample submission"
            )
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    prediction.to_parquet(output, index=False)
    return prediction


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--output", default="kaggle/run01")
    parser.add_argument("--text-col", default="response")
    parser.add_argument("--target-col", default="model")
    parser.add_argument("--group-col", default="prompt_id")
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    print(
        train(
            args.train,
            args.output,
            args.text_col,
            args.target_col,
            args.group_col,
            args.folds,
        )
    )
