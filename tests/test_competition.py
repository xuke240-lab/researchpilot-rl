import pandas as pd
import pytest

from competition.baseline import predict, train


def test_group_cv_and_prediction_schema(tmp_path):
    rows = [
        dict(
            id=f"{group}-{label}",
            prompt_id=group,
            model=label,
            response=f"style{label} response {group}",
        )
        for group in range(8)
        for label in ("A", "B", "C")
    ]
    frame = pd.DataFrame(rows)
    path = tmp_path / "train.csv"
    frame.to_csv(path, index=False)
    result = train(path, tmp_path / "run", folds=3, synthetic=True)
    split = pd.read_csv(tmp_path / "run/final_split.csv")
    assert split.groupby("group")["fold"].nunique().max() == 1
    assert not result["competition_submitted"] and result["synthetic"]
    prediction = predict(tmp_path / "run", path, tmp_path / "predictions.parquet")
    assert list(prediction.columns) == ["id", "model"]
    frame[["id", "model"]].iloc[::-1].to_csv(tmp_path / "bad_sample.csv", index=False)
    with pytest.raises(ValueError):
        predict(
            tmp_path / "run",
            path,
            tmp_path / "bad.parquet",
            sample_path=tmp_path / "bad_sample.csv",
        )
