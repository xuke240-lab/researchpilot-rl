"""Eighteen artificial labels exercise the file/CV pipeline, not leaderboard quality."""

import pandas as pd

from competition.baseline import predict, train


def run():
    from pathlib import Path

    Path("data/competition_fixture").mkdir(parents=True, exist_ok=True)
    rows = [
        dict(
            id=f"{group}-{label}",
            prompt_id=f"prompt-{group}",
            model=f"artificial-{label:02}",
            response=f"artificial stylemarker{label:02} response for question {group}",
        )
        for group in range(20)
        for label in range(18)
    ]
    frame = pd.DataFrame(rows)
    path = "data/competition_fixture/train.csv"
    frame.to_csv(path, index=False)
    result = train(path, "kaggle/smoke", synthetic=True)
    frame.drop(columns="model").iloc[:18].to_csv(
        "data/competition_fixture/test.csv", index=False
    )
    predict(
        "kaggle/smoke",
        "data/competition_fixture/test.csv",
        "kaggle/smoke/predictions.parquet",
    )
    print(result)
    return result


if __name__ == "__main__":
    run()
