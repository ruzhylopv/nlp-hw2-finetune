import pandas as pd

from gec.paths import DATA_DIR


def load_train() -> pd.DataFrame:
    """Columns: id, source, target, corpus."""
    df = pd.read_csv(DATA_DIR / "train.csv").drop(columns=["corpus"])

    # Post-hog EDA finding: 15 rows with identical source and target columns -> clean them
    df = df[df["source"] != df["target"]]
    return df


def load_test() -> pd.DataFrame:
    """Columns: id, source."""
    return pd.read_csv(DATA_DIR / "test.csv")


def save_submission(ids, corrections, path=None):
    """Write a Kaggle submission with columns: id, correction."""
    from gec.paths import OUTPUT_DIR
    path = path or OUTPUT_DIR / "submission.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "correction": corrections}).to_csv(path, index=False)
    return path
