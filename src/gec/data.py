import pandas as pd

from gec.paths import DATA_DIR


def load_train(post_eda = True) -> pd.DataFrame:
    """Columns: id, source, target, corpus."""
    df = pd.read_csv(DATA_DIR / "train.csv").drop(columns=["corpus"])
    if post_eda:
        # Post-hog EDA findings:
        #   - 15 rows with identical source and target columns -> clean them
        #   - 37 rows contained chinese U+4E00 (one). Replace it with U+2014 (emdash)
        df = df[df["source"] != df["target"]]
        df["target"] = df["target"].str.replace("一", "—")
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
