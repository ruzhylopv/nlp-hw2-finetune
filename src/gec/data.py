import json

import pandas as pd

from sklearn.model_selection import train_test_split

from gec.paths import DATA_DIR, SPLITS_DIR


def load_train(post_eda = True) -> pd.DataFrame:
    """Columns: id, source, target, corpus."""
    df = pd.read_csv(DATA_DIR / "train.csv").drop(columns=["corpus"])
    if post_eda:
        # Post-hog EDA findings:
        #   - 37 rows contained chinese U+4E00 (one). Replace it with U+2014 (emdash)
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


def add_identity_pairs(df, ratio, seed=42) -> pd.DataFrame:
    """Append target -> target copies of a random share of rows.

    Teaches the model that already correct text stays unchanged.
    """
    identity = df.sample(frac=ratio, random_state=seed).copy()
    identity["source"] = identity["target"]
    return pd.concat([df, identity], ignore_index=True)


def make_split(val_size: float = 0.1, seed: int = 67):
    """Split train into train/val and save val ids to splits/val_seed<seed>.csv."""
    df = load_train()
    train_df, val_df = train_test_split(df, test_size=val_size, random_state=seed)
    path = SPLITS_DIR / f"val_seed{seed}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    val_df[["id"]].to_csv(path, index=False)
    return train_df, val_df, path


def load_train_val_split():
    """Get train and validation dataframes"""
    train = load_train()
    split_ids = set(pd.read_csv(SPLITS_DIR / "val_seed67.csv")["id"])
    isval = train["id"].isin(split_ids)
    train, val = train[~isval], train[isval]
    return train, val


def load_dpo_pairs(filename="EPO_sampled_k6_ad_ep2_r32_lr0.0002.jsonl") -> list[dict]:
    """Read the sources with k sampled corrections, made by scripts/sample_epo.py.

    Each item: doc_id, source, target, samples (a list of {text, finish_reason}).
    """
    with (DATA_DIR / filename).open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]
