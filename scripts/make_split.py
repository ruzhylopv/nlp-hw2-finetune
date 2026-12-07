import argparse

from gec.data import make_split

parser = argparse.ArgumentParser()
parser.add_argument("--val-size", type=float, default=0.1)
parser.add_argument("--seed", type=int, default=67)
args = parser.parse_args()

train_df, val_df, path = make_split(args.val_size, args.seed)
print(f"train: {len(train_df)}, val: {len(val_df)} -> {path}")
