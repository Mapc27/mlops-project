"""Стадия prepare: сырой CSV -> train/val/test."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, load_params, resolve
from src.logging_setup import setup_logging

log = setup_logging()


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Осмысленно заполняет пропуски в total_charges без удаления строк."""
    cleaned = df.copy()
    missing_mask = cleaned["total_charges"].isna()
    if missing_mask.any():
        cleaned.loc[missing_mask, "total_charges"] = (
            cleaned.loc[missing_mask, "monthly_charges"]
            * cleaned.loc[missing_mask, "tenure_months"]
        ).round(2)
        log.info("заполнено пропусков total_charges: %d", int(missing_mask.sum()))
    return cleaned


def main() -> None:
    params = load_params()
    d = params["data"]
    seed = params["seed"]

    raw_path = resolve(d["raw_path"])
    raw = pd.read_csv(raw_path)
    df = clean(raw)

    train_val, test = train_test_split(
        df,
        test_size=d["test_size"],
        random_state=seed,
        stratify=df[TARGET],
    )
    val_ratio = d["val_size"] / (1.0 - d["test_size"])
    train, val = train_test_split(
        train_val,
        test_size=val_ratio,
        random_state=seed,
        stratify=train_val[TARGET],
    )

    out_dir = resolve(d["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, split_df in (("train", train), ("val", val), ("test", test)):
        out_path = out_dir / f"{split_name}.csv"
        split_df.to_csv(out_path, index=False)
        log.info(
            "split=%s rows=%d churn_rate=%.4f -> %s",
            split_name,
            len(split_df),
            float(split_df[TARGET].mean()),
            out_path,
        )


if __name__ == "__main__":
    main()
