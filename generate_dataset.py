"""Generate a synthetic, imbalanced transaction dataset for AML research.

Laundering rows are produced from a few typologies commonly described in AML
literature (structuring, rapid layering through many receivers, new-account
bursts, round-amount international transfers). Noise is added so the problem
is not trivially separable. No real people or accounts are involved.
"""
import os
import numpy as np
import pandas as pd

FEATURES_NUM = [
    "amount", "account_age_days", "txn_count_24h", "avg_amount_30d",
    "unique_receivers_7d", "social_connections", "hour_of_day",
    "is_international", "is_new_receiver", "is_round_amount",
]
FEATURES_CAT = ["channel", "account_type"]
TARGET = "is_laundering"
CHANNELS = ["wallet", "p2p", "card", "bank_transfer"]
ACCOUNT_TYPES = ["personal", "business"]


def generate(n=12000, laundering_rate=0.06, seed=42):
    rng = np.random.default_rng(seed)
    n_bad = int(n * laundering_rate)
    n_ok = n - n_bad

    # ---- normal behaviour -------------------------------------------------
    ok = pd.DataFrame({
        "amount": rng.lognormal(5.0, 1.0, n_ok).round(2),
        "account_age_days": rng.integers(30, 3000, n_ok),
        "txn_count_24h": rng.poisson(2, n_ok),
        "unique_receivers_7d": rng.poisson(3, n_ok),
        "social_connections": rng.integers(5, 1500, n_ok),
        "hour_of_day": np.clip(rng.normal(14, 5, n_ok), 0, 23).astype(int),
        "is_international": (rng.random(n_ok) < 0.04).astype(int),
        "is_new_receiver": (rng.random(n_ok) < 0.25).astype(int),
        "channel": rng.choice(CHANNELS, n_ok, p=[0.35, 0.35, 0.2, 0.1]),
        "account_type": rng.choice(ACCOUNT_TYPES, n_ok, p=[0.85, 0.15]),
    })
    ok["avg_amount_30d"] = (ok["amount"] * rng.uniform(0.5, 1.6, n_ok)).round(2)
    ok["is_round_amount"] = (rng.random(n_ok) < 0.08).astype(int)
    ok[TARGET] = 0

    # ---- laundering typologies -------------------------------------------
    kinds = rng.choice(["structuring", "layering", "new_burst", "round_intl"],
                       n_bad, p=[0.3, 0.3, 0.2, 0.2])
    rows = []
    for k in kinds:
        r = {
            "amount": rng.lognormal(5.5, 1.0),
            "account_age_days": int(rng.integers(30, 3000)),
            "txn_count_24h": int(rng.poisson(3)),
            "unique_receivers_7d": int(rng.poisson(4)),
            "social_connections": int(rng.integers(5, 1500)),
            "hour_of_day": int(np.clip(rng.normal(14, 6), 0, 23)),
            "is_international": int(rng.random() < 0.1),
            "is_new_receiver": int(rng.random() < 0.4),
            "is_round_amount": int(rng.random() < 0.15),
            "channel": rng.choice(CHANNELS),
            "account_type": rng.choice(ACCOUNT_TYPES),
        }
        if k == "structuring":      # many amounts just under a 10,000 limit
            r["amount"] = rng.uniform(8500, 9990)
            r["txn_count_24h"] = int(rng.poisson(7))
        elif k == "layering":       # rapid movement through many receivers
            r["txn_count_24h"] = int(rng.poisson(14))
            r["unique_receivers_7d"] = int(rng.poisson(16))
            r["is_new_receiver"] = int(rng.random() < 0.85)
            r["channel"] = rng.choice(["wallet", "p2p"])
        elif k == "new_burst":      # young, thinly connected account, big flow
            r["account_age_days"] = int(rng.integers(1, 30))
            r["social_connections"] = int(rng.integers(0, 15))
            r["amount"] = rng.uniform(1500, 15000)
            r["hour_of_day"] = int(rng.choice([0, 1, 2, 3, 4, 23]))
        else:                       # round-amount cross-border transfer
            r["amount"] = float(rng.choice([2000, 5000, 7500, 10000, 20000]))
            r["is_round_amount"] = 1
            r["is_international"] = 1
            r["channel"] = "bank_transfer"
        r["avg_amount_30d"] = r["amount"] * rng.uniform(0.05, 0.6)
        r[TARGET] = 1
        rows.append(r)
    bad = pd.DataFrame(rows)
    bad["amount"] = bad["amount"].round(2)
    bad["avg_amount_30d"] = bad["avg_amount_30d"].round(2)

    df = pd.concat([ok, bad], ignore_index=True)

    # label noise + feature noise: ~2% of rows flipped / blurred
    flip = rng.random(len(df)) < 0.02
    df.loc[flip, TARGET] = 1 - df.loc[flip, TARGET]
    # a few missing values to exercise the imputers
    for col in ["avg_amount_30d", "social_connections"]:
        df.loc[rng.random(len(df)) < 0.01, col] = np.nan

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TX{i:06d}" for i in range(len(df))])
    return df[["transaction_id"] + FEATURES_NUM + FEATURES_CAT + [TARGET]]


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    df = generate()
    df.to_csv("data/synthetic_aml_transactions.csv", index=False)
    # small unlabeled-ish sample users can upload to try the app
    sample = generate(n=300, laundering_rate=0.1, seed=7)
    sample.to_csv("data/sample_upload.csv", index=False)
    print(f"Saved {len(df)} rows; laundering share = {df[TARGET].mean():.2%}")
