"""Reproduce the time-based comparison and export the small AirWatch browser model."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/360/air+quality.zip"
DIGEST = "d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a"
FEATURES = [
    "PT08.S1(CO)",
    "C6H6(GT)",
    "PT08.S2(NMHC)",
    "NOx(GT)",
    "PT08.S3(NOx)",
    "NO2(GT)",
    "PT08.S4(NO2)",
    "PT08.S5(O3)",
]
TARGET = "CO(GT)"
CUTOFF = "2005-01-01"
FOLDS = [f"2004-{m:02d}-01" for m in range(6, 13)] + [CUTOFF]


def dataset(archive):
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(URL, timeout=45) as response:
            content = response.read()
        if sha256(content).hexdigest() != DIGEST:
            raise ValueError(
                "Unexpected UCI archive. Check the source before changing the digest."
            )
        archive.write_bytes(content)
    if sha256(archive.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected archive checksum")
    with ZipFile(archive) as z, z.open("AirQualityUCI.csv") as csv:
        raw = pd.read_csv(csv, sep=";", decimal=",", na_values=[-200]).dropna(
            subset=["Date", "Time"]
        )
    raw.index = pd.to_datetime(raw.Date + " " + raw.Time, format="%d/%m/%Y %H.%M.%S")
    assert raw.index.is_unique and raw.index.is_monotonic_increasing
    frame = raw[[TARGET, *FEATURES]].dropna()
    assert np.isfinite(frame).all().all() and (frame >= 0).all().all()
    return frame, len(raw)


def candidates():
    return {
        "Log-Huber": TransformedTargetRegressor(
            regressor=make_pipeline(
                FunctionTransformer(np.log1p),
                StandardScaler(),
                HuberRegressor(alpha=10, max_iter=500),
            ),
            func=np.log1p,
            inverse_func=np.expm1,
        ),
        "Ridge": make_pipeline(StandardScaler(), Ridge()),
        "Random forest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=1
        ),
        "Gradient boosting": HistGradientBoostingRegressor(
            loss="squared_error",
            max_leaf_nodes=12,
            learning_rate=0.1,
            max_iter=100,
            early_stopping=False,
            random_state=42,
        ),
    }


def compare(train, test):
    table = {}
    for label, estimator in candidates().items():
        validation = []
        for start, end in zip(FOLDS, FOLDS[1:]):
            past = train[train.index < start]
            future = train[(train.index >= start) & (train.index < end)]
            estimator.fit(past[FEATURES], past[TARGET])
            estimate = np.maximum(0, estimator.predict(future[FEATURES]))
            validation.append(float(mean_absolute_error(future[TARGET], estimate)))
        table[label] = {
            "foldMae": validation,
            "validationMae": float(np.mean(validation)),
        }
    choice = min(table, key=lambda name: table[name]["validationMae"])
    if choice != "Log-Huber":
        raise ValueError(
            "Validation winner has changed. Review the exporter before publishing."
        )
    for label, estimator in candidates().items():
        estimator.fit(train[FEATURES], train[TARGET])
        pred = np.maximum(0, estimator.predict(test[FEATURES]))
        y = test[TARGET]
        table[label].update(
            mae=float(mean_absolute_error(y, pred)),
            rmse=float(root_mean_squared_error(y, pred)),
            r2=float(r2_score(y, pred)),
        )
        if label == choice:
            winner = estimator
    return winner, table


def rows(frame):
    return [
        [int(v) if v.is_integer() else v for v in row]
        for row in frame[FEATURES + [TARGET]].to_numpy().tolist()
    ]


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )


def train_model(frame, total, output, parity):
    train = frame[frame.index < CUTOFF]
    test = frame[frame.index >= CUTOFF]
    assert train.index.max() < test.index.min()
    model, metrics = compare(train, test)
    assets = output / "assets"
    _, scaler, regression = model.regressor_
    # UCI benzene and S2 are almost collinear. This curve links the two
    # optional UI sliders, and never changes the input to the fitted model.
    curve = np.polyfit(train["PT08.S2(NMHC)"], train["C6H6(GT)"], 3)
    portable = {
        "features": FEATURES,
        "ranges": [
            [float(train[col].min()), float(train[col].max())] for col in FEATURES
        ],
        "model": "Log-Huber",
        "center": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "weights": regression.coef_.tolist(),
        "bias": float(regression.intercept_),
        "benzeneCurve": curve.tolist(),
        "maxTarget": float(train[TARGET].max()),
    }
    write(assets / "model.json", portable)
    report = {
        "target": TARGET,
        "total": total,
        "train": len(train),
        "test": len(test),
        "folds": FOLDS,
        "cutoff": CUTOFF,
        "metrics": metrics,
    }
    write(assets / "report.json", report)
    # Only days with all 24 hours have a chart. Every eligible hour is scored above.
    samples = {
        str(day): rows(values)
        for day, values in test.groupby(test.index.date)
        if list(values.index.hour) == list(range(24))
    }
    write(assets / "samples.json", samples)
    headings = ",".join(FEATURES)
    sample_csv = [",".join(map(str, row[:-1])) for row in next(iter(samples.values()))]
    (output / "example.csv").write_text(
        "\n".join([headings, *sample_csv]) + "\n", encoding="utf-8"
    )
    expected = np.maximum(0, model.predict(test[FEATURES]))
    write(
        parity, {"inputs": [r[:-1] for r in rows(test)], "expected": expected.tolist()}
    )
    print(json.dumps(report, indent=2))
    print(
        f"{len(samples)} complete days. Browser model size: {(assets / 'model.json').stat().st_size:,} bytes."
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / ".cache" / "air.zip")
    parser.add_argument("--output", type=Path, default=ROOT / "site")
    parser.add_argument("--parity", type=Path, default=ROOT / ".cache" / "parity.json")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        train_model(*dataset(args.archive), args.output, args.parity)
