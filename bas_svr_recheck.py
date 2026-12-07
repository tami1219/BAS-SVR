"""Recheck the 1000-heat BAS-SVR result without consulting test targets.

Usage: python bas_svr_recheck.py --data "BAS-SVR硅含量数据.xlsx"
The third spreadsheet column (precomputed normalized values) is deliberately ignored.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
from openpyxl import load_workbook
from sklearn import __version__ as sklearn_version
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVR


def load_series(path: Path) -> np.ndarray:
    rows = list(load_workbook(path, read_only=True, data_only=True).active.values)
    if len(rows) != 1001:
        raise ValueError(f"Expected header and 1000 records; found {len(rows)} rows")
    values = []
    for n, row in enumerate(rows[1:], 1):
        if row[0] != n or not isinstance(row[1], (int, float)):
            raise ValueError(f"Invalid heat index or silicon value at row {n + 1}")
        if n <= 800 and row[3] != rows[1][3]:
            raise ValueError(f"Training label changed at heat {n}")
        if n > 800 and row[3] != rows[-1][3]:
            raise ValueError(f"Test label changed at heat {n}")
        values.append(float(row[1]))
    if rows[1][3] == rows[-1][3]:
        raise ValueError("Training and test labels are indistinguishable")
    return np.asarray(values)


def windowed(y: np.ndarray, lag: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    index = np.arange(lag, len(y))
    x = np.stack([y[i - lag:i] for i in index])
    return x, y[index], index


def model(params: tuple[float, float, float]):
    log_c, log_gamma, log_eps = params
    return make_pipeline(
        MinMaxScaler(),
        SVR(kernel="rbf", C=10**log_c, gamma=10**log_gamma, epsilon=10**log_eps),
    )


def cv_rmse(x: np.ndarray, y: np.ndarray, params: tuple[float, float, float]) -> float:
    errors = []
    for tr, va in TimeSeriesSplit(n_splits=5).split(x):
        fitted = model(params).fit(x[tr], y[tr])
        errors.extend((y[va] - fitted.predict(x[va])) ** 2)
    return float(np.sqrt(np.mean(errors)))


def score(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "RMSE_percentage_points": float(np.sqrt(mean_squared_error(y, pred))),
        "MAE_percentage_points": float(mean_absolute_error(y, pred)),
        "R2": float(r2_score(y, pred)),
    }


def bas_search(x: np.ndarray, y: np.ndarray, seed: int, iterations: int) -> dict:
    rng = np.random.default_rng(seed)
    lower = np.array([-2.0, -3.0, -3.0])
    upper = np.array([3.0, 2.0, -0.3])
    position = rng.uniform(lower, upper)
    evaluations = 0

    def evaluate(p):
        nonlocal evaluations
        evaluations += 1
        return cv_rmse(x, y, tuple(p))

    started = time.perf_counter()
    best = position.copy()
    best_loss = evaluate(best)
    history = [{"iteration": 0, "evaluations": evaluations, "best_cv_rmse": best_loss}]
    for iteration in range(1, iterations + 1):
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        # Probe separation and migration step decay in logarithmic search space.
        separation = max(0.03, 0.8 * 0.96 ** (iteration - 1))
        step = max(0.015, 0.7 * 0.97 ** (iteration - 1))
        left = np.clip(position - separation * direction / 2, lower, upper)
        right = np.clip(position + separation * direction / 2, lower, upper)
        loss_left, loss_right = evaluate(left), evaluate(right)
        for candidate, loss in ((left, loss_left), (right, loss_right)):
            if loss < best_loss:
                best, best_loss = candidate.copy(), loss
        # Minimize: move toward the antenna with lower validation loss.
        position = np.clip(position + step * np.sign(loss_left - loss_right) * direction, lower, upper)
        history.append({"iteration": iteration, "evaluations": evaluations, "best_cv_rmse": best_loss})
    return {
        "seed": seed, "iterations": iterations, "evaluations": evaluations,
        "search_seconds": time.perf_counter() - started,
        "log10_C_gamma_epsilon": best.tolist(),
        "C_gamma_epsilon": (10**best).tolist(),
        "best_cv_rmse": best_loss, "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("BAS-SVR硅含量数据.xlsx"))
    parser.add_argument("--out", type=Path, default=Path("bas_svr_recheck_results"))
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--lag", type=int, default=None,
                        help="Fix the lag in advance (e.g. the paper's N=8); otherwise choose by training-only CV")
    args = parser.parse_args()
    if args.seeds < 1 or args.iterations < 1:
        parser.error("seeds and iterations must be positive")

    raw = args.data.read_bytes()
    y = load_series(args.data)
    train = y[:800]
    test = y[800:]
    threshold = 3 * train.std(ddof=1)
    flagged = np.flatnonzero(np.abs(train - train.mean()) > threshold) + 1
    # Outliers remain untouched; sensitivity to training-only cleaning needs a separate run.
    lag_trials = []
    lag_default = (0.0, 0.0, -1.0)  # C=1, gamma=1, epsilon=0.1
    for lag in range(2, 21):
        x, target, _ = windowed(train, lag)
        lag_trials.append({"lag": lag, "cv_rmse": cv_rmse(x, target, lag_default)})
    lag = args.lag if args.lag is not None else min(lag_trials, key=lambda row: row["cv_rmse"])["lag"]
    if not 2 <= lag <= 20:
        parser.error("lag must be between 2 and 20")
    x_all, target_all, indices = windowed(y, lag)
    tr, te = indices < 800, indices >= 800
    x_train, y_train = x_all[tr], target_all[tr]
    x_test, y_test = x_all[te], target_all[te]
    assert len(y_test) == 200 and np.array_equal(y_test, test)

    predictions = {"persistence": y[799:999]}
    default = make_pipeline(MinMaxScaler(), SVR(kernel="rbf"))
    predictions["default_svr"] = default.fit(x_train, y_train).predict(x_test)
    reference = (np.log10(18.75), np.log10(0.471), np.log10(0.035))
    # A reference parameter triple from an earlier local script; not verified against the paper.
    predictions["reference_parameters"] = model(reference).fit(x_train, y_train).predict(x_test)
    runs = []
    for seed in range(args.seeds):
        run = bas_search(x_train, y_train, seed, args.iterations)
        p = model(tuple(run["log10_C_gamma_epsilon"])).fit(x_train, y_train).predict(x_test)
        name = f"bas_seed_{seed}"
        predictions[name] = p
        run["test_metrics"] = score(y_test, p)
        runs.append(run)

    result = {
        "data": str(args.data), "data_sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(y), "train_rows": 800, "test_rows": 200,
        "raw_stats": {"mean": float(y.mean()), "sample_sd": float(y.std(ddof=1)),
                      "min": float(y.min()), "max": float(y.max())},
        "train_only_3sigma_heat_indices": flagged.tolist(), "outliers_replaced": False,
        "selected_lag": lag, "lag_selection": "fixed before testing" if args.lag else "training-only CV", "lag_trials": lag_trials,
        "validation": "TimeSeriesSplit(n_splits=5), fold-specific MinMaxScaler",
        "evaluation": "one-step prediction using observed past heats, fixed final 200 heats",
        "hyperparameter_search": "independent BAS reconstruction, 1 initial and 2 antenna CV evaluations per iteration; original implementation unavailable",
        "metrics": {name: score(y_test, p) for name, p in predictions.items()},
        "bas_runs": runs,
        "environment": {"python": platform.python_version(), "sklearn": sklearn_version,
                        "numpy": np.__version__, "platform": platform.platform()},
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    names = list(predictions)
    with (args.out / "test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        import csv
        writer = csv.writer(handle)
        writer.writerow(["heat_index", "silicon_percent", *names])
        for i in range(200):
            writer.writerow([i + 801, y_test[i], *(predictions[name][i] for name in names)])
    print(json.dumps({"selected_lag": lag, "metrics": result["metrics"],
                      "train_3sigma_count": len(flagged), "output": str(args.out)},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
