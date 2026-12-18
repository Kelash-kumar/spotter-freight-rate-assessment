from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from model import COORDINATES, MODEL_VARIANTS, FreightRateModel


CHART_COLUMNS = ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
PREDICTION_COLUMNS = ["load_id", "predicted_rate"]
DEVELOPMENT_MONTHS = ("2025-05", "2025-07", "2025-08", "2025-09")
HOLDOUT_MONTH = "2025-10"


def read_input(directory: Path, filename: str) -> pd.DataFrame:
    path = directory / filename
    if not path.is_file():
        path = directory / filename.replace("-", "_")
    return pd.read_csv(path)


def prepare_loads(loads: pd.DataFrame, *, labeled: bool = False) -> pd.DataFrame:
    result = loads.copy()
    result["date"] = pd.to_datetime(result["date"], format="%Y-%m-%d")
    if result.empty or result[["pickup", "delivery", "date", "equipment"]].isna().any().any():
        raise ValueError("Every load needs a pickup, delivery, date, and equipment.")
    positive_columns = ["distance", "posted_rate"] if labeled else ["distance"]
    for column in positive_columns:
        values = result[column].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{column} must be finite and positive.")
    if "load_id" in result:
        ids = result["load_id"]
        if ids.isna().any() or ids.duplicated().any():
            raise ValueError("Load IDs must be unique and present.")
    return result


def metrics(actual: pd.Series, predicted: np.ndarray) -> dict:
    error = np.asarray(predicted) - actual.to_numpy()
    absolute = np.abs(error)
    return {
        "rows": len(actual),
        "mae": float(absolute.mean()),
        "rmse": float(np.sqrt(np.mean(error**2))),
        "mape_pct": float(100 * np.mean(absolute / actual.to_numpy())),
        "median_ae": float(np.median(absolute)),
        "bias": float(error.mean()),
    }


def compare(train: pd.DataFrame, test: pd.DataFrame, variants: tuple[str, ...]) -> dict:
    rate_per_mile = train["posted_rate"] / train["distance"]
    equipment_rates = rate_per_mile.groupby(train["equipment"]).median()
    baseline = test["equipment"].map(equipment_rates).fillna(rate_per_mile.median())
    baseline = (baseline * test["distance"]).to_numpy()
    results = {}
    for variant in variants:
        model = FreightRateModel(variant).fit(train)
        results[variant] = {
            "fit_rows": model.fit_rows,
            **metrics(test["posted_rate"], model.predict(test)),
        }
    return {
        "train_rows": len(train),
        "train_through": train["date"].max().date().isoformat(),
        "baseline": metrics(test["posted_rate"], baseline),
        "models": results,
    }


def evaluate(labeled: pd.DataFrame) -> dict:
    month = labeled["date"].dt.to_period("M")
    rolling = {}
    for fold in DEVELOPMENT_MONTHS:
        cutoff = pd.Period(fold, freq="M")
        rolling[fold] = compare(
            labeled.loc[month.lt(cutoff)], labeled.loc[month.eq(cutoff)], MODEL_VARIANTS
        )
    mean_mae = {
        name: float(np.mean([fold["models"][name]["mae"] for fold in rolling.values()]))
        for name in MODEL_VARIANTS
    }
    selected = min(mean_mae, key=mean_mae.__getitem__)

    # Remove every historical load touching the sampled cities and score only those cities.
    # The sample depends on city names and a fixed seed, with no target information.
    cutoff = pd.Period(HOLDOUT_MONTH, freq="M")
    historical = labeled.loc[month.lt(cutoff)]
    october = labeled.loc[month.eq(cutoff)]
    holdout = compare(historical, october, (selected,))
    cities = sorted(set(historical["pickup"]) | set(historical["delivery"]))
    sampled = sorted(np.random.default_rng(42).choice(cities, size=8, replace=False).tolist())
    touches_sampled = labeled["pickup"].isin(sampled) | labeled["delivery"].isin(sampled)
    city_holdout = compare(
        labeled.loc[month.lt(cutoff) & ~touches_sampled],
        labeled.loc[month.eq(cutoff) & touches_sampled],
        (selected,),
    )
    return {
        "rolling": rolling,
        "mean_development_mae": mean_mae,
        "selected_model": selected,
        "october_holdout": holdout,
        "unseen_city_stress": {"withheld_cities": sampled, **city_holdout},
    }


def audit(loads: pd.DataFrame) -> dict:
    dates = loads["date"]
    return {
        "rows": len(loads),
        "first_date": dates.min().date().isoformat(),
        "last_date": dates.max().date().isoformat(),
        "missing_weight": int(loads["weight"].isna().sum()),
        "nonpositive_weight": int(loads["weight"].le(0).sum()),
        "missing_market_index": int(loads["market_index"].isna().sum()),
        "duplicate_rows_excluding_id": int(loads.drop(columns="load_id").duplicated().sum()),
    }


def finite_positive(predictions: np.ndarray) -> np.ndarray:
    values = np.round(predictions, 2)
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError("Expected finite, positive predicted rates after rounding.")
    return values


def run(data_dir: Path, output_dir: Path) -> None:
    labeled = prepare_loads(read_input(data_dir, "train-test.csv"), labeled=True)
    validation = prepare_loads(read_input(data_dir, "validation.csv"))
    template = read_input(data_dir, "validation-predictions-template.csv")
    december_input = read_input(data_dir, "december-chart-inputs.csv")
    if list(template.columns) != PREDICTION_COLUMNS or list(december_input.columns) != CHART_COLUMNS:
        raise ValueError("The prediction templates do not match the required column order.")
    if len(template) != 12_000 or len(validation) != len(template):
        raise ValueError("Expected exactly 12,000 validation rows and template IDs.")
    if template["load_id"].duplicated().any() or set(template["load_id"]) != set(validation["load_id"]):
        raise ValueError("Validation and template IDs must match one to one.")
    if set(labeled["load_id"]) & set(validation["load_id"]):
        raise ValueError("Found an ID shared by labeled and final validation data.")
    if labeled["date"].max() >= validation["date"].min():
        raise ValueError("Final validation should begin after labeled development data.")
    if not set(COORDINATES).issubset(labeled.columns) or not set(COORDINATES).issubset(validation.columns):
        raise ValueError("Both shipment datasets must contain the supplied coordinates.")
    december = prepare_loads(december_input)

    results = evaluate(labeled)
    final_model = FreightRateModel(results["selected_model"]).fit(labeled)
    by_id = pd.Series(finite_positive(final_model.predict(validation)), index=validation["load_id"])
    submission = template.assign(predicted_rate=template["load_id"].map(by_id))
    december_predictions = december_input.assign(predicted_rate=finite_positive(final_model.predict(december)))

    cities = set(labeled["pickup"]) | set(labeled["delivery"])
    new_city = ~validation["pickup"].isin(cities) | ~validation["delivery"].isin(cities)
    quote_correlation = (
        labeled.assign(month=labeled["date"].dt.strftime("%Y-%m"), rpm=labeled["posted_rate"] / labeled["distance"])
        .groupby("month")[["quote_signal", "rpm"]]
        .corr()["rpm"]
        .xs("quote_signal", level=1)
    )
    results["data_audit"] = {
        "labeled": audit(labeled),
        "final_validation": {**audit(validation), "loads_with_unseen_city": int(new_city.sum())},
        "monthly_quote_rpm_correlation": quote_correlation.round(4).to_dict(),
    }
    results["final_fit"] = {
        "labeled_rows": len(labeled),
        "rows_used": final_model.fit_rows,
        "weight_median_lb": float(final_model.weight_median),
        "market_index_median": float(final_model.market_median),
        "log_rate_level_adjustment": final_model.level_adjustment,
        "validation_predictions": len(submission),
        "december_predictions": len(december_predictions),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_dir / "validation_predictions.csv", index=False, float_format="%.2f")
    december_predictions.to_csv(output_dir / "december_predictions.csv", index=False, float_format="%.2f")
    (output_dir / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(submission):,} validation rates and {len(december_predictions)} December rates to {output_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__ or "Train, backtest, and predict freight rates.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing the original CSV attachments.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()
