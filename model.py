from __future__ import annotations

import numpy as np
import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar
from scipy.sparse import csr_matrix, hstack
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, SplineTransformer


COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
NUMERIC = ["distance", "weight", *COORDINATES, "detour_ratio"]
LOCATION_FEATURES = ["pickup", "delivery"]
HOLIDAYS = USFederalHolidayCalendar()
ROBUST_RPM_RANGE = (1.2, 4.0)
MODEL_VARIANTS = ("market_spline", "day_adjusted")
CALIBRATION_DAYS = 75


class FreightRateModel:
    """Estimate typical dollars per mile, then convert back to dollars per load."""

    def __init__(self, variant: str) -> None:
        self.day_adjusted = variant == "day_adjusted"
        self.numeric_columns = NUMERIC if self.day_adjusted else [*NUMERIC, "market_index"]
        self.splines = SplineTransformer(n_knots=6, degree=3, include_bias=False)
        self.categories = OneHotEncoder(handle_unknown="ignore")
        self.lanes = OneHotEncoder(handle_unknown="ignore")
        self.regressor = Ridge(alpha=0.4, solver="lsqr", tol=1e-7)
        self.categorical_columns = ["equipment", "weekday", *LOCATION_FEATURES]

    def fit(self, loads: pd.DataFrame) -> FreightRateModel:
        self.weight_median = loads.loc[loads["weight"].gt(0), "weight"].median()
        self.market_median = loads["market_index"].median()
        pickup = loads[["pickup", "pickup_lat", "pickup_lon"]].set_axis(
            ["city", "lat", "lon"], axis=1
        )
        delivery = loads[["delivery", "delivery_lat", "delivery_lon"]].set_axis(
            ["city", "lat", "lon"], axis=1
        )
        coordinates = pd.concat([pickup, delivery]).drop_duplicates().set_index("city")
        if coordinates.index.has_duplicates:
            raise ValueError("Training data has conflicting coordinates for a city.")
        self.city_coordinates = coordinates

        rate_per_mile = loads["posted_rate"] / loads["distance"]
        # The separated tails are implausible for a typical-rate model. Keep them in scoring.
        kept = rate_per_mile.between(*ROBUST_RPM_RANGE)
        self.fit_rows = int(kept.sum())
        target = np.log(rate_per_mile.loc[kept].to_numpy())
        features = self._features(loads.loc[kept])
        self.splines.fit(features[self.numeric_columns])
        self.categories.fit(features[self.categorical_columns])
        self.lanes.fit(features[["lane"]])
        design = self._design(features)
        train_design = design
        train_dates = loads.loc[kept, "date"]
        if self.day_adjusted:
            # Isolate within-day market variation from historical daily rate levels.
            date_effects = OneHotEncoder().fit_transform(train_dates.to_frame())
            train_design = hstack([design, date_effects], format="csr")
        self.regressor.fit(train_design, target)
        residual = np.abs(target - self.regressor.predict(train_design))
        # A Huber-style reweighting pass also limits leverage inside the retained band.
        weights = 1.0 / np.maximum(1.0, residual / 0.08)
        self.regressor.fit(train_design, target, sample_weight=weights)
        self.feature_coefficients = self.regressor.coef_[: design.shape[1]]
        self.level_adjustment = 0.0
        if self.day_adjusted:
            fitted_without_date = design @ self.feature_coefficients + self.regressor.intercept_
            first_day = train_dates.max() - pd.Timedelta(days=CALIBRATION_DAYS - 1)
            recent = train_dates.ge(first_day)
            residual_by_date = (target - fitted_without_date)[recent]
            dates = train_dates.loc[recent].to_numpy()
            self.level_adjustment = float(pd.Series(residual_by_date).groupby(dates).median().median())
        return self

    def predict(self, loads: pd.DataFrame) -> np.ndarray:
        features = self._features(loads)
        log_rpm = self._design(features) @ self.feature_coefficients
        log_rpm += self.regressor.intercept_ + self.level_adjustment
        return np.exp(log_rpm) * loads["distance"].to_numpy()

    def _features(self, loads: pd.DataFrame) -> pd.DataFrame:
        features = loads[["distance", *LOCATION_FEATURES, "equipment"]].copy()
        features["weight"] = loads["weight"].where(loads["weight"].gt(0), self.weight_median)
        market = loads.get("market_index", pd.Series(np.nan, index=loads.index))
        features["market_index"] = market.fillna(self.market_median)
        for endpoint in LOCATION_FEATURES:
            for axis in ("lat", "lon"):
                name = f"{endpoint}_{axis}"
                if name in loads:
                    features[name] = loads[name]
                else:
                    features[name] = loads[endpoint].map(self.city_coordinates[axis])
        if not np.isfinite(features[COORDINATES].to_numpy()).all():
            raise ValueError("Every load needs finite coordinates or cities seen in training.")

        pickup_lat = np.radians(features["pickup_lat"])
        delivery_lat = np.radians(features["delivery_lat"])
        delta_lon = np.radians(features["delivery_lon"] - features["pickup_lon"])
        haversine = np.sin((delivery_lat - pickup_lat) / 2) ** 2 + (
            np.cos(pickup_lat) * np.cos(delivery_lat) * np.sin(delta_lon / 2) ** 2
        )
        air_miles = 2 * 3_959 * np.arcsin(np.sqrt(haversine.clip(0, 1)))
        features["detour_ratio"] = (features["distance"] / air_miles.clip(lower=50)).clip(0.75, 2)

        date = loads["date"]
        features["weekday"] = date.dt.dayofweek.astype(str)
        features["holiday"] = date.isin(HOLIDAYS.holidays(date.min(), date.max())).astype(float)
        features["lane"] = loads["pickup"] + " -> " + loads["delivery"]
        return features

    def _design(self, features: pd.DataFrame) -> csr_matrix:
        # Scaling lane indicators shrinks lane effects more strongly than city effects.
        blocks = [
            csr_matrix(self.splines.transform(features[self.numeric_columns])),
            self.categories.transform(features[self.categorical_columns]),
            0.3 * self.lanes.transform(features[["lane"]]),
            csr_matrix(features[["holiday"]].to_numpy()),
        ]
        if self.day_adjusted:
            blocks.append(csr_matrix(features[["market_index"]].to_numpy()))
        return hstack(blocks, format="csr")
