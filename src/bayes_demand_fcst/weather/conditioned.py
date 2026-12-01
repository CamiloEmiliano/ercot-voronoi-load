"""Conditioned weather-variable transforms for Gate 4."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np
import pandas as pd

from bayes_demand_fcst.weather.interpolation import prior_shrunk_idw
from bayes_demand_fcst.weather.provenance import WeatherProvenance

ALTI_TO_HPA = 33.86389
MSLP_MIN_HPA = 965.0
MSLP_MAX_HPA = 1055.0
VSBY_MIN_MILES = 0.0
VSBY_MAX_MILES = 10.0
CLOUD_MIN = 0.0
CLOUD_MAX = 1.0
RAIN_CLOUD_THRESHOLD_INCHES = 0.05
RAIN_CLOUD_FLOOR = 0.75
FOG_VISIBILITY_THRESHOLD_MILES = 5.0
FOG_DRY_DEPRESSION_THRESHOLD_F = 6.0
DEFAULT_VISIBILITY_SPATIAL_LENGTH_M = 45_000.0
DEFAULT_CLOUD_SPATIAL_LENGTH_M = 100_000.0
DEFAULT_CONDITIONED_PRIOR_WEIGHT = 0.15
MISSING_PROVENANCE = 255


@dataclass(frozen=True, slots=True)
class DeltaPressureDrift:
    """Frozen physical drift for delta-p at one station-hour."""

    coefficients: tuple[float, float, float]
    sample_count: int
    design_condition: float

    def __post_init__(self) -> None:
        if len(self.coefficients) != 3 or not all(math.isfinite(value) for value in self.coefficients):
            raise ValueError("delta-pressure drift requires three finite coefficients")
        if self.sample_count < 3:
            raise ValueError("delta-pressure drift requires at least three training samples")
        if not math.isfinite(self.design_condition) or self.design_condition < 1.0:
            raise ValueError("delta-pressure drift design condition must be finite and at least one")

    def predict(self, elevation_m: float, tmpf_12h: float) -> float:
        """Evaluate beta_0 + beta_1*elev + beta_2*elev*(tmpf_12h - 59)."""
        if not math.isfinite(elevation_m) or not math.isfinite(tmpf_12h):
            raise ValueError("elevation_m and tmpf_12h must be finite")
        beta_0, beta_1, beta_2 = self.coefficients
        return float(beta_0 + beta_1 * elevation_m + beta_2 * elevation_m * (tmpf_12h - 59.0))


def fit_delta_pressure_drift(frame: pd.DataFrame) -> DeltaPressureDrift:
    """Fit the global elevation-temperature drift from frozen-window samples."""
    required = {"delta_p", "elevation_m", "tmpf_12h"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Delta-pressure drift samples are missing columns: {', '.join(missing)}")
    samples = frame.loc[:, list(required)].apply(pd.to_numeric, errors="coerce").copy()
    finite_rows = np.asarray(
        np.isfinite(samples.to_numpy(dtype=np.float64)).all(axis=1),
        dtype=np.bool_,
    )
    samples = samples.loc[finite_rows]
    if len(samples) < 3:
        raise ValueError("Delta-pressure drift requires at least three finite training samples")
    elevation = samples["elevation_m"].to_numpy(dtype=np.float64)
    design = np.column_stack(
        (
            np.ones(len(samples), dtype=np.float64),
            elevation,
            elevation * (samples["tmpf_12h"].to_numpy(dtype=np.float64) - 59.0),
        )
    )
    target = samples["delta_p"].to_numpy(dtype=np.float64)
    coefficients, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != 3 or not np.isfinite(coefficients).all():
        raise ValueError("Delta-pressure drift design matrix is rank deficient")
    condition = float(np.linalg.cond(design))
    return DeltaPressureDrift(
        (float(coefficients[0]), float(coefficients[1]), float(coefficients[2])),
        len(samples),
        condition,
    )


def impute_visibility(
    values: Sequence[float],
    distances_m: Sequence[float],
    *,
    spatial_length_m: float = DEFAULT_VISIBILITY_SPATIAL_LENGTH_M,
    prior_weight: float = DEFAULT_CONDITIONED_PRIOR_WEIGHT,
) -> float:
    """Estimate visibility in log space with a strictly clear-sky prior."""
    if len(values) != len(distances_m):
        raise ValueError("values and distances_m must have equal lengths")
    if not values:
        return VSBY_MAX_MILES
    value_array = np.asarray(tuple(values), dtype=np.float64)
    if not np.isfinite(value_array).all() or (value_array < VSBY_MIN_MILES).any():
        raise ValueError("visibility neighbors must be finite and non-negative")
    transformed = np.log(value_array + 0.1)
    estimate = prior_shrunk_idw(
        tuple(float(value) for value in transformed),
        distances_m,
        prior_value=math.log(VSBY_MAX_MILES + 0.1),
        spatial_length_m=spatial_length_m,
        prior_weight=prior_weight,
    )
    return float(np.clip(math.exp(estimate) - 0.1, VSBY_MIN_MILES, VSBY_MAX_MILES))


def impute_cloud_fraction(
    values: Sequence[float],
    distances_m: Sequence[float],
    *,
    spatial_length_m: float = DEFAULT_CLOUD_SPATIAL_LENGTH_M,
    prior_weight: float = DEFAULT_CONDITIONED_PRIOR_WEIGHT,
) -> float:
    """Estimate bounded cloud fraction with a clear-sky background prior."""
    if len(values) != len(distances_m):
        raise ValueError("values and distances_m must have equal lengths")
    if not values:
        return CLOUD_MIN
    value_array = np.asarray(tuple(values), dtype=np.float64)
    if not np.isfinite(value_array).all() or ((value_array < CLOUD_MIN) | (value_array > CLOUD_MAX)).any():
        raise ValueError("cloud-fraction neighbors must be finite and within [0, 1]")
    if np.all(value_array == CLOUD_MIN):
        return CLOUD_MIN
    if np.all(value_array == CLOUD_MAX):
        return CLOUD_MAX
    estimate = prior_shrunk_idw(
        tuple(float(value) for value in value_array),
        distances_m,
        prior_value=CLOUD_MIN,
        spatial_length_m=spatial_length_m,
        prior_weight=prior_weight,
    )
    return float(np.clip(estimate, CLOUD_MIN, CLOUD_MAX))


def reconstruct_mslp(frame: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct sea-level pressure from completed alti and delta-p fields."""
    required = {"alti", "delta_p"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"MSLP reconstruction is missing columns: {', '.join(missing)}")

    reconstructed = frame.copy()
    alti = pd.to_numeric(reconstructed["alti"], errors="coerce")
    delta_p = pd.to_numeric(reconstructed["delta_p"], errors="coerce")
    reconstructed["mslp"] = ALTI_TO_HPA * alti + delta_p
    if {"alti_provenance", "delta_p_provenance"}.issubset(reconstructed.columns):
        alti_provenance = pd.to_numeric(
            reconstructed["alti_provenance"], errors="coerce"
        ).fillna(MISSING_PROVENANCE)
        delta_provenance = pd.to_numeric(
            reconstructed["delta_p_provenance"], errors="coerce"
        ).fillna(MISSING_PROVENANCE)
        reconstructed["mslp_provenance"] = np.maximum(
            alti_provenance.to_numpy(dtype=np.float64),
            delta_provenance.to_numpy(dtype=np.float64),
        ).astype("uint8")
    if {"alti_kriging_variance", "delta_p_kriging_variance"}.issubset(reconstructed.columns):
        alti_variance = pd.to_numeric(reconstructed["alti_kriging_variance"], errors="coerce")
        delta_variance = pd.to_numeric(reconstructed["delta_p_kriging_variance"], errors="coerce")
        reconstructed["mslp_kriging_variance"] = (
            ALTI_TO_HPA**2 * alti_variance + delta_variance
        )
    return reconstructed


def reconcile_conditioned_variables(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Apply Gate 4 bounds, pressure reconstruction, and cross-variable guards."""
    reconciled = frame.copy()
    quality = {
        "mslp_clipped_low": 0,
        "mslp_clipped_high": 0,
        "vsby_clipped_low": 0,
        "vsby_clipped_high": 0,
        "vsby_fog_guard_resets": 0,
        "cloud_frac_clipped_low": 0,
        "cloud_frac_clipped_high": 0,
        "cloud_frac_rain_floor_adjustments": 0,
    }

    if {"alti", "delta_p"}.issubset(reconciled.columns):
        reconciled = reconstruct_mslp(reconciled)
        mslp_low = reconciled["mslp"].lt(MSLP_MIN_HPA)
        mslp_high = reconciled["mslp"].gt(MSLP_MAX_HPA)
        quality["mslp_clipped_low"] = int(mslp_low.sum())
        quality["mslp_clipped_high"] = int(mslp_high.sum())
        reconciled.loc[mslp_low, "mslp"] = MSLP_MIN_HPA
        reconciled.loc[mslp_high, "mslp"] = MSLP_MAX_HPA

    if "vsby" in reconciled.columns:
        reconciled["vsby"] = pd.to_numeric(reconciled["vsby"], errors="coerce")
        visibility_low = reconciled["vsby"].lt(VSBY_MIN_MILES)
        visibility_high = reconciled["vsby"].gt(VSBY_MAX_MILES)
        quality["vsby_clipped_low"] = int(visibility_low.sum())
        quality["vsby_clipped_high"] = int(visibility_high.sum())
        reconciled.loc[visibility_low, "vsby"] = VSBY_MIN_MILES
        reconciled.loc[visibility_high, "vsby"] = VSBY_MAX_MILES

        if {"tmpf", "dwpf", "p01i", "vsby_provenance"}.issubset(reconciled.columns):
            imputed_fog = (
                reconciled["vsby_provenance"].eq(WeatherProvenance.SPATIOTEMPORAL_KRIG)
                & reconciled["vsby"].lt(FOG_VISIBILITY_THRESHOLD_MILES)
                & reconciled["tmpf"].sub(reconciled["dwpf"]).gt(FOG_DRY_DEPRESSION_THRESHOLD_F)
                & reconciled["p01i"].le(0.0)
            )
            quality["vsby_fog_guard_resets"] = int(imputed_fog.sum())
            reconciled.loc[imputed_fog, "vsby"] = VSBY_MAX_MILES

    if "cloud_frac" in reconciled.columns:
        reconciled["cloud_frac"] = pd.to_numeric(reconciled["cloud_frac"], errors="coerce")
        cloud_low = reconciled["cloud_frac"].lt(CLOUD_MIN)
        cloud_high = reconciled["cloud_frac"].gt(CLOUD_MAX)
        quality["cloud_frac_clipped_low"] = int(cloud_low.sum())
        quality["cloud_frac_clipped_high"] = int(cloud_high.sum())
        reconciled["cloud_frac"] = reconciled["cloud_frac"].clip(CLOUD_MIN, CLOUD_MAX)

        if {"p01i", "cloud_frac_provenance"}.issubset(reconciled.columns):
            rain_floor = (
                reconciled["cloud_frac_provenance"].eq(WeatherProvenance.SPATIOTEMPORAL_KRIG)
                & reconciled["p01i"].ge(RAIN_CLOUD_THRESHOLD_INCHES)
                & reconciled["cloud_frac"].lt(RAIN_CLOUD_FLOOR)
            )
            quality["cloud_frac_rain_floor_adjustments"] = int(rain_floor.sum())
            reconciled.loc[rain_floor, "cloud_frac"] = RAIN_CLOUD_FLOOR

    return reconciled, quality
