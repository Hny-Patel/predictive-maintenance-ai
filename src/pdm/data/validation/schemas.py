"""Pandera schemas for inbound and feature-store frames."""
from __future__ import annotations

import pandera as pa
from pandera.typing import DataFrame, Series

from pdm.utils.exceptions import DataValidationError


class SensorRowSchema(pa.DataFrameModel):
    """One row of resampled (1 Hz) sensor data."""

    timestamp: Series[pa.DateTime] = pa.Field(coerce=True)
    asset_id: Series[str] = pa.Field(str_matches=r"^[A-Z0-9_]+$")
    vib_rms: Series[float] = pa.Field(ge=0.0, le=50.0, nullable=True)
    vib_kurtosis: Series[float] = pa.Field(ge=-10.0, le=200.0, nullable=True)
    vib_crest: Series[float] = pa.Field(ge=0.0, le=50.0, nullable=True)
    bearing_temp: Series[float] = pa.Field(ge=-40.0, le=250.0, nullable=True)
    flow: Series[float] = pa.Field(ge=0.0, le=1000.0, nullable=True)
    pressure: Series[float] = pa.Field(ge=0.0, le=5000.0, nullable=True)
    shaft_speed_rpm: Series[float] = pa.Field(ge=0.0, le=10_000.0, nullable=True)

    class Config:
        strict = "filter"
        coerce = True


class LabeledFeatureSchema(SensorRowSchema):
    """Sensor row + binary failure-horizon labels."""

    failure_within_24h: Series[int] = pa.Field(isin=[0, 1])
    failure_within_72h: Series[int] = pa.Field(isin=[0, 1])


def validate(frame: object, schema: type[pa.DataFrameModel]) -> DataFrame:
    """Validate a frame, re-raising as :class:`DataValidationError`."""
    try:
        return schema.validate(frame, lazy=True)  # type: ignore[arg-type]
    except pa.errors.SchemaErrors as exc:
        raise DataValidationError(
            "Schema validation failed", detail=str(exc.failure_cases.head(10).to_dict())
        ) from exc
