"""Marshmallow request/response schemas. Mirror docs/openapi.yaml."""
from __future__ import annotations

from marshmallow import Schema, fields, validate


class WindowSchema(Schema):
    vib_rms = fields.List(fields.Float(), required=True, validate=validate.Length(min=64))
    vib_kurtosis = fields.List(fields.Float(), load_default=list)
    bearing_temp = fields.List(fields.Float(), load_default=list)
    flow = fields.List(fields.Float(), load_default=list)
    pressure = fields.List(fields.Float(), load_default=list)
    shaft_speed_rpm = fields.List(fields.Float(), load_default=list)


class PredictRequestSchema(Schema):
    asset_id = fields.String(required=True, validate=validate.Regexp(r"^[A-Z0-9_]+$"))
    timestamp = fields.DateTime(required=True)
    window = fields.Nested(WindowSchema, required=True)


class BatchItemSchema(Schema):
    timestamp = fields.DateTime(required=True)
    window = fields.Nested(WindowSchema, required=True)


class BatchPredictRequestSchema(Schema):
    asset_id = fields.String(required=True, validate=validate.Regexp(r"^[A-Z0-9_]+$"))
    windows = fields.List(fields.Nested(BatchItemSchema), required=True, validate=validate.Length(min=1, max=1000))
