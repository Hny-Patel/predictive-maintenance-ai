"""Tiny S3 helper compatible with MinIO."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import boto3

from pdm.config.settings import get_settings


def build_s3() -> Any:
    s = get_settings()
    return boto3.client(
        "s3",
        endpoint_url=s.s3_endpoint_url,
        aws_access_key_id=s.s3_access_key,
        aws_secret_access_key=s.s3_secret_key,
        region_name="us-east-1",
    )


def upload_file(local: str | Path, key: str, bucket: str | None = None) -> str:
    s3 = build_s3()
    b = bucket or get_settings().s3_bucket
    s3.upload_file(str(local), b, key)
    return f"s3://{b}/{key}"


def download_file(key: str, local: str | Path, bucket: str | None = None) -> Path:
    s3 = build_s3()
    b = bucket or get_settings().s3_bucket
    Path(local).parent.mkdir(parents=True, exist_ok=True)
    s3.download_file(b, key, str(local))
    return Path(local)
