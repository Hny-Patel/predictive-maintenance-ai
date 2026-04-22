FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends build-essential git && rm -rf /var/lib/apt/lists/*
RUN groupadd -g 1000 appuser && useradd -m -u 1000 -g appuser appuser
ENV PYTHONPATH=/app/src PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml ./
RUN pip install --no-cache-dir poetry==1.8.3 && poetry config virtualenvs.create false && \
    poetry install --no-root --without dev || pip install \
    numpy pandas scipy scikit-learn xgboost tensorflow imbalanced-learn pyarrow pandera \
    pydantic pydantic-settings mlflow boto3 pyyaml python-json-logger requests
COPY src ./src
COPY configs ./configs
COPY scripts ./scripts
USER appuser
ENTRYPOINT ["python", "-m", "pdm.training.train"]
