FROM apache/airflow:2.9.2-python3.11
USER root
RUN apt-get update && apt-get install -y --no-install-recommends build-essential && rm -rf /var/lib/apt/lists/*
USER airflow
COPY --chown=airflow:root pyproject.toml /opt/airflow/
RUN pip install --no-cache-dir \
    numpy pandas scipy scikit-learn xgboost mlflow pandera pydantic pydantic-settings \
    pyarrow python-json-logger boto3 pyyaml requests
COPY --chown=airflow:root src /opt/airflow/src
COPY --chown=airflow:root airflow/dags /opt/airflow/dags
COPY --chown=airflow:root airflow/plugins /opt/airflow/plugins
COPY --chown=airflow:root configs /opt/airflow/configs
ENV PYTHONPATH=/opt/airflow/src
