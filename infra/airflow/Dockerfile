# Built from the repository root so it can copy the project.
# Extend with pip and pin apache-airflow: https://airflow.apache.org/docs/docker-stack/build-extending.html#rules-to-follow-when-extending-the-image
FROM apache/airflow:3.3.1-python3.13
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /uvx /bin/
COPY pyproject.toml uv.lock /opt/cryptosignal/
RUN uv export --project /opt/cryptosignal --frozen --no-dev --no-emit-project --no-hashes -o /tmp/requirements.txt \
  && pip install --no-cache-dir "apache-airflow==3.3.1" -r /tmp/requirements.txt
COPY config.yaml /opt/cryptosignal/
COPY src /opt/cryptosignal/src
COPY dags /opt/cryptosignal/dags
ENV PYTHONPATH=/opt/cryptosignal/src
