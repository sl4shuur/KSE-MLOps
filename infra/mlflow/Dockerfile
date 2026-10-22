FROM ghcr.io/mlflow/mlflow:v3.16.1
RUN pip install --no-cache-dir psycopg2-binary==2.9.11 boto3==1.42.23
COPY start.py /opt/mlflow/start.py
ENTRYPOINT []
CMD ["python", "/opt/mlflow/start.py"]
