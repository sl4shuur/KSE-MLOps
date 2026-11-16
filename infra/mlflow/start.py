"""Create the MLflow and DVC buckets if missing, then hand this process over to MLflow."""

import os

import boto3

BUCKETS = ("mlflow", "dvc")

# Server flags: https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/
SERVER = [
    "mlflow", "server",
    "--host", "0.0.0.0",
    "--port", "5000",
    # One worker fits a 4 GB Minikube; the default starts several (Lab 4 notes).
    "--workers", "1",
    "--backend-store-uri", "postgresql://mlflow@postgres/mlflow",
    "--serve-artifacts",
    "--artifacts-destination", "s3://mlflow",
    "--allowed-hosts", "localhost:*,127.0.0.1:*,mlflow:*",
]  # fmt: skip

# https://docs.aws.amazon.com/boto3/latest/reference/core/session.html#boto3.session.Session.client
s3 = boto3.client("s3", endpoint_url=os.environ["MLFLOW_S3_ENDPOINT_URL"])

# https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/list_buckets.html
existing = {bucket["Name"] for bucket in s3.list_buckets()["Buckets"]}
for name in BUCKETS:
    if name not in existing:
        # https://docs.aws.amazon.com/boto3/latest/reference/services/s3/client/create_bucket.html
        s3.create_bucket(Bucket=name)

os.execvp(SERVER[0], SERVER)
