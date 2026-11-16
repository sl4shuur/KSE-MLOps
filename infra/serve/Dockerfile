# ML service and drift job image, built from the repository root by `make up`.
# Dependencies first, then the project: https://docs.astral.sh/uv/guides/integration/docker/#intermediate-layers
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/app/.venv/bin:$PATH
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --group train --group data --group serve --group monitor
COPY README.md config.yaml ./
COPY src ./src
RUN uv sync --locked --group train --group data --group serve --group monitor
EXPOSE 8000
CMD ["uvicorn", "cryptosignal.serve.ml_app:app", "--host", "0.0.0.0", "--port", "8000"]
