# LLM service image: retrieval and prompts run here, the model stays behind the Groq API.
# Dependencies first, then the project: https://docs.astral.sh/uv/guides/integration/docker/#intermediate-layers
FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.6 /uv /bin/
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PATH=/app/.venv/bin:$PATH HF_HOME=/app/huggingface
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --group rag --group serve
COPY README.md config.yaml ./
COPY prompts ./prompts
COPY src ./src
RUN uv sync --locked --group rag --group serve

# Bake the embedding model into the image so pods start without a download.
RUN python -c "from cryptosignal.config import get_config; from cryptosignal.news.index import load_embedder; load_embedder(get_config().news.embedding_model)"
EXPOSE 8000
CMD ["uvicorn", "cryptosignal.serve.news_app:app", "--host", "0.0.0.0", "--port", "8000"]
