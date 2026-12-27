FROM python:3.12-slim

WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.6
ENV UV_NO_DEV=1 UV_NO_CACHE=1

COPY pyproject.toml uv.lock ./
RUN uv sync --locked
COPY fashion_mnist/ ./fashion_mnist/

CMD ["uv", "run", "python", "-m", "fashion_mnist.evaluate", "--help"]
