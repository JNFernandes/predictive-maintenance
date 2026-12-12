# Prediction API for predictive maintenance (CPU; the model is mounted, not baked in)
FROM python:3.12-slim

# LightGBM needs OpenMP (libgomp), which the slim image doesn't include
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH="/opt/venv/bin:$PATH"

# Same layout as on your machine, so ../../platform/mlops-platform resolves the same way
COPY --from=platform pyproject.toml README.md /srv/platform/mlops-platform/
COPY --from=platform src /srv/platform/mlops-platform/src

WORKDIR /srv/projects/predictive-maintenance

# 1) Dependencies only (cached until pyproject.toml / uv.lock change)
COPY pyproject.toml uv.lock .python-version README.md ./
RUN uv sync --frozen --no-dev --no-install-project

# 2) The project's code
COPY src ./src
RUN uv sync --frozen --no-dev

EXPOSE 8000
CMD ["uvicorn", "predictive_maintenance.api:app", "--host", "0.0.0.0", "--port", "8000"]