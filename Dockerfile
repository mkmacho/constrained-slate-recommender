FROM ghcr.io/astral-sh/uv:0.12.2 AS uv
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_NO_CACHE=1

WORKDIR /app

COPY --from=uv /uv /uvx /bin/
COPY pyproject.toml uv.lock README.md LICENSE ./
COPY slate ./slate
RUN uv sync --frozen --no-dev --extra s3 --no-editable

ENV PATH="/app/.venv/bin:$PATH"

# Unprivileged user; the cache directory must be writable for S3 downloads.
RUN useradd --create-home --uid 10001 app \
    && mkdir -p /tmp/slate-cache \
    && chown app:app /tmp/slate-cache
USER app

EXPOSE 8080

# One worker, several threads: one copy of the catalog in memory per container,
# and a single in-process job registry so a job status lookup always reaches
# the process running the job.
CMD ["gunicorn", \
     "--bind", "0.0.0.0:8080", \
     "--workers", "1", \
     "--threads", "4", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "slate.api:wsgi()"]
