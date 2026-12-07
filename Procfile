web: alembic upgrade head && uvicorn legtrack_media.main:app --host 0.0.0.0 --port ${PORT:-8001}
worker: python -m legtrack_media.worker
