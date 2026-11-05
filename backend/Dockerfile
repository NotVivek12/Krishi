FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
RUN pip install --upgrade pip \
    && pip install -r /app/backend/requirements.txt

COPY backend/ /app/backend/
COPY frontend/ /app/frontend/
COPY data/processed/regional_evidence.json /app/data/processed/regional_evidence.json
COPY ml/models/random_forest_model.pkl /app/ml/models/random_forest_model.pkl
COPY ml/models/encoders.pkl /app/ml/models/encoders.pkl
COPY ml/models/selection_model.joblib /app/ml/models/selection_model.joblib

WORKDIR /app/backend
RUN DJANGO_DEBUG=0 DJANGO_SECRET_KEY=build-only-static-files python manage.py collectstatic --noinput

EXPOSE 8000

CMD ["gunicorn", "config.wsgi:application", "--bind", "0.0.0.0:8000", "--workers", "2", "--threads", "2", "--timeout", "120", "--access-logfile", "-"]
