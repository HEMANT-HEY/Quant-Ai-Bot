# QUANT AI Backend + Built Dashboard Service Container
# Note: MetaTrader 5 desktop terminal runs natively on Windows 11 / Windows VPS.
FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt pyproject.toml ./
RUN pip install --no-cache-dir \
    numpy pandas scipy pydantic pydantic-settings python-dotenv \
    fastapi "uvicorn[standard]" websockets sqlalchemy alembic \
    scikit-learn xgboost lightgbm joblib httpx pytest

COPY . /app/quant_ai

ENV PYTHONPATH=/app
ENV QUANT_AI_TRADING_MODE=DEMO_AUTO
ENV QUANT_AI_LIVE_TRADING_ENABLED=false
ENV QUANT_AI_API_HOST=0.0.0.0
ENV QUANT_AI_API_PORT=8000

EXPOSE 8000
CMD ["python", "-m", "quant_ai.main", "--serve-api"]

