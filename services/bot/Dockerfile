FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libopus0 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY services/bot/requirements-bot.txt /tmp/requirements-bot.txt
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir -r /tmp/requirements-bot.txt

COPY services/bot/app /app/app
COPY services/bot/persona_baseline.txt /app/persona_baseline.txt

CMD ["python", "-m", "app.main"]
