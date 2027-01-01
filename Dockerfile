FROM python:3.13-slim
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN useradd --uid 1000 assistant && mkdir -p data && chown assistant data
USER assistant
ENV IN_CONTAINER=1 PYTHONUNBUFFERED=1
CMD ["python", "-m", "assistant.server"]
