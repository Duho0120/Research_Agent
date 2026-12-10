FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY gateway/requirements.txt /app/requirements.txt
RUN python -m pip install --no-cache-dir -r /app/requirements.txt
COPY gateway/app.py /app/app.py
COPY gateway/orchestrator.py /app/orchestrator.py

EXPOSE 8080
CMD ["python", "-B", "/app/app.py"]
