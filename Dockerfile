FROM python:3.12-slim

WORKDIR /app

# Instala dependencias del sistema necesarias para compilar algunas librerías Python
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Railway inyecta la variable PORT automáticamente; escuchamos en ese puerto
CMD uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}
