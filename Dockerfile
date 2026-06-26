FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Bağımlılıkları önce kopyala (Docker katman cache'i için)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Container açılışında model yoksa eğit, sonra API'yi başlat
EXPOSE 8000
CMD ["sh", "-c", "[ -f models/current.txt ] || python -m src.train --skip-nn; uvicorn src.api:app --host 0.0.0.0 --port 8000"]
