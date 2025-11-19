# Dockerfile
FROM python:3.11-slim

# Evitar prompts interativos
ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependências de sistema mínimas (faiss, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copiar arquivos de requirements e instalar libs Python
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar código e dados (docs podem ser montados via volume)
COPY src ./src
COPY data ./data

ENV PYTHONPATH=/app

# Comando default: só para não ficar vazio
CMD ["bash"]
