FROM python:3.11-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 HF_HOME=/cache/huggingface HOME=/home/egohand
COPY requirements.txt requirements-dashboard.txt requirements-advanced.txt requirements-embedding.txt ./
ARG INSTALL_EMBEDDING=0
RUN pip install --no-cache-dir -r requirements-advanced.txt && if [ "$INSTALL_EMBEDDING" = "1" ]; then pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements-embedding.txt; fi
COPY . .
RUN mkdir -p /cache/huggingface /home/egohand && chown -R 10001:10001 /cache /home/egohand
USER 10001:10001
CMD ["uvicorn","service_api:app","--host","0.0.0.0","--port","8000"]
