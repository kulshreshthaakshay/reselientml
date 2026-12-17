FROM python:3.12-slim
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 RML_HOME=/var/lib/resilientml
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 10001 trainer \
    && install -d -o trainer -g trainer /var/lib/resilientml
RUN python -m pip install --no-cache-dir --index-url "$TORCH_INDEX" 'torch>=2.4'
COPY pyproject.toml LICENSE ./
COPY src/ src/
RUN python -m pip install --no-cache-dir '.[api,gpu]'
COPY configs/cpu_demo.yaml configs/quick.yaml ./configs/
USER trainer
EXPOSE 8000
HEALTHCHECK --interval=20s --timeout=5s --start-period=20s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/ready', timeout=3).close()"]
CMD ["python","-m","uvicorn","resilientml.api.app:app","--host","0.0.0.0","--port","8000","--workers","1","--no-proxy-headers","--ws-max-size","4096"]
