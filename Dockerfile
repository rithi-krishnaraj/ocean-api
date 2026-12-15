FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app.py auth.py visibility.py tables.py importer.py convert.py stats.py report.py progress.py index.html ./

# numba caches its compiled statistics kernels here (the container runs as the host user)
ENV NUMBA_CACHE_DIR=/tmp/numba-cache

# Datasets live here (imported by importer.py); mounted from the host so they survive rebuilds.
RUN mkdir -p /app/data
VOLUME /app/data

EXPOSE 8001

# --proxy-headers: runs behind nginx-proxy in production (HTTPS terminates there)
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001", "--proxy-headers", "--forwarded-allow-ips", "*"]
