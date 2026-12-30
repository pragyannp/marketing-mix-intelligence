# docker build -t marketing-mix .
# docker run --rm -p 8000:8000 marketing-mix                                                        (the web service, with the trained model)
# docker run --rm -v ./data/raw:/app/data/raw:ro -v mix:/app/artifacts marketing-mix all              (read, measure, train and examine)
FROM python:3.11-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
ENV MIX_HOME=/app PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN pip install --no-cache-dir --no-deps -e . && useradd --create-home app && mkdir -p artifacts reports && chown -R app artifacts reports
USER app
EXPOSE 8000
HEALTHCHECK CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
ENTRYPOINT ["python", "-m", "marketing_mix"]
CMD ["serve", "--host", "0.0.0.0"]
