FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model/ ./model/
COPY main.py log_config.py .

EXPOSE 3001
ENV MODEL_PATH=model/speakerCNN_scratch.plt
ENV DEVICE=cpu
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "3001"]
