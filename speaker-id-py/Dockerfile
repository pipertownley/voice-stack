FROM python:3.11-slim

WORKDIR /app

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 libsndfile1 curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

ENV MODEL_NAME=titanet_large
RUN python -c "from nemo.collections.asr.models import EncDecSpeakerLabelModel; EncDecSpeakerLabelModel.from_pretrained(model_name='${MODEL_NAME}')"

COPY model/ ./model/
COPY main.py log_config.py settings.py store.py identity.py .

RUN mkdir -p /data
VOLUME /data

EXPOSE 3001
ENV DEVICE=cpu
ENV DB_PATH=/data/voice_identity.db
# Single worker required: IdentityService serializes matching behind an
# in-process lock; multiple workers would reintroduce duplicate-speaker races.
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "3001"]
