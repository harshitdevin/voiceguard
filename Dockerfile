FROM python:3.10-slim

WORKDIR /app

# System audio libs for librosa / soundfile / MP3 & M4A decoding
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-download the deepfake model into the image so cold starts are fast
RUN python -c "from transformers import AutoFeatureExtractor, AutoModelForAudioClassification; \
    AutoFeatureExtractor.from_pretrained('Hemgg/Deepfake-audio-detection'); \
    AutoModelForAudioClassification.from_pretrained('Hemgg/Deepfake-audio-detection')"

COPY . .

ENV PORT=5001
EXPOSE 5001

CMD ["sh", "-c", "gunicorn --bind 0.0.0.0:${PORT} --workers 1 --threads 2 --timeout 120 server:app"]
