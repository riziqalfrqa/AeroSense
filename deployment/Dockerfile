FROM python:3.12-slim
WORKDIR /srv/aerosense
ENV PYTHONUNBUFFERED=1
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt gunicorn==23.0.0
COPY app.py inference.py .
COPY models/ models/
COPY results/split.csv results/
COPY static/ static/
COPY templates/ templates/
USER 65534:65534
CMD ["gunicorn", "--bind", "0.0.0.0:8000", "--threads", "2", "--timeout", "120", "app:app"]
