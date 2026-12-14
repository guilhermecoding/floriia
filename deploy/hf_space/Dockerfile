FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app \
    PORT=7860

WORKDIR /app

# Install CPU-only PyTorch first (compact image size) and app dependencies
COPY requirements-space.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu \
        torch torchvision && \
    pip install --no-cache-dir -r requirements-space.txt

COPY app ./app
COPY src ./src
COPY configs ./configs
COPY checkpoints ./checkpoints
COPY outputs ./outputs
COPY data ./data

RUN mkdir -p data/kalanchoe/staging data/kalanchoe/optical_sessions

EXPOSE 7860
CMD ["uvicorn", "app.kalanchoe_ui.server:app", "--host", "0.0.0.0", "--port", "7860"]
