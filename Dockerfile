FROM python:3.11-slim

WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu -e .[serve]

COPY configs ./configs
COPY data ./data

# Train a small model at build time so the image serves out of the box.
# Mount your own checkpoint at /app/checkpoints to skip this.
RUN lstm-textgen train --config configs/quick.yaml --output-dir checkpoints --sample-every-epoch false

EXPOSE 8000
CMD ["lstm-textgen", "serve", "--checkpoint", "checkpoints/best.pt", "--host", "0.0.0.0", "--port", "8000"]
