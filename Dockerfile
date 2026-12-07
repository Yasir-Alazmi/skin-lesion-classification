# Torch-free inference service: ONNX Runtime + FastAPI (serving/).
#   docker build -t skin-lesion .                 # downloads the 4 ONNX members from the HF model repo
#   docker run -p 8080:8080 skin-lesion           # GET /health, GET /info, POST /predict
# CI: --build-arg MODEL_SOURCE=none and mount a model directory at /app/models.
# Research demo only: not a medical device.
FROM python:3.12-slim

WORKDIR /app
COPY serving/requirements.txt serving/requirements.txt
RUN pip install --no-cache-dir -r serving/requirements.txt

ARG MODEL_SOURCE=hf
ARG MODEL_REPO=Yasir-Alazmi/skin-lesion-convnext-ensemble
RUN if [ "$MODEL_SOURCE" = "hf" ]; then \
      pip install --no-cache-dir huggingface_hub && \
      python -c "from huggingface_hub import snapshot_download as d; d('$MODEL_REPO', local_dir='/app/models', allow_patterns=['*.onnx', 'ensemble_config.json'])" && \
      rm -rf /app/models/.cache && pip uninstall -y huggingface_hub; \
    fi

COPY serving/ serving/
RUN useradd --create-home app  # read-only access to /app is enough
USER app

ENV MODEL_DIR=/app/models
EXPOSE 8080
CMD ["uvicorn", "serving.app:app", "--host", "0.0.0.0", "--port", "8080"]
