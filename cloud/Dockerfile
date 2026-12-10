FROM python:3.11-bookworm
RUN apt-get update && apt-get install -y --no-install-recommends git curl build-essential libegl1 libgl1-mesa-dri libgomp1 && rm -rf /var/lib/apt/lists/*
WORKDIR /srv/polygen
COPY cloud/requirements.txt /tmp/polygen-requirements.txt
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0+cpu \
    && pip install --no-cache-dir -r /tmp/polygen-requirements.txt \
    && CMAKE_BUILD_PARALLEL_LEVEL=2 pip install --no-cache-dir --no-deps --no-build-isolation git+https://github.com/tatsy/torchmcubes.git@a9ac95aa329957ba646e7bb057f825f5dfa77f38
ENV TRIPOSR_ROOT=/opt/triposr TRIPOSR_WEIGHTS=/opt/weights U2NET_HOME=/opt/u2net HF_HOME=/opt/hf \
    POLYGEN_CLOUD_RUNTIME=1 OMP_NUM_THREADS=2
RUN git clone https://github.com/VAST-AI-Research/TripoSR.git /opt/triposr \
    && git -C /opt/triposr checkout 107cefdc244c39106fa830359024f6a2f1c78871 \
    && mkdir -p /opt/weights /opt/u2net /opt/hf \
    && python -c "from huggingface_hub import hf_hub_download as dl; [dl('stabilityai/TripoSR', f, revision='5b52193', local_dir='/opt/weights') for f in ('config.yaml','model.ckpt')]; dl('facebook/dino-vitb16', 'config.json')" \
    && curl -fL https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx -o /opt/u2net/u2net.onnx \
    && chmod -R a+rX /opt/triposr /opt/weights /opt/u2net /opt/hf
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
COPY cloud/run_triposr.py cloud/worker.py /srv/polygen/cloud/
COPY backend/triposr_runner.py /srv/polygen/backend/
USER 1000
EXPOSE 7860
CMD ["python", "-m", "uvicorn", "cloud.worker:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1", "--no-access-log"]
