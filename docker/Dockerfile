# CatScreen offline demo image. Build from the repo root:  make docker-build
# Everything the app needs is inside: code, models, processed data, xTB cache, licences, and the
# UMA checkpoint if one was placed in docker/weights/ (gated download; see docs/uma_license.md).
FROM python:3.11.9-slim-bookworm

# WITH_UMA=0 leaves out torch/fairchem (about 1 GB) when no UMA weights are shipped; cached UMA
# results still display, only the live button is disabled.
ARG WITH_UMA=1

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libxrender1 libxext6 \
 && rm -rf /var/lib/apt/lists/*

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONDONTWRITEBYTECODE=1
COPY requirements.lock /tmp/requirements.lock
# The lock is a complete freeze, so --no-deps reproduces it exactly (no CUDA wheels pulled in).
RUN set -eux; \
    grep -vE '^(nvidia-.*)==' /tmp/requirements.lock > /tmp/req.txt; \
    if [ "$WITH_UMA" = "0" ]; then \
      grep -vE '^(torch|fairchem-core|e3nn|torchtnt|submitit|tensorboard|tensorboard-data-server|wandb)==' \
        /tmp/req.txt > /tmp/req2.txt && mv /tmp/req2.txt /tmp/req.txt; \
    fi; \
    pip install --no-deps --extra-index-url https://download.pytorch.org/whl/cpu -r /tmp/req.txt; \
    rm /tmp/req.txt /tmp/requirements.lock

RUN useradd --create-home --uid 1000 catscreen
WORKDIR /opt/catscreen
COPY --chown=catscreen:catscreen . /opt/catscreen

ENV PYTHONPATH=/opt/catscreen \
    CATSCREEN_WORKDIR=/opt/catscreen \
    CATSCREEN_UMA_DIR=/opt/catscreen/docker/weights \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    MPLCONFIGDIR=/tmp/matplotlib \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false \
    STREAMLIT_SERVER_HEADLESS=true

USER catscreen
WORKDIR /opt/catscreen/app
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=12 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=4).read()==b'ok' else 1)"
CMD ["python", "-m", "streamlit", "run", "Home.py"]
