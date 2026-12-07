# Resolve this tag to a digest with tools/docker-build.sh before building.
ARG PYTHON_BASE=python:3.10.12-slim-bookworm
FROM ${PYTHON_BASE}
ARG SOURCE_SHA=unrecorded
LABEL org.opencontainers.image.title="final training recipe manual VM reproduction" \
      org.opencontainers.image.revision="${SOURCE_SHA}"
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=1 \
    TF_DETERMINISTIC_OPS=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    MPLBACKEND=Agg MPLCONFIGDIR=/outputs/.cache/matplotlib \
    KERAS_HOME=/outputs/.cache/keras XDG_CACHE_HOME=/outputs/.cache \
    ECG_DATA_ROOT=/data ECG_OUTPUT_ROOT=/outputs \
    ECG_RESOURCE_PROFILE=/app/configs/resource_profile.json ECG_REQUIRE_CONTAINER_LIMITS=1
# Explicit wheel-library paths; the host driver is injected by NVIDIA Toolkit.
# This does not install/replace the VM's global CUDA toolkit or GPU driver.
ENV LD_LIBRARY_PATH=/usr/local/lib/python3.10/site-packages/nvidia/cublas/lib:/usr/local/lib/python3.10/site-packages/nvidia/cuda_cupti/lib:/usr/local/lib/python3.10/site-packages/nvidia/cuda_nvrtc/lib:/usr/local/lib/python3.10/site-packages/nvidia/cuda_runtime/lib:/usr/local/lib/python3.10/site-packages/nvidia/cudnn/lib:/usr/local/lib/python3.10/site-packages/nvidia/cufft/lib:/usr/local/lib/python3.10/site-packages/nvidia/curand/lib:/usr/local/lib/python3.10/site-packages/nvidia/cusolver/lib:/usr/local/lib/python3.10/site-packages/nvidia/cusparse/lib:/usr/local/lib/python3.10/site-packages/nvidia/nccl/lib:/usr/local/lib/python3.10/site-packages/nvidia/nvjitlink/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64 \
    PATH=/usr/local/lib/python3.10/site-packages/nvidia/cuda_nvcc/bin:${PATH}
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates libsndfile1 libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-lock.txt /opt/ecg-environment/requirements-lock.txt
# Wheels only: dependency resolution/build failure is a STOP, never an upgrade.
RUN python -m pip download --only-binary=:all: --dest /tmp/ecg-wheels \
      -r /opt/ecg-environment/requirements-lock.txt \
    && (cd /tmp/ecg-wheels && sha256sum *.whl) > /opt/ecg-environment/wheel-sha256.txt \
    && python -m pip install --no-index --find-links=/tmp/ecg-wheels \
      -r /opt/ecg-environment/requirements-lock.txt \
    && python -m pip check > /opt/ecg-environment/pip-check.txt \
    && python -m pip freeze --all > /opt/ecg-environment/freeze.txt \
    && python -c "import sys, tensorflow, keras, numpy, scipy, psutil; print(sys.version); print(tensorflow.__version__, keras.__version__, numpy.__version__, scipy.__version__, psutil.__version__)" > /opt/ecg-environment/core-versions.txt \
    && rm -rf /tmp/ecg-wheels /root/.cache/pip
WORKDIR /app
COPY . /app
RUN mkdir -p /data/raw /data/reference /data/processed /outputs
ENTRYPOINT ["python", "-B", "/app/main.py"]
CMD ["--help"]
