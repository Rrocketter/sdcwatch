# sdcwatch health check in a container.
#
#   docker build -t sdcwatch .
#   docker run --rm --gpus all sdcwatch check               # 2 minute check of every GPU
#   docker run --rm --gpus all sdcwatch selftest --quick    # prove a flipped bit gets caught
#
# --gpus needs the NVIDIA Container Toolkit on the host. The image runs as a
# non-root user and writes nothing outside its own home directory.
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

# Triton compiles a small C launcher the first time it runs a kernel, so the
# image needs a C compiler.
RUN apt-get update \
 && apt-get install -y --no-install-recommends gcc libc6-dev \
 && rm -rf /var/lib/apt/lists/*

# On x86-64 Linux the default PyPI build of PyTorch ships CUDA and Triton.
# The nvml extra adds GPU temperature, clocks and power to the report.
WORKDIR /tmp/sdcwatch
COPY pyproject.toml README.md LICENSE NOTICE ./
COPY sdcwatch ./sdcwatch
RUN pip install --no-cache-dir ".[nvml]" \
 && cd / && rm -rf /tmp/sdcwatch

RUN useradd --create-home --uid 10001 sdcwatch
USER sdcwatch
WORKDIR /home/sdcwatch

# Ask the NVIDIA runtime for the CUDA driver (compute) and NVML (utility).
ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    PYTHONUNBUFFERED=1

ENTRYPOINT ["sdcwatch"]
CMD ["check"]
