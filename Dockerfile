# syntax=docker/dockerfile:1.7

# Pin the tag's linux/amd64 manifest (not its OCI attestation manifest).
ARG RUNPOD_BASE_IMAGE=runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404@sha256:4d1721e62b56d345c83b4fd6090664be6daf9312caab5b2e76f23d8231941851
FROM ${RUNPOD_BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ENV APP_HOME=/app \
    BUNDLE_PATH=/usr/local/bundle \
    BUNDLE_JOBS=4 \
    BUNDLE_RETRY=3 \
    LD_LIBRARY_PATH=/opt/libtorch/lib:/usr/local/cuda/lib64:/usr/local/cuda/lib

RUN apt-get update --yes && \
    DEBIAN_FRONTEND=noninteractive apt-get install --yes --no-install-recommends \
      build-essential \
      pkg-config \
      ruby-dev \
      ruby-full && \
    gem install bundler --no-document && \
    rm -rf /var/lib/apt/lists/*

# The Python wheel in the Runpod image contains the matching LibTorch headers
# and shared libraries. Reuse it instead of adding another multi-gigabyte copy.
RUN torch_dir="$(python3 -c 'import os, torch; print(os.path.dirname(torch.__file__))')" && \
    ln -s "${torch_dir}" /opt/libtorch && \
    test "$(python3 -c 'import torch; print(torch.__version__)')" = "2.8.0+cu128" && \
    test "$(python3 -c 'import torch; print(torch.compiled_with_cxx11_abi())')" = "True"

WORKDIR ${APP_HOME}

COPY Gemfile Gemfile.lock ./

RUN bundle config set build.torch-rb \
      "--with-torch-dir=/opt/libtorch --with-cuda-dir=/usr/local/cuda" && \
    bundle install && \
    bundle exec ruby -e 'require "torch"; abort "Torch tensor smoke test failed" unless Torch.ones(1).item == 1'

COPY *.rb README.md ./

# The parent image's startup command is intentionally retained so Runpod can
# start its SSH/Jupyter services. Terraform sets DATA_DIR and WEIGHTS_DIR to
# directories on the persistent Pod volume.
