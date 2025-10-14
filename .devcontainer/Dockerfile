FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    git wget unzip ca-certificates libgl1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /workspace
