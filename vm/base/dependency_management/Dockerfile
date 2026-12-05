# Dependency Management Dockerfile
# Minimal base for testing package installation and dependency resolution skills

FROM ghcr.io/laude-institute/t-bench/ubuntu-24-04:latest

RUN apt-get update && apt-get install -y --no-install-recommends python3-pip && rm -rf /var/lib/apt/lists/*

RUN pip3 install --break-system-packages pytest==9.2.0 pytest-json-ctrf==0.6.5

LABEL mtu=1
WORKDIR /app
