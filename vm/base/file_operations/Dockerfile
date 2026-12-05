# File Operations Dockerfile
# File manipulation and format handling

FROM ghcr.io/laude-institute/t-bench/ubuntu-24-04:latest

# Install system packages
RUN apt-get update && apt-get install -y \
    python3.12 \
    python3.12-venv \
    python3-pip \
    build-essential \
    git \
    curl \
    zip \
    unzip \
    p7zip-full \
    tar \
    gzip \
    bzip2 \
    xz-utils \
    file \
    imagemagick \
    ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# Set Python 3.12 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.12 1

# Install Python packages
RUN pip3 install --no-cache-dir --break-system-packages \
    pillow \
    pypdf \
    python-docx \
    openpyxl \
    chardet \
    requests \
    pyyaml

RUN pip3 install --break-system-packages pytest==9.2.0 pytest-json-ctrf==0.6.5

LABEL mtu=1
WORKDIR /app
