# Copyright 2025 NXP
#
# NXP Confidential and Proprietary. This software is owned or controlled by NXP
# and may only be used strictly in accordance with the applicable license terms.
# By expressly accepting such terms or by downloading, installing, activating
# and/or otherwise using the software, you are agreeing that you have read, and
# that you agree to comply with and are bound by, such license terms.
# If you do not agree to be bound by the applicable license terms, then you may
# not retain, install, activate or otherwise use the software.
#

# Multi-platform Universal Dockerfile for naf-connector

# This Dockerfile requires rt-sdk-ara2 to be in the root of the naf-connector by using these commands
    # - git clone <naf-connector> .
    # - git submodule init
    # - git submodule update
# This Dockerfile requires llama2-7b-specd or other supported model by Kinara to be in the file path "/usr/share/llm/"
# This Dockerfile requires a flag for the used model (e.g. llama2-7b-specd) to be set to true in the config in file path "naf-connector/config/server_config.json"
# This Dockerfile requires "kinara_llm_wrapper.so" to be built for the correct platform (arm/x86)

# Docker automatically provides these variables when using buildx with --platform:
# - TARGETOS: OS from --platform (linux" from "linux/arm64")
# - TARGETARCH: Architecture from --platform ("arm64" from "linux/arm64")

# Build commands (choose one):
# docker buildx build --platform linux/amd64 -t naf-connector:amd64 --load .
# docker buildx build --platform linux/arm64 -t naf-connector:arm64 --load .
# docker build -t naf-connector:arm64 .

# Run command (example with model llama2-7b-specd)
# docker run -v /var/run/proxy.sock:/var/run/proxy.sock:ro -v /usr/share/llm/llama2-7b-specd:/usr/share/llm/llama2-7b-specd:ro naf-connector:arm64

ARG TARGETOS=linux
ARG TARGETARCH=arm64

FROM python:3.12-slim

ARG TARGETOS
ARG TARGETARCH

# Install uv package manager
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy the product dependency files into the app folder
COPY pyproject.toml uv.lock /app

# Install dependencies
RUN uv sync

# Copy the files in the root of naf-connector (there has to be correct kinara_llm_wrapper.so file for correct architecture)
COPY . /app

EXPOSE 8000

LABEL architecture="${TARGETARCH}"
LABEL os="${TARGETOS}"
LABEL maintainer="naf-connector"

ENTRYPOINT [ "/bin/bash" ]

CMD [ "./startup_script.sh" ]
