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

# Multi-platform Universal Dockerfile for eiq-aaf-connector

# This Dockerfile requires "kinara_llm_wrapper.so" to be built for the correct platform (arm64)

# Docker automatically provides these variables when using buildx with --platform:
# - TARGETOS: OS from --platform ("linux" from "linux/arm64")
# - TARGETARCH: Architecture from --platform ("arm64" from "linux/arm64")

# Build command:
# docker buildx build --platform linux/arm64 -t eiq-aaf-connector:arm64-1.0.0 --load .

ARG TARGETOS=linux
ARG TARGETARCH=arm64

FROM python:3.12-slim

ARG TARGETOS
ARG TARGETARCH

# Install uv package manager
COPY --from=ghcr.io/astral-sh/uv:0.7.8 /uv /uvx /bin/

WORKDIR /app

# Copy the product dependency files into the app folder
COPY pyproject.toml uv.lock /app

# Install dependencies
RUN uv sync --locked

# Copy the files in the root of eiq-aaf-connector (there has to be correct kinara_llm.so file for correct architecture)
COPY . /app

EXPOSE 8000

LABEL architecture="${TARGETARCH}"
LABEL os="${TARGETOS}"
LABEL org.opencontainers.image.title="eiq-aaf-connector"
LABEL org.opencontainers.image.description="OpenAI Compatible server for LLMs running on i.MX devices with Ara2 NPU"
LABEL org.opencontainers.image.authors="richard.gajdosik@nxp.com, octavian-tiberiu.sirbu@nxp.com"
LABEL org.opencontainers.image.vendor="NXP Semiconductors"

ENTRYPOINT [ "/bin/bash" ]

CMD [ "./startup_script.sh" ]
