#!/bin/bash

set -e
echo "Installing Build Dependencies"

sudo apt update
sudo apt install -y debhelper dh-python git build-essential \
    python3-dev python3-setuptools python3-build python3-pip \
    pybuild-plugin-pyproject python3-wheel

echo "Build dependencies installed successfully"
