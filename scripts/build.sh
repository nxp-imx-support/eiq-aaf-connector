#!/bin/bash

set -e


# Update git submodules if needed
echo "Updating git submodules..."
git submodule update --init --recursive

# Get the current directory name for package naming
PACKAGE_NAME="eiq-aaf-connector"
CURRENT_DIR=$(pwd)

# Build the Debian package
echo "Building Debian package..."
cd ./package/
dpkg-buildpackage -us -uc -A

# Create output directory if it doesn't exist
cd ..
mkdir -p build/deb

# Move all output files to build/deb/
echo "Moving output files to build/deb/..."
mv -v ./${PACKAGE_NAME}_* build/deb/

echo "Build completed! Output files are in build/deb/"
ls -la build/deb/
