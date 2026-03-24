.PHONY: help configure build clean install

help:
	@echo "Common targets:"
	@echo "  make configure       - Install Project dependencies"
	@echo "  make build           - Build Py Wheel and C/C++ Code"
	@echo "  make install         - Install wheel to a Python env"
	@echo "  make clean           - Remove wheel"

configure:
	bash scripts/configure.sh

build:
	bash scripts/build.sh

clean:
	rm -rf build/
	cd package && dh clean

install:
	# This target can be used for installing the built package
	@echo "Built packages are available in build/deb/"
	@ls -la build/deb/ 2>/dev/null || echo "No packages found. Run 'make build' first."
