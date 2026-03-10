UVICORN_APP=src.eiq_aaf_connector.main:app

PORT=8000

.PHONY: help
help:
	@echo "Common targets:"
	@echo "  make configure       - Install Project dependencies"
	@echo "  make build           - Build Py Wheel and C/C++ Code"
	@echo "  make install         - Install wheel to a Python env"
	@echo "  make clean           - Remove wheel"

.PHONY: configure
configure:
	bash scripts/configure.sh

.PHONY: build
build:
	bash scripts/build.sh

.PHONY: clean
clean:
	rm -rf build/
	cd package && dh clean

.PHONY: install
install:
	# This target can be used for installing the built package
	@echo "Built packages are available in build/deb/"
	@ls -la build/deb/ 2>/dev/null || echo "No packages found. Run 'make build' first."

.PHONY: up
up:
	uv run \
		uvicorn $(UVICORN_APP) \
			--host 0.0.0.0 \
			--port $(PORT)

.PHONY: test-setup
test-setup:
	uv sync \
		--extra test

.PHONY: test
test: test-setup
	uv run \
		pytest
