# ManthanQuant build targets
# Usage: make build  (compile CUDA extensions)
#        make test   (run accuracy tests)
#        make clean  (remove build artifacts)

PYTHON ?= python3
VENV ?= ~/turboquant-venv

.PHONY: build test clean

build:
	TORCH_CUDA_ARCH_LIST="8.0 9.0 12.0 12.1" $(VENV)/bin/$(PYTHON) setup.py develop

test: build
	$(VENV)/bin/$(PYTHON) tests/test_roundtrip.py

clean:
	rm -rf build/ dist/ *.egg-info manthanquant/_C*.so manthanquant/__pycache__
