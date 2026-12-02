CXX ?= g++
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wpedantic -fPIC -fno-fast-math
PYTHON ?= python3
MPICXX ?= mpicxx
MPI_RUNTIME_ONLY ?= 0

.PHONY: all test demo benchmark precision-pilot clean
all: build/libbackproject.so build/libprecision.so build/libct_engine.so

build/libct_engine.so: src/ct_engine.cpp src/bp_kernel.hpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -ffp-contract=off -fopenmp -shared $< -o $@

build/libbackproject.so: src/backproject.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -fopenmp -shared $< -o $@

build/libprecision.so: src/precision_backproject.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) -ffp-contract=off -fopenmp -shared $< -o $@

test: all build/cuda_host_harness
	PYTHONPATH=src $(PYTHON) scripts/run_tests.py

build/cuda_host_harness: tests/cuda_host_harness.cpp src/ct_cuda.cu src/bp_kernel.hpp
	mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off $< -o $@

demo: all
	$(PYTHON) scripts/reconstruct.py --size 256 --mode fp32 --threads 4 --compare

benchmark: all
	$(PYTHON) scripts/run_experiments.py

.PHONY: figures reproduce cuda-check package
figures: all
	$(PYTHON) scripts/make_figures.py
	$(PYTHON) scripts/write_docs.py
	$(PYTHON) scripts/make_presentation.py

cuda-check:
	$(PYTHON) scripts/benchmark_cuda.py

reproduce: test
	$(PYTHON) scripts/convert_precision.py --bundled
	$(PYTHON) scripts/validate_inputs.py
	$(PYTHON) scripts/run_experiments.py
	$(PYTHON) scripts/benchmark_mpi.py
	$(PYTHON) scripts/benchmark_cuda.py
	$(PYTHON) scripts/verify_policy_limit.py
	$(PYTHON) scripts/make_figures.py
	$(PYTHON) scripts/write_docs.py
	$(PYTHON) scripts/make_presentation.py
	$(PYTHON) scripts/check_repository.py

package:
	$(PYTHON) scripts/package_project.py

precision-pilot: all
	PYTHONPATH=src $(PYTHON) scripts/run_precision_pilot.py

clean:
	rm -rf build

.PHONY: mpi
mpi: build/ct_mpi

build/ct_mpi: src/ct_mpi.cpp src/bp_kernel.hpp src/openmpi_runtime_api.hpp
	mkdir -p build
ifeq ($(MPI_RUNTIME_ONLY),1)
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off -DCT_OPENMPI_RUNTIME_ONLY $< -Wl,-l:libmpi.so.40 -o $@
else
	$(MPICXX) -O3 -std=c++17 -Wall -Wextra -Wpedantic -fno-fast-math -ffp-contract=off $< -o $@
endif
