PYTHON ?= python3
BUILD ?= build
MODEL ?= uma-s-1p2p1
OUT ?= $(BUILD)/validation/$(MODEL)
MANIFEST ?= $(BUILD)/$(MODEL)/manifest.json
BACKEND ?= cublaslt
MATH_MODE ?= fp32
CHUNK_SIZE ?= 4096
GEOMETRY_CACHE_MIB ?= 256
RESULTS ?= $(BUILD)/benchmark/$(MODEL)/$(BACKEND)
CUPO_SOURCE ?= ../cuPotential
.PHONY: build-cpu build-offline build-cupo test-cpu test-reference gpu-plan test-gpu bench-gpu profile-gpu report
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1

build-cpu:
	@$(PYTHON) -c 'import sys; assert sys.prefix != sys.base_prefix or "conda" in sys.prefix, "Use a dedicated virtual environment"'
	mkdir -p $(BUILD)/empty $(BUILD)/wheel
	cmake -S . -B $(BUILD)/core -DNETERO_OPENMM=OFF -DNETERO_CUDA=OFF -DNETERO_TESTS=ON -DCMAKE_BUILD_TYPE=Release
	cmake --build $(BUILD)/core --parallel 2
	OPENMM_PLUGIN_DIR="$(abspath $(BUILD)/empty)" CMAKE_ARGS=-DNETERO_CUDA=OFF $(PYTHON) -m pip wheel --no-build-isolation --no-deps --no-index . -w $(BUILD)/wheel
	$(PYTHON) -m pip install --no-index --no-deps --force-reinstall $(BUILD)/wheel/openmm_uma-*.whl

build-offline:
	bash tools/offline.sh

build-cupo:
	$(PYTHON) tools/cupo/build.py --source "$(CUPO_SOURCE)" --output $(BUILD)/cupo

test-cpu: export OPENMM_PLUGIN_DIR := $(abspath $(BUILD)/empty)
test-cpu: export NETERO_EVAL := $(abspath $(BUILD)/core/tests/native/uma_eval)
test-cpu: export NETERO_SOLVATED_INPUTS := $(abspath $(BUILD)/solvated)
test-cpu: prepare-examples
	mkdir -p $(BUILD)/empty
	$(PYTHON) scripts/check_progress_size.py
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m unittest discover -s tests/uma -v
	$(PYTHON) -m unittest discover -s tests/native -v
	set -e; for family in uma-s-1p2p1 uma-m-1p1; do \
	  export NETERO_TEST_MODEL="$(abspath $(BUILD))/$$family.numa"; \
	  $(PYTHON) -m tools.uma.fixture --tiny --model $$family --out "$$NETERO_TEST_MODEL"; \
	  $(PYTHON) -m unittest discover -s tests/openmm -v; \
	  $(PYTHON) examples/simulation.py "$$NETERO_TEST_MODEL" --mode full; \
	  $(PYTHON) examples/simulation.py "$$NETERO_TEST_MODEL" --mode mixed; \
	done
	$(PYTHON) -m benchmarks.validation plan > $(BUILD)/gpu-plan.json

test-reference:
	bash tests/uma/official.sh $(MODEL) full $(BUILD)/$(MODEL)/reference

gpu-plan:
	@$(PYTHON) -m benchmarks.validation plan

test-gpu:
	$(PYTHON) -m benchmarks.validation test --out "$(OUT)"

bench-gpu profile-gpu:
	$(PYTHON) -m benchmarks.runner --manifest "$(MANIFEST)" --qualification "$(OUT)/qualified.json" --backend "$(BACKEND)" --math-mode "$(MATH_MODE)" --chunk-size "$(CHUNK_SIZE)" --geometry-cache-mib "$(GEOMETRY_CACHE_MIB)" --out "$(RESULTS)" $(if $(filter profile-gpu,$@),--profile $(PROFILE))

report:
	$(PYTHON) -m benchmarks.report "$(RESULTS)"

.PHONY: test-full-cpu
test-full-cpu: export OPENMM_PLUGIN_DIR := $(abspath $(BUILD)/empty)
test-full-cpu:
	mkdir -p $(BUILD)/empty
	set -e; for family in uma-s-1p2p1 uma-m-1p1; do \
	  model="$(abspath $(BUILD))/full-$$family.numa"; \
	  $(PYTHON) -m tools.uma.fixture --model $$family --out "$$model"; \
	  $(PYTHON) examples/simulation.py "$$model" --mode full; \
	  $(PYTHON) examples/simulation.py "$$model" --mode mixed; \
	done

.PHONY: prepare-examples example-cpu bench-examples-cpu
CASE ?= ligand
CASES ?= ligand complex
MODELS ?= uma-s-1p2p1 uma-m-1p1
STEPS ?= 3
FS ?= 0.1

prepare-examples:
	$(PYTHON) -m tools.solvated --out "$(BUILD)/solvated"

example-cpu: prepare-examples
ifndef CHECKPOINT
	$(PYTHON) -m tools.uma.fixture --tiny --model "$(MODEL)" --out "$(BUILD)/solvated/tiny-$(MODEL).numa"
endif
	$(PYTHON) examples/solvated.py --case "$(CASE)" --inputs "$(BUILD)/solvated" --steps "$(STEPS)" \
	  --checkpoint "$(or $(CHECKPOINT),$(BUILD)/solvated/tiny-$(MODEL).numa)" --fs "$(FS)" \
	  --backend "$(BACKEND)" --math-mode "$(MATH_MODE)" --chunk-size "$(CHUNK_SIZE)" \
	  --geometry-cache-mib "$(GEOMETRY_CACHE_MIB)"

bench-examples-cpu: prepare-examples
	bash tools/benchmark_solvated.sh "$(PYTHON)" "$(abspath $(BUILD))" "$(MODELS)" "$(CASES)"
