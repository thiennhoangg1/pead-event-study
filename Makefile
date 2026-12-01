# Single entrypoint. `make all` reproduces everything in results/ and figures/.
PY ?= .venv/bin/python

.PHONY: all venv build data study benchmark placebo figures test clean

all: build data study benchmark placebo figures test

venv:
	python3.11 -m venv .venv
	$(PY) -m pip install -r requirements.txt

build:            ## C++17 / pybind11 extension -> pead/_fastar*.so
	$(PY) setup.py build_ext --inplace

data:             ## download + cache Wikipedia universe and Yahoo prices/earnings into data/ (gitignored)
	$(PY) -m pead.data

study:            ## event study + walk-forward backtests -> results/RESULTS.md, *.csv, summary.json
	$(PY) scripts/run_study.py

benchmark:        ## pure Python vs NumPy vs C++ -> results/benchmark.json
	$(PY) scripts/benchmark.py

placebo:          ## 200-replication placebo test -> results/placebo.json
	$(PY) scripts/placebo.py --reps 200

figures:          ## README figures from results/ -> figures/*.png
	$(PY) scripts/make_figures.py

test:
	$(PY) -m pytest -q

clean:
	rm -rf build pead/_fastar*.so .pytest_cache
