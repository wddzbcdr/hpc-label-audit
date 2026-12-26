# Everything here runs from the files in this repository, without a download. About one minute in total.
PYTHON ?= python

all: test check example tables

# tests of the audit tool and of the replay rules
test:
	cd labelaudit && $(PYTHON) -m pytest -q
	$(PYTHON) -m pytest -q tests

# recompute the two main results from the released caches and compare them with the stored files
check:
	$(PYTHON) scripts/replay_from_cache.py
	$(PYTHON) scripts/cells_from_cache.py

# one rack, three days: from the raw records to the published label
example:
	$(PYTHON) example/run_example.py > /dev/null

# numbers, tables and figures of the paper
tables:
	$(PYTHON) scripts/results.py > /dev/null
	$(PYTHON) scripts/figjobs.py
	$(PYTHON) scripts/figsteps.py
	@echo "written to paper/"

.PHONY: all test check example tables
