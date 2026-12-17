PYTHON ?= python3
.PHONY: test verify plots gateway-test fleet-replay

test:
	$(PYTHON) -m unittest discover -s tests
	@set -e; for file in scripts/*.sh; do bash -n "$$file"; done

verify: test
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	$(PYTHON) analyze.py --dest "$$tmp"; \
	for variant in fprofile ngprofile gprofile; do cmp results/profile/requests.jsonl "results/$$variant/requests.jsonl"; done; \
	$(PYTHON) controls.py --dest "$$tmp"; \
	$(PYTHON) windows/report.py --dest "$$tmp"; \
	$(PYTHON) fleet/diagnose.py --dest "$$tmp"; \
	$(PYTHON) interference/report.py --dest "$$tmp"; \
	$(PYTHON) pressure/report.py --dest "$$tmp"; \
	$(PYTHON) routing/report.py --dest "$$tmp"; \
	$(PYTHON) routing/choice_report.py --dest "$$tmp"; \
	$(PYTHON) routing/diagnostic_report.py --dest "$$tmp"; \
	$(PYTHON) gateway/report.py --dest "$$tmp"; \
	$(PYTHON) kernels/report.py --dest "$$tmp"; \
	for dir in profile fprofile ngprofile gprofile; do \
	  $(PYTHON) scripts/kernel_report.py --root "results/$$dir" --dest "$$tmp/$$dir"; \
	  for file in totals.csv families.csv paired.csv; do cmp "results/$$dir/$$file" "$$tmp/$$dir/$$file"; done; \
	done; \
	for file in results/*.csv; do cmp "$$file" "$$tmp/$$(basename "$$file")"; done; \
	for file in "$$tmp"/*.csv; do test -f "results/$$(basename "$$file")"; done; \
	echo "Measured tables match."
	$(MAKE) fleet-replay

fleet-replay:
	@set -eu; tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; \
	for layout in "" "-unified"; do \
	  $(PYTHON) fleet/plan.py --root "results/fleet$$layout" --dest "$$tmp/projections$$layout"; \
	  diff -qr "projections$$layout" "$$tmp/projections$$layout"; \
	done; echo "Fleet simulations match."

gateway-test:
	cd gateway && go test -race -count=3 ./... && go vet ./...

plots:
	$(PYTHON) plot.py
	$(PYTHON) plot_fleet.py
	$(PYTHON) plot_engines.py
	$(PYTHON) plot_operations.py
	$(PYTHON) plot_kernels.py
	$(PYTHON) plot_pressure.py
	$(PYTHON) plot_routing.py
	$(PYTHON) plot_choice.py
	$(PYTHON) plot_windows.py
