IMAGE ?= yubi-voice-audit:1.0.0

.PHONY: run build test docker-test run-local clean

# ONE COMMAND: builds the container and runs the whole evaluation end to end (< 3 minutes).
# Reports land in ./out (report.md, report.html, report.json).
run: build
	docker run --rm -v "$(CURDIR)/out:/app/out" $(IMAGE)

build:
	docker build -t $(IMAGE) .

test: build
	docker run --rm $(IMAGE) python -m pytest

# Without Docker (Python 3.12, standard library only for the run itself):
run-local:
	PYTHONPATH=src python3 -m voiceaudit run --out out

clean:
	rm -rf out .pytest_cache
