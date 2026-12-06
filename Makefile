LIMIT ?=
METHODS ?=
N ?= 20

.PHONY: data test run report review questions

BOE_ID ?= BOE-A-2015-11430

data:
	python -m ragbench.ingest.boe $(BOE_ID)

test:
	python -m pytest -q

run:
	python -m ragbench.run $(if $(LIMIT),--limit $(LIMIT)) $(if $(METHODS),--methods $(METHODS))

report:
	python -m ragbench.report

review:
	python -m ragbench.review

questions:
	python -m ragbench.make_questions --n $(N)
