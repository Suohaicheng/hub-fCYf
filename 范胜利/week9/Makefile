PYTHON ?= python3

.PHONY: install test run web eval clean

install:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m unittest discover -s tests -v

run:
	$(PYTHON) -m agent -i

web:
	$(PYTHON) -m agent.web --port 8765

eval:
	$(PYTHON) scripts/evaluate.py --limit 200 --gen 30

clean:
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
	find . -type f -name '*.pyc' -delete
