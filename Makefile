.PHONY: install test prepay credit report dashboard clean

install:
	pip install -r requirements.txt

test:
	python -m pytest tests/ -q

prepay:
	python -m scripts.demo_prepay

credit:
	python -m scripts.demo_credit

report:
	python -m scripts.build_report

dashboard:
	streamlit run app.py

clean:
	rm -rf outputs/*.png outputs/*.html data_files/cache/* __pycache__ \
	       src/**/__pycache__ tests/__pycache__ .pytest_cache
