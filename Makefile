PYTHON ?= python3

.PHONY: setup-check demo sample

setup-check:
	$(PYTHON) test_setup.py

demo:
	$(PYTHON) encodec_experiment.py --create-test --output reconstructed_test.wav

sample:
	$(PYTHON) encodec_experiment.py --input NH529.wav --output reconstructed_nh529.wav
