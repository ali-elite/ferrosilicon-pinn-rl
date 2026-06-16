# One-command reproduction of the FeSi-75 PINN + Observational-RL study.
# Everything runs on CPU in a few minutes.

PY ?= python3

.PHONY: all reproduce install data furnace pinn rl test clean

all: reproduce

install:
	$(PY) -m pip install -r requirements.txt

# Full pipeline: data -> furnace regime figure -> PINN -> RL.
reproduce: data furnace pinn rl
	@echo ""
	@echo "Done. Figures in results/figures/, metrics in results/metrics/."

data:
	$(PY) scripts/generate_data.py

furnace:
	$(PY) scripts/calibrate.py

pinn:
	$(PY) scripts/train_pinn.py

rl:
	$(PY) scripts/train_rl.py

test:
	$(PY) -m pytest -q

clean:
	rm -rf data/*.npz results/figures/*.png results/metrics/*.json
	find . -name "__pycache__" -type d -prune -exec rm -rf {} +
