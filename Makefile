.PHONY: help setup test demo-visual demo-grpo demo-flywheel clean

PYTHON ?= python3

help: ## Show available commands
	@grep -E '^[a-zA-Z0-9_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

setup: ## Install core CPU test and demo dependencies
	$(PYTHON) -m pip install -r requirements.txt

test: ## Run CPU correctness test suite
	OMP_NUM_THREADS=1 $(PYTHON) -m pytest tests -q

demo-visual: ## Run synthetic visual pretraining integration demo
	$(PYTHON) -m scripts.run_visual_pretrain_demo

demo-grpo: ## Run synthetic GRPO post-training demo
	$(PYTHON) -m scripts.run_grpo_demo

demo-flywheel: ## Run end-to-end learning-signal data flywheel demo
	$(PYTHON) -m scripts.run_flywheel_demo

clean: ## Remove temporary caches
	rm -rf .pytest_cache
