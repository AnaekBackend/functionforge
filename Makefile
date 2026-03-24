.PHONY: train eval eval-base predict sweep

# Default config file
CONFIG ?= configs/default.yaml

train:
	python train.py --config $(CONFIG)

eval:
	python eval.py --config $(CONFIG)

eval-base:
	python eval.py --config $(CONFIG) --base

predict:
	python predict.py "$(QUERY)"

sweep:
	python autotune.py --config $(CONFIG)
