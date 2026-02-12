.PHONY: build shell train train-noviz eval optuna up down viz viz-2d

IMAGE ?= pinn-sat-unsat-flow
WORKDIR ?= /usr/src/app

CONFIG ?= configs/validation_1d.yaml
OPTUNA_CONFIG ?= optuna/optuna_weights.yaml
BASE_CONFIG ?= $(CONFIG)
MODEL ?=
DATA ?=
OUTPUT ?=
EPOCHS ?=
SEED ?=
ARGS ?=

define DOCKER_RUN
docker run --rm \
	-v $(shell pwd):$(WORKDIR) \
	-w $(WORKDIR) \
	-e PYTHONPATH=$(WORKDIR) \
	$(IMAGE)
endef

define DOCKER_RUN_TTY
docker run --rm -it \
	-v $(shell pwd):$(WORKDIR) \
	-w $(WORKDIR) \
	-e PYTHONPATH=$(WORKDIR) \
	$(IMAGE)
endef

build:
	docker build -t $(IMAGE) .

shell:
	$(DOCKER_RUN_TTY) bash

up:
	docker run -itd \
		--name $(IMAGE)-dev \
		-v $(shell pwd):$(WORKDIR) \
		-w $(WORKDIR) \
		-e PYTHONPATH=$(WORKDIR) \
		$(IMAGE) tail -f /dev/null

down:
	docker stop $(IMAGE)-dev 2>/dev/null || true
	docker rm $(IMAGE)-dev 2>/dev/null || true

train:
	$(DOCKER_RUN) python3 main.py --config $(CONFIG) \
	$(if $(DATA),--data $(DATA),) \
	$(if $(EPOCHS),--epochs $(EPOCHS),) \
	$(if $(SEED),--seed $(SEED),) \
	$(if $(OUTPUT),--output $(OUTPUT),) \
	$(ARGS)

train-noviz:
	$(DOCKER_RUN) python3 main.py --config $(CONFIG) --no-visualize \
	$(if $(DATA),--data $(DATA),) \
	$(if $(EPOCHS),--epochs $(EPOCHS),) \
	$(if $(SEED),--seed $(SEED),) \
	$(if $(OUTPUT),--output $(OUTPUT),) \
	$(ARGS)

eval:
	$(DOCKER_RUN) python3 main.py --config $(CONFIG) --evaluate-only \
	$(if $(DATA),--data $(DATA),) \
	$(if $(SEED),--seed $(SEED),) \
	$(if $(OUTPUT),--output $(OUTPUT),) \
	$(ARGS)

optuna:
	$(DOCKER_RUN) python3 optuna/optuna_weights.py --config $(OPTUNA_CONFIG) \
	$(if $(BASE_CONFIG),--base-config $(BASE_CONFIG),) \
	$(if $(EPOCHS),--epochs $(EPOCHS),) \
	$(if $(N_TRIALS),--n-trials $(N_TRIALS),) \
	$(if $(STUDY),--study-name $(STUDY),) \
	$(if $(METRIC),--metric $(METRIC),) \
	$(ARGS)

viz:
	$(DOCKER_RUN) python3 -m visualize.visualize --model $(MODEL) --data $(DATA) \
	$(ARGS)

viz-2d:
	$(DOCKER_RUN) python3 -m visualize.visualize_2d \
	$(if $(MODEL),--model $(MODEL),) \
	$(if $(DATA),--data $(DATA),) \
	$(if $(OUTPUT),--output $(OUTPUT),) \
	$(ARGS)
