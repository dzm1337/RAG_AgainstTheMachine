MAX_CHUNK_SIZE ?= 2000
DATASET        ?= docs
K              ?= 10
ARGS           ?= search "How do I serve a LoRA adapter with the OpenAI server?" --k 5

SCOPE        = UnansweredQuestions
QUESTIONS    = data/datasets/$(SCOPE)/dataset_$(DATASET)_public.json
GROUND_TRUTH = data/datasets/AnsweredQuestions/dataset_$(DATASET)_public.json
SEARCH_DIR   = data/output/search_results/$(DATASET)
ANSWER_DIR   = data/output/search_results_and_answer/$(DATASET)

MYPY_FLAGS = --warn-return-any --warn-unused-ignores --ignore-missing-imports \
             --disallow-untyped-defs --check-untyped-defs

.PHONY: install run debug clean lint lint-strict \
        index search-dataset evaluate answer-dataset pipeline evaluate-all

install:
	uv sync

run:
	uv run python -m src $(ARGS)

debug:
	uv run python -m pdb -m src $(ARGS)

clean:
	find . -path ./.venv -prune -o -type d -name __pycache__ -exec rm -rf {} +
	rm -rf .mypy_cache .pytest_cache .ruff_cache

lint:
	uv run flake8 .
	uv run mypy . $(MYPY_FLAGS)

lint-strict:
	uv run flake8 .
	uv run mypy . --strict

index:
	uv run python -m src index --max_chunk_size $(MAX_CHUNK_SIZE)

search-dataset:
	uv run python -m src search_dataset \
		--dataset_path $(QUESTIONS) \
		--k $(K) \
		--save_directory $(SEARCH_DIR)

evaluate:
	uv run python -m src evaluate \
		--student_search_results_path $(SEARCH_DIR)/dataset_$(DATASET)_public.json \
		--dataset_path $(GROUND_TRUTH)

answer-dataset:
	uv run python -m src answer_dataset \
		--student_search_results_path $(SEARCH_DIR)/dataset_$(DATASET)_public.json \
		--save_directory $(ANSWER_DIR)

pipeline: index search-dataset evaluate

evaluate-all:
	$(MAKE) search-dataset evaluate DATASET=docs
	$(MAKE) search-dataset evaluate DATASET=code
