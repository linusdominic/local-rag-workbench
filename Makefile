# Everything runs on this machine. Only the teach-practice, teach and teach-eval targets call a
# hosted model (the teacher, Claude Opus 5.5) and need ANTHROPIC_API_KEY; no other target does.

SHELL := /bin/bash
.SHELLFLAGS := -euo pipefail -c
.DEFAULT_GOAL := help

# .env may leave ANTHROPIC_API_KEY empty; then the value from the environment of the command is kept.
ENV_ANTHROPIC_API_KEY := $(ANTHROPIC_API_KEY)
-include .env
ifeq ($(strip $(ANTHROPIC_API_KEY)),)
ANTHROPIC_API_KEY := $(ENV_ANTHROPIC_API_KEY)
endif
export ANTHROPIC_API_KEY

RAG_PG_PORT     ?= 45710
RAG_EMBED_PORT  ?= 45711
RAG_RERANK_PORT ?= 45712
RAG_CHAT_PORT   ?= 45713
RAG_API_PORT    ?= 45714
export RAG_PG_PORT RAG_EMBED_PORT RAG_RERANK_PORT RAG_CHAT_PORT RAG_API_PORT
# Progress lines appear as they happen, also when output is piped.
export PYTHONUNBUFFERED := 1

COMPOSE := docker compose
PY      := uv run python

.PHONY: help
help: ## List targets
	@grep -hE '^[a-zA-Z0-9_-]+:.*## ' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  %-14s %s\n", $$1, $$2}'

# --- one-time setup -----------------------------------------------------------------

.PHONY: setup models corpus
setup: ## Install the Python environment from uv.lock
	uv sync --frozen

models: ## Download the three GGUF files named in manifests/models.json and verify their SHA-256
	$(PY) -m ragbench.fetch models

corpus: ## Download the two AWS guides and compare them with the measured snapshot (warns if AWS has rebuilt them)
	$(PY) -m ragbench.fetch corpus

# --- the stack ----------------------------------------------------------------------

.PHONY: up stop down db-up models-up models-down status clean
up: db-up models-up ## Start PostgreSQL (Docker) and the three model servers (native llama-server), wait until healthy

db-up: ## Start PostgreSQL with pgvector on 127.0.0.1 (port 45710) and apply the migrations
	$(COMPOSE) up -d --wait db
	$(PY) -m ragbench.db migrate

models-up: ## Start the embedding, reranker and answer model servers; pid files and logs go to .run/
	$(PY) -m ragbench.supervisor up

models-down: ## Stop the three model servers
	$(PY) -m ragbench.supervisor down

status: ## Show what is running
	@$(PY) -m ragbench.supervisor status
	@$(COMPOSE) ps --format 'db: {{.State}} ({{.Status}})' db

stop: models-down ## Stop the model servers and the database container; the ingested data stays for the next `make up`
	$(COMPOSE) stop db

down: models-down ## Stop the model servers and remove the database container and its volume
	$(COMPOSE) down -v --remove-orphans

clean: models-down ## Remove run artefacts in .run/ (logs, pid files, the parse cache)
	rm -rf .run

# --- the work -----------------------------------------------------------------------

.PHONY: parse ingest serve ask tune eval eval-check screenshot screenshot-taught
parse: ## Parse the PDFs and print pages, characters and sections per document
	$(PY) -m ragbench.parse

ingest: ## Parse, chunk (both strategies), embed and store. Safe to re-run: it only does what is missing
	$(PY) -m ragbench.ingest

serve: ## Serve the API and the web page on http://127.0.0.1:45714
	uv run uvicorn ragbench.api:app --host 127.0.0.1 --port $(RAG_API_PORT)

ask: ## Ask one question on the command line: make ask Q="..."
	@$(PY) -m ragbench.cli "$(Q)"

tune: ## Choose chunk size, candidate counts, fusion constant and cut-offs on the DEV split; writes results/tuning.*
	$(PY) -m ragbench.tune

eval: ## Run the evaluation on the TEST split; writes results/eval.json and results/eval.md
	$(PY) -m ragbench.evaluate

eval-check: ## Re-run retrieval on the test split and check it is identical to results/eval.json (writes nothing)
	$(PY) -m ragbench.evaluate --retrieval-only --compare results/eval.json

screenshot: ## Save docs/screenshot.png from the running page, with the Google Chrome that is already installed
	uv run --with playwright python scripts/screenshot.py

screenshot-taught: ## Save docs/screenshot-taught.png: the base pipeline beside the latest taught playbook
	uv run --with playwright python scripts/screenshot.py light taught

# --- teaching the local model -----------------------------------------------------------

.PHONY: teach-baseline teach-practice teach teach-eval teach-report teach-rehearsal
teach-baseline: ## Record the base system on the TEST split before any teaching (skipped when it is recorded)
	@test -f results/teach/test_baseline.json || $(PY) -m ragbench.teach.testrun baseline

teach-practice: teach-baseline ## Have the teacher write the practice set teach/practice.yaml (skipped when it exists)
	@test -f teach/practice.yaml || $(PY) -m ragbench.teach.practice

teach: teach-practice ## Choose the retrieval settings again, then coach the answer model round by round; writes teach/playbooks/ and results/teach/
	$(PY) -m ragbench.teach.loop $(TEACH_ARGS)

teach-eval: ## Final run on the TEST split, ablations and grading; writes results/teach/report.json and report.md
	$(PY) -m ragbench.teach.evaluate $(TEACH_ARGS)

teach-report: ## Write results/teach/report.* again from the recorded runs (no model is called)
	$(PY) -m ragbench.teach.evaluate --report-only

teach-rehearsal: ## The whole teaching loop with the scripted teacher on a few questions, written under .run/ (no API call)
	rm -rf .run/teach-scripted
	$(PY) -m ragbench.teach.practice --teacher scripted --scale 0.1
	$(PY) -m ragbench.teach.loop --teacher scripted --limit 6 --rounds 2 --batch 6

# --- quality ------------------------------------------------------------------------

.PHONY: test lint typecheck fmt check check-db
test: ## Unit tests (no Docker, no models)
	uv run pytest

lint: ## ruff (lint and format check) and mypy
	uv run ruff check .
	uv run ruff format --check .
	uv run mypy

typecheck: ## mypy only (also part of lint)
	uv run mypy

fmt: ## Format and fix what ruff can fix
	uv run ruff format .
	uv run ruff check --fix .

check: lint test ## Everything that needs no running stack

check-db: ## Database tests against the PostgreSQL container, with stand-in models
	$(COMPOSE) up -d --wait db
	uv run pytest tests/db -m db
