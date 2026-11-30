# ADR 0003: Models as native llama-server processes, inputs pinned by manifest

Status: accepted, 2026-12-01

## Context

The system needs three models at the same time: an embedding model, a reranker and an
answer model. The machine is a 16 GB Apple silicon laptop that also runs Docker. Two
things had to be decided: how the models are served, and how a second person gets the
same models and the same documents.

- **In containers or native.** Docker on macOS runs a Linux virtual machine. It has no
  access to Metal, so models in containers run on the CPU, and the virtual machine's
  memory is taken from the same 16 GB.
- **One server or three.** One process could load several models. llama-server takes
  one model per process, with different flags for each role (`--embedding`,
  `--rerank`, a chat template).
- **Reproducible inputs.** Model files can be replaced upstream under the same name. The
  two AWS guides are rebuilt daily under the same URL.

## Decision

The three models run as native `llama-server` processes on Metal. PostgreSQL is the only
container. A small supervisor (`src/ragbench/supervisor.py`, `make models-up` and
`make models-down`) starts each server on a loopback port, writes its pid and log to
`.run/`, and returns only when `/health` answers. The flags were read from
`llama-server --help` and each endpoint was tried before it was used.

Memory is set deliberately:

- The two encoders get a context and batch size of 2,048 tokens. An encoder must see a
  whole input in one physical batch, and chunks are capped at 1,024 tokens.
- The reranker gets a 4,096-token context: the question plus one excerpt.
- The answer model gets 8,192 tokens, and the pipeline keeps the excerpts in the prompt
  under a token budget so that the instructions, the question and the answer fit.
- Each server has one slot. Requests queue. That is the right trade on one laptop.
- The database container is limited to 2 GB.

Inputs are pinned by two committed manifests:

- `manifests/models.json` gives each GGUF file a URL that contains the Hugging Face
  revision hash, its size and its SHA-256. `make models` refuses a file whose hash
  differs.
- `manifests/corpus.json` records the SHA-256, size, page count and download date of the
  PDF snapshot that every number in `results/` was measured on. `make corpus` warns when
  today's file differs and carries on, because a different file is the normal case on
  any other day.

Models and PDFs are never committed.

## Consequences

- The models use the GPU. The measured throughput is in the README.
- The repository runs on a machine that has llama.cpp installed and does not install it.
  On Linux the same commands work with a CPU or CUDA build of llama-server; the latency
  numbers would be different.
- A model server that dies is not restarted. `make status` shows it and `make models-up`
  starts what is missing.
- Results cannot be reproduced exactly from a later download of the PDFs. The evaluation
  then skips the questions whose evidence quote has changed and reports the count. The
  code, the method and the question set carry over; the digits belong to the snapshot.
- The answer model's weights are under the Qwen Research License. They are downloaded by
  the person who runs `make models` and are not redistributed here.
