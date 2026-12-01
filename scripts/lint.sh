#!/usr/bin/env bash
# One command for every check CI runs; format first so the later checks see final code.
set -euo pipefail
uv run ruff format .
uv run ruff check .
uv run flake8
uv run pyright
