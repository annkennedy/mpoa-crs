#!/usr/bin/env bash
# uv venv lives off-project because /media/storage lacks symlink support
export UV_PROJECT_ENVIRONMENT="$HOME/.venvs/zhang-mpoa-crs"
export UV_LINK_MODE=copy
exec uv run "$@"
