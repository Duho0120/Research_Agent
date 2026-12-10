#!/bin/sh
set -eu

STORAGE_DIR="${RESEARCH_AGENT_STORAGE_DIR:-/mnt/research-agent}"
export RESEARCH_AGENT_DATA_ROOT="${RESEARCH_AGENT_DATA_ROOT:-$STORAGE_DIR}"

if [ "${RESEARCH_AGENT_DEPLOYMENT_MODE:-}" = "aws" ] && [ "${RESEARCH_AGENT_WORKER_MODE:-0}" != "1" ]; then
  : "${RESEARCH_AGENT_ADMIN_NAME:?RESEARCH_AGENT_ADMIN_NAME must come from an AWS secret}"
  : "${RESEARCH_AGENT_ADMIN_PASSWORD:?RESEARCH_AGENT_ADMIN_PASSWORD must come from an AWS secret}"
  export RESEARCH_AGENT_AUTH_ENABLED=1
  export RESEARCH_AGENT_AUTH_DB="${RESEARCH_AGENT_AUTH_DB:-$STORAGE_DIR/auth.sqlite3}"
  export RESEARCH_AGENT_COOKIE_SECURE=1
elif [ "${RESEARCH_AGENT_DEPLOYMENT_MODE:-}" = "aws" ]; then
  # Workers run only the fixed execution contract; they never serve login routes.
  # Keep web-only administrator secrets out of their task definition.
  export RESEARCH_AGENT_AUTH_ENABLED=0
fi

mkdir -p "$STORAGE_DIR/demo_workspaces" \
  "$STORAGE_DIR/competitions" \
  "$STORAGE_DIR/experiments" \
  "$STORAGE_DIR/memory" \
  "$STORAGE_DIR/submissions" \
  "$STORAGE_DIR/jobs" \
  "$STORAGE_DIR/runs" \
  "$STORAGE_DIR/runtime"

link_runtime_dir() {
  name="$1"
  target="$STORAGE_DIR/$name"
  link="/app/$name"
  if [ -L "$link" ]; then
    return
  fi
  if [ -e "$link" ]; then
    backup="/app/${name}.image"
    if [ ! -e "$backup" ]; then
      mv "$link" "$backup"
    else
      rm -rf "$link"
    fi
  fi
  ln -s "$target" "$link"
}

link_runtime_dir demo_workspaces
link_runtime_dir competitions
link_runtime_dir experiments
link_runtime_dir memory
link_runtime_dir submissions
link_runtime_dir jobs
link_runtime_dir runs

# Same reasoning as the directories above, for the two files research_agent
# writes at its own project_root(): a user who sets keys through the web
# UI's /settings screen (local_credentials.py) instead of .env, or asks a
# question through the Q&A button (qa_bot.py), would otherwise lose both on
# every container recreation -- /app itself is not the mounted volume.
link_runtime_file() {
  name="$1"
  target="$STORAGE_DIR/$name"
  link="/app/$name"
  if [ -L "$link" ]; then
    return
  fi
  if [ -e "$link" ]; then
    mv "$link" "$target"
  fi
  ln -s "$target" "$link"
}

link_runtime_file credentials.json
link_runtime_file qa_questions.json

if [ "${RESEARCH_AGENT_LOAD_DEMO_SEED:-1}" != "0" ] && [ -d "/app/demo_seed" ]; then
  python -B /app/scripts/initialize_demo_seed.py \
    --seed-root /app/demo_seed \
    --storage-dir "$STORAGE_DIR"
fi

exec python -B /app/scripts/run_with_credentials.py "$@"
