#!/usr/bin/env bash
# navi10/start.sh MODEL.gguf - extracts the Tekken v15 tokenizer (once) and starts Strata's
# OpenAI-/Anthropic-compatible server on http://127.0.0.1:8093 using build-navi10/strata-nemochonk.
# Env: EXE (build-navi10/strata-nemochonk)  PORT (8093)  HOST (127.0.0.1)  CTX (262144)  PYTHON (python3)
set -euo pipefail
[ $# -ge 1 ] || { echo "Usage: $0 /path/to/model.gguf"; exit 1; }

H=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$H/.." && pwd)
MODEL=$(realpath "$1")
[ -f "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }

EXE=${EXE:-$ROOT/build-navi10/strata-nemochonk}
[ -x "$EXE" ] || { echo "no program at $EXE: run navi10/build.sh first"; exit 1; }

PYTHON=${PYTHON:-}
if [ -z "$PYTHON" ]; then
    for p in "$ROOT/terminal/.venv/bin/python" "$HOME/Strata/terminal/.venv/bin/python" "$(command -v python3)"; do
        [ -n "$p" ] && [ -x "$p" ] && { PYTHON="$p"; break; }
    done
fi

# Add TheRock venv ROCm libraries to LD_LIBRARY_PATH when present.
for venv in "${STRATA_VENV:-}" "$ROOT/terminal/.venv" "$HOME/Strata/terminal/.venv"; do
    [ -n "$venv" ] && [ -d "$venv/lib" ] || continue
    sp=$(find "$venv/lib" -maxdepth 2 -type d -name "site-packages" 2>/dev/null | head -n 1 || true)
    [ -n "$sp" ] || continue
    for d in "$sp/_rocm_sdk_core/lib" "$sp/_rocm_sdk_devel/lib" "$sp/_rocm_sdk_libraries_gfx101X_dgpu/lib"; do
        [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
    done
done

DATA="$H/.data"
TOK="$DATA/tokenizer"
RUN="$DATA/run.json"
mkdir -p "$DATA"

if [ ! -f "$TOK/tokenizer.json" ]; then
    echo "extracting tokenizer from $(basename "$MODEL") ..."
    "$PYTHON" -X utf8 -I -B "$ROOT/rtx/tokenizer_from_gguf.py" "$MODEL" "$TOK"
fi

PORT=${PORT:-8093}
HOST=${HOST:-127.0.0.1}
CTX=${CTX:-262144}

"$PYTHON" - "$H/config.json" "$RUN" "$EXE" "$MODEL" "$TOK" "$ROOT/rtx/experts.profile" "$HOST" "$PORT" "$CTX" <<'PYEOF'
import json, pathlib, re, sys

cfg_p, out_p, exe, model, tok, prof, host, port, ctx = sys.argv[1:10]
cfg = json.loads(pathlib.Path(cfg_p).read_text(encoding="utf-8"))
env = {"NCX_PROFILE": prof}
env.update({k: str(v) for k, v in cfg.get("engine_env", {}).items()})
opts = list(cfg.get("engine_args", []))
run = {
    "arch": "nemochonk", "family": "nemochonk", "backend": "hip",
    "exe": exe, "cwd": str(pathlib.Path(exe).parent),
    "model": model, "tokenizer": tok,
    "host": host, "port": int(port), "ctx": int(ctx),
    "max_tokens": cfg.get("max_tokens", 64000),
    "env": env,
    "args": ["--model", model, "--ctx", str(ctx), "--max-ctx", str(ctx)],
}
for k, v in cfg.get("server", {}).items():
    run[k] = v
if cfg.get("reasoning_effort"):
    run["reasoning_effort"] = cfg["reasoning_effort"]
if re.match(r"^NemoChonk.*GSQ-RCO", pathlib.Path(model).name):
    run["user_args"] = opts + ["--ram-gib", "-1", "--vram-gib", "0"]
else:
    run["args"].extend(opts)
pathlib.Path(out_p).write_text(json.dumps(run, indent=2) + "\n", encoding="utf-8")
PYEOF

echo "starting server on http://$HOST:$PORT (ctx=$CTX) ..."
exec "$PYTHON" -X utf8 -I -B "$ROOT/terminal/serve/server.py" \
    --engine strata --config "$RUN" --host "$HOST" --port "$PORT" --no-api-key --offline
