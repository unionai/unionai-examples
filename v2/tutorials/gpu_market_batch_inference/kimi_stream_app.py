# /// script
# requires-python = ">=3.12"
# dependencies = [
#    "flyte>=2.13.2",
#    "kubernetes",
# ]
# ///

"""Serve Kimi K3 with weights loaded by flyteplugins-vllm's streaming loader.

The same app as kimi_app.py, except for how the weights arrive. Instead of
copying them with s5cmd before vLLM starts, vLLM loads them through
`load_format="flyte-streaming"`. With `--node-cache-dir`, the plugin
downloads the checkpoint into that directory once, before vLLM starts, and
vLLM loads it from there with its own loader. Without it, every rank streams
the whole checkpoint.

Startup prints a timestamp at each step, so the log shows how long each took.
The node cache download keeps 256 reads of 16 MiB in flight by default;
`--chunk-size` and `--max-concurrency` override that.

The released flyteplugins-vllm is installed into vLLM's virtualenv.
`--node-cache-dir` needs flyte-sdk#1871; until that is released, build the
flyte and flyteplugins-vllm wheels from it (`make dist dist-plugins`) and put
them in `_wheels/` next to this file, and the image installs those instead.

    uv run kimi_stream_app.py --model <model path> --node-cache-dir /cache/weights \
        --extra-args "--max-num-batched-tokens 2048"

`--extra-args` goes to `vllm serve`, as in kimi_app.py. The cap above avoids
the image's crash under sustained load that the README describes.
"""

import argparse
import hashlib
import os
import shlex
from pathlib import Path

import flyte

from kimi_app import VLLM_BASE, kimi_app
from kimi_app import image as kimi_image

WHEELS = sorted((Path(__file__).parent / "_wheels").glob("*.whl"))
_base = kimi_image.clone(name="kimi-stream", extendable=True)
if WHEELS:
    _install = "/opt/wheels/*.whl"
    _base = _base.with_source_file(WHEELS, dst="/opt/wheels/")
else:
    _install = "flyteplugins-vllm"
image = _base.with_commands(
    [
        f"/opt/runtime-venv/bin/python -m pip install {_install}"
        f" || uv pip install --python /opt/runtime-venv/bin/python {_install}",
        "/opt/runtime-venv/bin/python -c 'import flyteplugins.vllm.model_streamer'",
    ]
)

# Arguments: model, cache dir, compile cache, node cache dir ("" for none),
# read size in bytes and concurrent reads ("" for the plugin's defaults), vllm args.
SERVE = r"""
set -euo pipefail
MODEL="$1"; CACHE="$2"; COMPILE_REMOTE="$3"; NODE_CACHE="$4"; CHUNK="$5"; CONCURRENCY="$6"; shift 6
ts() { echo "STARTUP $(date +%s) $*"; }
# Process 1 ignores SIGTERM unless it handles it, as in kimi_app.py. Until vLLM
# starts, stop the running step and exit; long steps run in the background with
# wait, because bash only runs a trap once the foreground command returns.
trap 'kill -TERM $(jobs -p) 2>/dev/null; exit 143' TERM INT
ts container-start
# The cluster's object store credentials and endpoint when it sets them, and
# the default AWS credential chain otherwise.
if [ -n "${FLYTE_AWS_ACCESS_KEY_ID:-}" ]; then
  export AWS_ACCESS_KEY_ID="$FLYTE_AWS_ACCESS_KEY_ID" AWS_SECRET_ACCESS_KEY="${FLYTE_AWS_SECRET_ACCESS_KEY:-}"
fi
if [ -n "${FLYTE_AWS_ENDPOINT:-}" ]; then
  export AWS_REGION="${AWS_REGION:-auto}"
fi
S5="s5cmd ${FLYTE_AWS_ENDPOINT:+--endpoint-url $FLYTE_AWS_ENDPOINT} --numworkers 64 --log error"
COMPILE="$CACHE/compile"
mkdir -p "$COMPILE" "$CACHE/meta"
{ $S5 cp "${COMPILE_REMOTE%/}/*" "$COMPILE/" >/dev/null 2>&1 || true; } &
wait $!
ts compile-cache-ready
export HF_HUB_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_CACHE_ROOT="$COMPILE/vllm" TORCHINDUCTOR_CACHE_DIR="$COMPILE/inductor" TRITON_CACHE_DIR="$COMPILE/triton"
/opt/runtime-venv/bin/python - "$MODEL" "$CACHE/meta" "$NODE_CACHE" "$CHUNK" "$CONCURRENCY" > /tmp/engine_args.json <<'EOF' &
import asyncio, json, sys
from flyteplugins.vllm.model_streamer import engine_args
model, meta, node_cache, chunk, concurrency = sys.argv[1:6]
print(json.dumps(asyncio.run(engine_args(
    model, local_dir=meta, **({"node_cache_dir": node_cache} if node_cache else {}),
    chunk_size=int(chunk) if chunk else None, max_concurrency=int(concurrency) if concurrency else None,
))))
EOF
wait $!
ts metadata-ready
LOCAL_MODEL=$(/opt/runtime-venv/bin/python -c "import json; print(json.load(open('/tmp/engine_args.json'))['model'])")
FORMAT=$(/opt/runtime-venv/bin/python -c "import json; print(json.load(open('/tmp/engine_args.json'))['load_format'])")
EXTRA=$(/opt/runtime-venv/bin/python -c "import json; a = json.load(open('/tmp/engine_args.json')); print(json.dumps(a['model_loader_extra_config']) if 'model_loader_extra_config' in a else '')")
echo "ENGINE-ARGS model=$LOCAL_MODEL format=$FORMAT extra=$EXTRA"
(
  until /opt/runtime-venv/bin/python -c "import urllib.request; urllib.request.urlopen('http://localhost:$SERVE_PORT/health', timeout=5)" >/dev/null 2>&1; do sleep 10; done
  ts server-ready
  [ -n "$NODE_CACHE" ] && du -sh "$NODE_CACHE" | sed 's/^/NODE-CACHE /'
) &
ts vllm-exec
# exec replaces this shell, so vLLM itself receives SIGTERM from here on.
trap - TERM INT
# With a node cache, engine_args() has already downloaded the checkpoint and
# returns vLLM's own load format, with no loader config.
if [ -n "$EXTRA" ]; then set -- --model-loader-extra-config "$EXTRA" "$@"; fi
exec /opt/runtime-venv/bin/vllm serve "$LOCAL_MODEL" --load-format "$FORMAT" "$@"
"""

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Remote path of the prefetched model directory")
    parser.add_argument("--node-cache-dir", default="", help="Download once per node into this directory")
    parser.add_argument("--chunk-size", default="", help="Bytes per ranged read (default: the plugin's)")
    parser.add_argument("--max-concurrency", default="", help="Concurrent ranged reads (default: the plugin's)")
    parser.add_argument("--extra-args", default="", help="Extra flags for vllm serve")
    a = parser.parse_args()

    flyte.init_from_config()
    # The same compile cache key as kimi_app.py with the same flags.
    key = hashlib.sha256(f"{VLLM_BASE} {a.extra_args}".encode()).hexdigest()[:12]
    compile_remote = f"{a.model.rstrip('/')}-compile-cache/{key}"
    base = kimi_app(a.model, compile_remote, shlex.split(a.extra_args))
    # kimi_app's command is bash -c SERVE serve <model> <cache> <compile> <vllm args...>.
    _, _, _, name0, model, cache, compile_, *vllm_args = base.command
    # This app starts vLLM itself, so it has no watchdog to configure.
    env_vars = {k: v for k, v in (base.env_vars or {}).items() if k != "WATCHDOG"}
    app = base.clone_with(
        name=os.getenv("BATCH_APP_NAME", "kimi-k3-stream"),
        image=image,
        env_vars=env_vars,
        command=[
            "bash", "-c", SERVE, name0, model, cache, compile_,
            a.node_cache_dir, a.chunk_size, a.max_concurrency, *vllm_args,
        ],
    )
    print(flyte.serve(app).url)
