# Qwen 4 35B-A3B on 1× Tenstorrent Blackhole p150a — Fresh-Directory Setup & Serving Guide

This step-by-step guide walks through setting up, building caches, verifying microbenchmarks, and launching the full **1-card OpenAI-compatible serving stack** from a completely fresh directory on a single **Tenstorrent Blackhole p150a** card:

- **DFlash2 (`M=8`) speculative decoding** — both exact greedy (`temperature <= 0.05`) and on-card Top-32 speculative rejection sampling (`temperature > 0.05`)
- **1024-token Shared Paged KV (`blk4_bf8`)** with **`PagedPrefixTree`** GDN/PLE checkpointing and tail-first LRU eviction that preserves shared prefixes across requests/streams
- **Phase-4 Turbo Prefill** (`PFL_QSA_TURBO`, `PFL_GDN_TURBO`, `PFL_MOE_FAST`, bucketed pre-trace warmup)
- **Zero C++ `tt-metal` rebuild required** — runs directly on the pinned container image's built-in `tt-metal` (`de59f8a`) with auto-compiled C host helpers (`libple_fast.so`, `libbfpmv.so`, `libsetr.so`, `pf_fast_c.so`)

Two 1-card serving precision profiles are supported out of the box (both use **`bf8` (`blk4_bf8`) KV cache** and **`bf8` QSA**):

| Profile (`Q4_QUANT`) | Weights Precision | Auto Paged KV (`MAX_CTX`) | DRAM / Card | Prefill Chunk | Accuracy Gates & Best For |
|---|---|---:|---:|---:|---|
| **`bf4`** (**Recommended 1-Card Default**) | MoE `bf4_bf4` + dense `bf4` (`LoFi`), **QSA & KV `bf8`** | **`360,448+`** (`352+ × 1024t` pages) | `~30.66 / 34.08 GB` | `8192` | GSM-60 **59/60**, `8k→64k` NIAH **4/4**; ~5.5× more paged KV + fastest 1-card speed |
| **`bf4_bf8`** (Lossless Native) | MoE gate/up `bf4`, MoE down `bf8`, dense GDN/PLE `bf8` (`HiFi2`), **QSA & KV `bf8`** | **`65,536`** (`64 × 1024t` pages) | `32.61 / 34.08 GB` | `4096` | GSM-60 **58/60**, `8k→64k` NIAH **4/4**; zero target weight requantization |

---

## Prerequisites (Host)

- **Hardware:** 1× Tenstorrent Blackhole p150a (`/dev/tenstorrent/0`), ≥ 64 GB host RAM recommended (19 GB used when `Q4_PLE_RAM_CACHE=1` pre-faults PLE shards; set `Q4_PLE_RAM_CACHE=0` on 32 GB hosts), ≥ 120 GB free SSD space (60 GB HF weights + ~30–40 GB converted weight & JIT caches).
- **Driver & Firmware:** `tt-kmd 2.11.0`, firmware `19.15.0`.
- **1G Hugepages enabled:** verify `/dev/hugepages-1G` exists on the host (`ls -la /dev/hugepages-1G`).
- **Container runtime:** `podman` or `docker` (commands below show `podman`; replace `podman` with `docker` and drop `--security-opt=label=disable` if using Docker without SELinux).

Check your card on the host before starting:

```bash
ls -la /dev/tenstorrent/0 /dev/hugepages-1G
tt-smi -ls
```

---

## Step 1 — Clone the Repository & Prepare Fresh Working Directories

Create a fresh directory, clone the repo, and assemble the working tree (`/w`) by copying `port/` and overlaying `ctx-ladder-and-server/` on top of it:

```bash
mkdir -p ~/qwen4-1card/{w,out,models}
cd ~/qwen4-1card

git clone https://github.com/exit-the-moat/tenstorrent.git
cp -r tenstorrent/qwen4-35b-p150x1-4/port/. w/
cp -rf tenstorrent/qwen4-35b-p150x1-4/ctx-ladder-and-server/. w/
```

---

## Step 2 — Download the Model Weights (Skip If Already on Disk)

Download the unmodified Hugging Face checkpoints for **Qwen 4 35B-A3B (FP8)** and the **DFlash2** speculative drafter:

```bash
pip install -U "huggingface_hub[cli]"

huggingface-cli download Qwen/Qwen4-35B-A3B-FP8 \
  --local-dir ~/qwen4-1card/models/Qwen4-35B-A3B-FP8

huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 \
  --local-dir ~/qwen4-1card/models/Qwen4-35B-A3B-DFlash2
```

Verify both directories contain the expected files:

```bash
ls -la ~/qwen4-1card/models/Qwen4-35B-A3B-FP8/config.json \
       ~/qwen4-1card/models/Qwen4-35B-A3B-FP8/tokenizer-compat/tokenizer.json \
       ~/qwen4-1card/models/Qwen4-35B-A3B-DFlash2/model.safetensors
```

*(If you already have the weights elsewhere on your machine, just point the two `-v ...:/models/...:ro` mounts in Step 3 to your existing directories.)*

---

## Step 3 — Launch the Pinned Single-Card Container

Start the pinned Tenstorrent container connected to **only Card 0** (`/dev/tenstorrent/0`).

```bash
IMG="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release-ubuntu-22.04-amd64:0.20.0-de59f8a-03fa3af"

podman run -it --rm --name qwen4-1card \
  --user root \
  --network host \
  --ipc host \
  --ulimit memlock=-1:-1 \
  --security-opt=label=disable \
  --device /dev/tenstorrent/0:/dev/tenstorrent/0 \
  -v /dev/hugepages-1G:/dev/hugepages-1G \
  -v ~/qwen4-1card/w:/w \
  -v ~/qwen4-1card/out:/out \
  -v ~/qwen4-1card/models/Qwen4-35B-A3B-FP8:/models/qwen4:ro \
  -v ~/qwen4-1card/models/Qwen4-35B-A3B-DFlash2:/models/df2:ro \
  -w /w \
  --entrypoint bash \
  "$IMG"
```

> **Why these flags matter:**
> - `--device /dev/tenstorrent/0:/dev/tenstorrent/0` exposes only your single p150a card.
> - `-v /dev/hugepages-1G:/dev/hugepages-1G` and `--ulimit memlock=-1:-1` are required by `tt-metal` UMD for DMA buffers.
> - `--security-opt=label=disable` prevents SELinux permission denials on mounted directories on Fedora/RHEL hosts.
> - `-v ~/qwen4-1card/out:/out` persists converted weight caches and compiled kernel caches across restarts so you only pay the ~10-minute first-time weight conversion once.

---

## Step 4 — Configure the Container Environment & Run Quick Sanity Tests

Run these commands **inside the container**.

> **Important:** The container image's default `PATH` points to `/opt/venv` (which does **not** have `torch`, `ttnn`, or `tokenizers`), and its default environment sets `ARCH_NAME=wormhole_b0` and `WH_ARCH_YAML=...`. Always activate `/home/container_app_user/tt-metal/python_env/bin/activate` and `unset WH_ARCH_YAML LD_LIBRARY_PATH` first.

```bash
source /home/container_app_user/tt-metal/python_env/bin/activate
unset WH_ARCH_YAML LD_LIBRARY_PATH

export TT_METAL_HOME=/home/container_app_user/tt-metal
export PYTHONPATH=/w:/home/container_app_user/tt-metal:/home/container_app_user/tt-metal/ttnn
export ARCH_NAME=blackhole
export TT_VISIBLE_DEVICES=0
export FLASH_ND=1
export FLASH_MODEL=/models/qwen4
export DF2_CKPT=/models/df2/model.safetensors
export Q4_CACHE_DIR=/out
export TT_METAL_CACHE=/out/ttjit_1c
export TT_LOGGER_LEVEL=Error
export OMP_NUM_THREADS=2
export OMP_WAIT_POLICY=PASSIVE
```

### 4a. Verify 1-card device visibility (~2 seconds)

```bash
python3 -c "import ttnn; print('visible devices:', ttnn.get_num_devices())"
# Expected: visible devices: 1
```

### 4b. Verify CPU paged prefix-tree unit tests (~1 second, no card required)

```bash
python3 /w/test_prefix_tree_kv.py
# Expected: ALL PREFIX TREE TESTS PASSED
```

### 4c. Verify Blackhole silicon microbenchmarks (~30–60 seconds)

```bash
python3 /w/test_pc_dram_mm.py
python3 /w/test_fast_rmsn.py
python3 /w/test_mega_persistent_40l.py
```

Expected highlights:
- `test_pc_dram_mm.py`: `Direct16c bf8 40L gdn_in_1c` ~**500 GB/s**, `PCC >= 0.99996`
- `test_fast_rmsn.py`: `PCC >= 0.99997`
- `test_mega_persistent_40l.py`: `gdn_in` / `gdn_out` `PCC >= 0.99996`

---

## Step 5 — Launch the 1-Card OpenAI HTTP/SSE Server (DFlash2 + Paged KV + Phase-4 Prefill)

The C helpers (`libple_fast.so`, `pf_fast_c.so`, etc.) auto-compile automatically on first import — no manual build step is needed.

> **Why is the script named `serve_openai_tp2.py`?** It is a legacy filename kept for backwards compatibility from our initial 2-card server. It is now the **unified 1-, 2-, and 4-card server**: with `FLASH_ND=1` and `TT_VISIBLE_DEVICES=0`, it runs pure single-card mode (`ND=1`, zero TP2/Ethernet links).

### Option A — Pure `bf4` Turbo + `bf8` Paged KV (Recommended 1-Card Default)

```bash
Q4_QUANT=bf4 \
SERVE_HOST=0.0.0.0 \
SERVE_PORT=8089 \
SERVE_MAX_CTX=auto \
Q4_PAGED_LONG=1 \
Q4_PREFIX_CACHE=1 \
python3 -u /w/serve_openai_tp2.py
```

- **Paged KV availability (Option A):** **`360,448+` tokens total (`352+ × 1024`-token shared `bf8` KV pages, `~4.0 GB` KV DRAM, `~30.66 / 34.08 GB` total card DRAM)** with `4.5+ GB` headroom, full `8,192`-token Phase-4 prefill chunks (`PFL_HC_1PASS=1`), and 1× shared prefix storage with tail-first LRU tree eviction. To allocate more KV (e.g. `~450k–512k` by lowering reserved headroom from `4.5 GB` to `2.5–3.0 GB` or setting a fixed multiple of `8192`), pass `SERVE_DRAM_HEADROOM_GB=3.0` / `SERVE_MAX_CTX=<tokens>` or edit [`ctx-ladder-and-server/serve_openai_tp2.py#L353-L355`](ctx-ladder-and-server/serve_openai_tp2.py#L353-L355) (auto-sizing logic in [`ctx-ladder-and-server/flash_tp.py#L750-L778`](ctx-ladder-and-server/flash_tp.py#L750-L778)).
- **Quality & precision:** Keeps **QSA & KV cache in `bfloat8_b` (`blk4_bf8`)** while quantizing MoE & dense projections to `bfloat4_b` (`LoFi`). Passed **59/60 (98.3%) GSM-60**, **12/12 GSM-12**, **4/4 `8k→64k` NIAH**, and **20/20 1-card 8k NIAH**.
- **First run:** Converts all 40 layers from `/models/qwen4` into `/out/bf4bf8_uni_bf4_bf4/` + `/out/ttcache_tp_nd1/` (~22 GB on disk) and JIT-compiles the Tensix kernels (**~12–15 minutes total** from an empty `/out` — progress prints every 8 layers `[bf4bf8] L00 ... L39`, this is normal and not a hang).
- **Warm restarts:** Reloads directly from `/out` (**~2–4 minutes** including pre-trace prefill warmup & startup self-test).
- **Expected ready banner:**
  ```text
  [q4-serve] Self-test OK | df2_greedy='...' | df2_sample='...'
  [q4-serve] READY in ...s | ND=1 quant=bf4 | DRAM=~30.66/34.08 GiB/card | MAX_CTX=360448 | Listening on 0.0.0.0:8089
  ```

### Option B — Lossless Native `bf4_bf8` + `bf8` Paged KV (Zero Target Weight Requantization)

```bash
Q4_QUANT=bf4_bf8 \
SERVE_HOST=0.0.0.0 \
SERVE_PORT=8089 \
SERVE_MAX_CTX=auto \
Q4_PAGED_LONG=1 \
Q4_PREFIX_CACHE=1 \
python3 -u /w/serve_openai_tp2.py
```

- **Paged KV availability (Option B):** **`65,536` tokens total (`64 × 1024`-token shared `bf8` KV pages, `0.76 GB` KV DRAM, `32.61 / 34.08 GB` total card DRAM)** because `bf8` MoE down + `bf8` dense weights take `28.32 GB` (`31.17 GB` incl. DFlash2) on a single card. Uses `4,096`-token prefill chunks automatically to preserve DRAM headroom.
- **First run / warm restart:** ~15 minutes cold from empty `/out` (~27 GB on disk in `/out/bf4bf8_uni_bf4_bf8/`), ~2–5 minutes warm.
- **Expected ready banner:** `ND=1 quant=bf4_bf8 | DRAM=32.61/34.08 GiB/card | MAX_CTX=65536 | Listening on 0.0.0.0:8089`.

*(Note: if your host has 32 GB RAM instead of 64+ GB, add `Q4_PLE_RAM_CACHE=0` to either command above.)*

---

## Step 6 — Verify the Running Server (Health, Greedy, Sampling, Streaming, Paged Prefix Cache & 4 Concurrent Streams)

Open a **second terminal** (on the host or via `podman exec -it qwen4-1card bash`) and run:

### 6a. Health & model list

```bash
curl -s http://127.0.0.1:8089/health | python3 -m json.tool
curl -s http://127.0.0.1:8089/v1/models | python3 -m json.tool
```

### 6b. Exact greedy DFlash2 (`temperature: 0.0`)

```bash
curl -s http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "What is 17 * 23? Show one brief line and end with #### <number>."}],
    "max_tokens": 64,
    "temperature": 0.0
  }' | python3 -m json.tool
```

### 6c. Creative speculative Top-32 sampling (`temperature: 0.7`)

```bash
curl -s http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Write a haiku about RISC-V cores on Blackhole silicon."}],
    "max_tokens": 64,
    "temperature": 0.7
  }' | python3 -m json.tool
```

### 6d. Streaming SSE (`stream: true`)

```bash
curl -N -s http://127.0.0.1:8089/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4-35b-a3b",
    "messages": [{"role": "user", "content": "Count from 1 to 10 separated by commas."}],
    "max_tokens": 48,
    "temperature": 0.0,
    "stream": true
  }'
```

### 6e. Verify 1024-token Shared Paged KV Prefix Cache + 4 Concurrent Streams

This quick Python test sends 4 concurrent requests sharing a ~1,500-token system prompt (followed by different questions) and verifies that all 4 return correct answers while reusing the shared `1024`-token physical KV page (`cached_tokens >= 1024`, `kv_page_hits >= 1`):

```bash
python3 - << 'EOF'
import concurrent.futures, json, urllib.request

SYS = "Reference manual:\n" + "\n".join(
    f"Section {i:03d}: Subsystem alpha-{i} operates at nominal cadence {100 + i} MHz with parity check {i*7 % 97}."
    for i in range(1, 90)
)
QUESTIONS = [
    ("What is 12 + 30? Reply with just the number.", "42"),
    ("What is 9 * 9? Reply with just the number.", "81"),
    ("What is 100 - 37? Reply with just the number.", "63"),
    ("What is 144 / 12? Reply with just the number.", "12"),
]

def ask(idx_q):
    idx, (q, expected) = idx_q
    body = json.dumps({
        "model": "qwen4-35b-a3b",
        "messages": [
            {"role": "system", "content": SYS},
            {"role": "user", "content": q},
        ],
        "max_tokens": 32,
        "temperature": 0.0,
    }).encode()
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        res = json.loads(r.read())
    txt = res["choices"][0]["message"]["content"].strip()
    t = res.get("timings", {})
    ok = expected in txt
    print(f"stream#{idx}: ok={ok} ans={txt!r} P={t.get('prompt_tokens')} cached={t.get('cached_tokens')} "
          f"pf={t.get('prefill_s')}s dec={t.get('decode_tok_s')} tok/s")
    assert ok, f"Expected {expected} in {txt!r}"
    return t

with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
    timings = list(ex.map(ask, enumerate(QUESTIONS)))

health = json.loads(urllib.request.urlopen("http://127.0.0.1:8089/health").read())
pc = health["prefix_cache"]
print("prefix_cache:", json.dumps(pc))
assert pc["kv_page_hits"] >= 1, f"Expected shared KV page hits, got {pc}"
print("ALL 4 CONCURRENT STREAMS + PAGED PREFIX CACHE PASSED!")
EOF
```

---

## Troubleshooting

- **`ModuleNotFoundError: No module named 'torch'`:** You are using `/opt/venv/bin/python` instead of `/home/container_app_user/tt-metal/python_env/bin/python`. Run `source /home/container_app_user/tt-metal/python_env/bin/activate`.
- **Card / architecture mismatch error on startup:** Make sure you ran `unset WH_ARCH_YAML LD_LIBRARY_PATH` and `export ARCH_NAME=blackhole`.
- **`Permission denied` accessing `/w`, `/out`, or `/models` on Fedora/RHEL:** Ensure `--security-opt=label=disable` is passed to `podman run`.
- **Card needs a clean reset after an interrupted run:** On the host (outside the container), run `tt-smi -r 0` and wait 5 seconds before restarting the container.
- **First boot looks paused for ~10 minutes:** Converting all 40 layers from FP8 safetensors to Blackhole `bf4`/`bf8` tiled binary caches in `/out` takes ~10–12 minutes on the very first run. Watch for `[bf4bf8] L00 ... L39` lines in the terminal; subsequent starts reuse `/out` automatically.
