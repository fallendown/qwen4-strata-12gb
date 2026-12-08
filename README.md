# Qwen4-35B-A3B on a 12 GB GPU with Strata (262K context)

How to run **Qwen4-35B-A3B** (UD-Q4_K_M) with the full **262,144-token context** at about **111–121 tokens/s** on a 12 GB
RTX 4070 SUPER. It uses the [Strata](https://github.com/Niko1221/Strata) engine from
[PR #7774](https://github.com/Niko1221/Strata/pull/7774), which isn't merged into main yet.

The upstream guide (PR #7802) was written for a 24 GB RTX 3090 with 96 GB of RAM. This repo shows the changes that
make it fit a 12 GB card with 64 GB of RAM. It also includes a start/stop script, a status icon for the Omarchy bar,
setup for the [pi](https://pi.dev) coding agent, and a long-context retrieval test.

> Nothing here is model weights or Strata code. You download those yourself; this repo holds only the configs and
> scripts around them.

## Tested on

| | |
|---|---|
| GPU | NVIDIA RTX 4070 SUPER, 12 GB (sm_89), driver 615.78 |
| CPU / RAM | Ryzen 7 7700, 64 GB DDR5 (61 GiB usable) |
| OS | Arch Linux (Omarchy), CUDA 13.4 in `/opt/cuda` |
| Strata | PR #7774 at `ac85058cad203cbd5aa2ea726fe2156a162eb0ef` |
| Disk | about 75 GB: 38 GB of downloads plus 37 GB of converted files |

> **Update 2026-12-08: Qwen released new MTP heads.** On 2026-12-07 Qwen retrained the multi-token prediction
> heads of Qwen4-35B-A3B, and Unsloth replaced the files in `MTP/` (same names and sizes, new contents). Answers
> don't change, only how often the heads guess right. If you downloaded `mtp-Qwen4-35B-A3B-Q8_0.gguf` before
> 2026-12-07, download it again and re-run the MTP line of [step 5](#5-convert). The numbers below are still from
> the old heads; I haven't re-measured the 4070 SUPER. On an RX 7900 XTX the new heads gave +10–14% decode
> ([results](#rx-7900-xtx-new-mtp-heads-2026-12-08)).

## Results

All rows from Strata's `tools/strata_bench.py --runs 2` (medians), with the MTP heads from before 2026-12-07:

| Config | Context | Chat decode | Agent decode | 4K / 16K prefill | Draft acceptance |
|---|---|---|---|---|---|
| **MTP + `--spec-min-p 0.5`, 262K** (recommended) | 262,144 | **111.2 tok/s** | **121.4 tok/s** | 3,828 / 3,941 tok/s | 69.2% |
| No MTP, 262K | 262,144 | 96.8 tok/s | 97.3 tok/s | 3,915 / 4,048 tok/s | — |
| No MTP, 128K | 131,072 | 92.9 tok/s | | ~3,900 tok/s | — |
| No MTP, 32K | 32,768 | 96.7 tok/s | | ~3,980 / 4,060 tok/s | — |
| MTP **without** `--spec-min-p`, 32K | 32,768 | 69.0 tok/s | 74.6 tok/s | 3,613 / 3,714 tok/s | 19.5% |

**MTP (multi-token prediction) needs `--spec-min-p 0.5` on 12 GB.** Without it, the draft layer keeps guessing past
the point where it's confident, only about 1 in 5 drafts is accepted, and decode drops 30% below no-MTP. With it,
acceptance rises to 69% and decode beats no-MTP by +15% (chat) and +25% (agent turns), for a 2–3% cost in prefill.
The draft layer uses about 2 GB of VRAM. Thanks to the RTX 3060 report in the PR #7774 thread for pointing at this
flag. Context length barely changes speed because KV beyond the first 4,096 tokens streams from pinned RAM
(`--kv-resident 4096`).

**Long-context retrieval:** a single fact hidden in the middle of the prompt was found correctly at 119K tokens and
again at 248K tokens (`scripts/needle.py`).

**Memory while running:** about 11 GB of VRAM. Experts are memory-mapped from RAM, plus a 10.7 GB PLE table and the
KV cache. After the server stops, the model files stay in Linux's page cache, which shows up as "cached" RAM. That
memory is free to reuse, and it's why a restart takes about 14 s instead of about 30 s.

### RX 7900 XTX: new MTP heads (2026-12-08)

The same recipe ported to an AMD card, using the released Strata instead of the PR build: RX 7900 XTX 24 GB
(gfx1100), same Ryzen 7 7700 and 64 GB RAM, Omarchy, UD-Q4_K_XL, 262K context, MTP with `--spec 3
--spec-min-p 0.5`. Strata picks the rest itself on AMD (`--kv int8 --kv-resident 32768`, about 14 GB of expert
cache). Old heads on Strata 0.2.28, new heads on 0.2.29 after `strata drafting refresh`. The engine
(`linux-x86_64-hip-rx7900` 0.1.75.1) and its arguments were identical in both runs; only the heads and Strata's
control layer changed.

| Test | Old heads | New heads | Change |
|---|---|---|---|
| Prose, 3 runs ([`scripts/qwen4-bench.py`](scripts/qwen4-bench.py)) | 95.4 tok/s | **108.7 tok/s** | **+14%** |
| Code, 3 runs | 127.7 tok/s | **131.4 tok/s** | +3% |
| Short chat, `strata_bench.py --runs 2` | 100.0 tok/s | **110.2 tok/s** | +10% |
| Agent turns, `strata_bench.py --runs 2` | 123.8 tok/s | 185.6 tok/s | too noisy to count |

The prose runs are tight (108–109 tok/s with the new heads), and +14% matches Strata's own figure for an RX 7900 XT
(+13%). Code was already easy to predict, so it gains least. The agent medians swing with one slow session in a run
(ranges 84–190 and 102–189), so don't read that row as a gain. Full reports:
[`results/2026-12-08-rx7900xtx-mtp-heads/`](results/2026-12-08-rx7900xtx-mtp-heads/).

## What's different from the 24 GB guide

1. **`make_profile.py --n-layer 40`**. The default is 48 layers, but the trunk has 40. The profile must be
   40×256 (81,944 bytes).
2. **Use MTP with `--spec 4 --spec-min-p 0.5`.** Without `--spec-min-p`, MTP is slower than no MTP on 12 GB. If you
   run without MTP, keep `--spec 4` anyway: a native pack refuses to start without it
   (`native pack needs --spec T>=2`).
3. **`--vram-reserve-mib 1024`, `--kv int8 --kv-resident 4096`, `--expert-cache auto`, `--ple-io ram`.** These let
   the expert cache take whatever VRAM is left and stream the rest of the KV from RAM.
4. **Build for your own GPU**, for example `-DCMAKE_CUDA_ARCHITECTURES=89` for RTX 40-series.
5. **Downloads:** Hugging Face Xet downloads stalled for me twice. `scripts/pget.sh` downloads in parallel byte ranges
   with resume, using plain `curl`.

## Setup

Set the install folder once (any disk with about 75 GB free). Every script reads it:

```bash
export STRATA_QWEN4_ROOT=~/Strata-Qwen4
```

### 1. Tools and Python

You need the CUDA toolkit (12.x or 13.x), cmake, ninja, git, curl and [uv](https://docs.astral.sh/uv/).

```bash
R=$STRATA_QWEN4_ROOT; mkdir -p $R/{models,work,bin}; cd $R
uv venv --python 3.12 venv
uv pip install --python venv/bin/python numpy regex 'huggingface_hub[cli]'
```

### 2. Strata from PR #7774

```bash
cd $STRATA_QWEN4_ROOT
git init src && cd src
git remote add origin https://github.com/Niko1221/Strata.git
git fetch --depth 1 origin refs/pull/7774/head && git checkout FETCH_HEAD
uv pip install --python ../venv/bin/python -r terminal/requirements.txt
```

### 3. Download the model

The files come from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF):

| File | Bytes |
|---|---|
| `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf` | 23,664,328,800 |
| `UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf` | 11,520,258,240 |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (MTP drafter, used by the recommended config) | 2,006,805,984 |
| `mmproj-BF16.gguf` (vision) | 902,822,144 |

```bash
cd $STRATA_QWEN4_ROOT/models && mkdir -p UD-Q4_K_M MTP
B=https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main
P=/path/to/this/repo/scripts/pget.sh   # usage: pget.sh URL OUT SIZE PARTS
bash $P $B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf 23664328800 16
bash $P $B/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf 11520258240 16
bash $P $B/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf 2006805984 4
bash $P $B/mmproj-BF16.gguf mmproj-BF16.gguf 902822144 4
```

Plain `hf download unsloth/Qwen4-35B-A3B-GGUF ...` works too if it doesn't stall for you. To check a file, compare
`sha256sum <file>` with the `x-linked-etag` header from `curl -sI <url>`.

The MTP file was replaced on 2026-12-07 with Qwen's new heads, at the same size, so only the checksum tells them
apart. The new `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` has sha256
`09ee7bbed8eb6e8108c4d5eadbfb34f24e899a74ebae65a6675e7b0d660d7cf6`. If yours differs, delete it, download it again
and re-run the MTP line of step 5.

### 4. Build the engine and the vision reader

```bash
cd $STRATA_QWEN4_ROOT/src
export PATH=/opt/cuda/bin:$PATH CUDA_PATH=/opt/cuda NVCC_CCBIN=/usr/bin/g++
cmake -S engine -B ../work/build-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_BUILD_TESTS=OFF \
  -DCMAKE_CUDA_ARCHITECTURES=89 -DSTRATA_GEOMETRY=q4_lite -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build ../work/build-q4lite --target strata -j 4
cmake -S terminal/tools/vision -B ../work/build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_PORTABLE=OFF
cmake --build ../work/build-vision --target strata-vision -j 4
install -m 755 ../work/build-q4lite/strata ../bin/strata
install -m 755 ../work/build-vision/bin/strata-vision ../bin/strata-vision
```

Change `89` to match your GPU (86 = RTX 30-series, 89 = RTX 40-series, 120 = RTX 50-series). `-j 4` keeps the
nvcc build from running out of RAM.

### 5. Convert

```bash
cd $STRATA_QWEN4_ROOT/src; PY=../venv/bin/python
$PY terminal/tools/qwen4_intake.py ../models --out ../work/qwen4_intake.json --threads 8
$PY terminal/tools/qwen4_split_gguf.py --gguf ../models/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
    --out ../work/qwen4-35b-a3b-trunk40.gguf
$PY terminal/tools/iq_pack.py --gguf ../work/qwen4-35b-a3b-trunk40.gguf --out ../work/pack-trunk40 --compat-bf16
$PY terminal/tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out ../work/expert-profile.bin
# MTP drafter (used by the recommended config):
$PY terminal/tools/mtp_qwen4_rt.py --gguf ../models/MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --out ../work/mtp/rt
```

Checks: `pack-trunk40/tokenizer/vocab.json` and `chat_template.jinja` exist, and `expert-profile.bin` is 81,944
bytes (40 layers × 256 experts).

### 6. Configs and the `qwen4` command

```bash
cd /path/to/this/repo
CUDA_HOME=/opt/cuda scripts/make-configs.sh       # writes the 5 configs into $STRATA_QWEN4_ROOT/work/
install -m 755 scripts/qwen4 ~/.local/bin/qwen4
echo 'export STRATA_QWEN4_ROOT=~/Strata-Qwen4' >> ~/.bashrc   # only if you didn't use the default
qwen4 start
```

| Command | What it does |
|---|---|
| `qwen4` / `qwen4 toggle` | Start if it's stopped, stop if it's running |
| `qwen4 start` / `stop` / `restart` | Start waits until `/health` reports the model loaded; stop waits 40 s, then kills |
| `qwen4 status` | `running`, `starting` or `stopped` |
| `qwen4 log` | Follow the server and engine logs |
| `qwen4 json` | One line of Waybar-style JSON for a status bar |

`qwen4` uses `qwen4-35b-262k-mtp.json` by default. To use another config, set for example
`QWEN4_CONFIG=$STRATA_QWEN4_ROOT/work/qwen4-35b-262k-nomtp.json`. The server provides an
OpenAI-compatible API at `http://127.0.0.1:1301/v1` (model id `qwen4-35b-a3b`, text and images).

Test it:

```bash
curl -s http://127.0.0.1:1301/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Say hi"}],"max_tokens":200}'
$STRATA_QWEN4_ROOT/venv/bin/python scripts/needle.py 900000   # about 248K tokens; prints FOUND or MISSED
```

## Integrations

- **pi coding agent:** add the provider in [`integrations/pi/models.snippet.json`](integrations/pi/models.snippet.json)
  to `~/.pi/agent/models.json`, then pick "Qwen4-35B-A3B" in pi.
- **Omarchy bar:** add [`integrations/omarchy/bar-module.json`](integrations/omarchy/bar-module.json) to
  `bar.layout.tray` (or another section) in `~/.config/omarchy/shell.json`. It reloads on save. The icon shows
  running, starting or stopped. Left-click starts or stops, middle-click restarts, right-click opens the log. Any
  Waybar `custom` module can use `qwen4 json` the same way.
- **App launcher:** copy [`integrations/desktop/*.desktop`](integrations/desktop/) to
  `~/.local/share/applications/` to get "Qwen4 Start" and "Qwen4 Stop" entries. They need `qwen4` on your `PATH`.

## Notes

- **Locking the PLE table in RAM:** the engine tries to `mlock` the 10.7 GB PLE table. With the default
  `RLIMIT_MEMLOCK` it can't, and it still runs fine. If you want the lock, raise `memlock` in
  `/etc/security/limits.conf`.
- **Another Strata model on port 8080:** `qwen4 start` warns you, because two models together won't fit in 12 GB of
  VRAM.
- **Upstream:** Strata is by its own authors, and the model is Qwen4 from the Qwen team, quantized by Unsloth. This
  repo is an unofficial community recipe.

## License

MIT, for the scripts and configs in this repo only.
