# Qwen4 Metal Studio

[![License: MIT](https://img.shields.io/badge/License-MIT-f0883e)](LICENSE)
[![Platform](https://img.shields.io/badge/macOS-15%2B%20Apple%20Silicon-0d1117?logo=apple&logoColor=white)](README.md#requirements)

**Qwen4 Metal Studio** is a native macOS app for running `Qwen4-35B-A3B` locally. It wraps the [`qwen4-metal4`](#the-engine) inference engine in a single window: start and stop the engine, pick a model, watch its statistics, change launch options, read logs, and chat, without touching a terminal. While the engine runs it serves an OpenAI-compatible API that other tools on the Mac can call.

This branch (`studio`) is the home of the app. For the engine's internals, kernels, benchmarks, and every command-line flag, read the engine README on the `main` branch.

## What you get

| Area | What it does |
|---|---|
| **Engine** | Start, stop, and restart `qwen4-metal4` as a managed process. Startup shows real progress taken from the engine's own output. If an engine is already running on the port, Studio adopts it instead of starting a second one. |
| **Statistics** | Decode speed, prefill speed, time to first token, DFlash 2 acceptance, and engine memory, refreshed every few seconds while the engine runs. |
| **Models** | Lists the models in your Models folder. One row per model; click to switch. Switching while the engine runs restarts it with the remembered settings for that model. |
| **Engine options** | Context length, DFlash 2 speculative decoding, ANE prefill, and a few advanced launch options. Settings are saved per model. |
| **Logs** | Collapsed by default, expanded while the engine runs. Filter, follow, and export. Your user name never appears in logs: the home directory is shown as `~`. |
| **Chat** | A separate streaming chat window for trying the running model. |
| **Base URL** | One click copies `http://127.0.0.1:8089/v1` for editors, agents, and other OpenAI-compatible clients. |
| **Appearance** | Light, dark, or follow the system; Chinese or English, following the system by default. Both live in the gear menu next to Start. |

## Requirements

| Item | Needed |
|---|---|
| macOS | 15 or later |
| Chip | Apple Silicon |
| Memory | 32 GB recommended. The 4-bit model keeps about 21 GB on the GPU while it runs. Studio warns below 24 GB; 16 GB machines are not expected to run the 4-bit model (not tested). |
| Disk | About 25 GB free for the 4-bit model and the DFlash 2 draft |
| Xcode, CMake, Metal toolchain | **Not needed.** The packaged app carries the engine. They are only for [building from source](#build-from-source). |

Studio checks the system version, chip, memory, and engine at launch and shows the result at the top of its window.

## Install

No packaged build has been published yet. Until there is a release, build the app with one command and share the zip it produces:

```bash
studio/scripts/package.sh                # app with the engine inside, zipped into studio/dist/
studio/scripts/package.sh --build-engine # rebuild the engine first
```

The result is about 17 MB. Copy `Qwen4MetalStudio.app` to `/Applications`.

### First open

The app is ad-hoc signed and not notarized, so macOS refuses to open it the first time. Either:

- right-click **Qwen4MetalStudio.app** in Finder, choose **Open**, and confirm, or
- run this once after copying it to `/Applications`:

  ```bash
  xattr -dr com.apple.quarantine /Applications/Qwen4MetalStudio.app
  ```

## Get a model

Studio ships without models. Put them in the **Models folder**, which is `~/models` by default. To use another disk, change **Advanced → Models folder** in the app; new downloads go there too.

```
~/models/
  Qwen4-35B-A3B-4bit/        main model, about 18 GB
  Qwen4-35B-A3B-Dflash2/     draft model for speculative decoding, about 790 MB
```

### Download tools

Studio does not bundle Python or any downloader. Downloads call a command-line tool that you install yourself, from Hugging Face or ModelScope. Install either one and relaunch Studio:

```bash
python3 -m pip install --user -U 'huggingface_hub[cli]'   # Hugging Face: provides `hf`
python3 -m pip install --user -U modelscope               # ModelScope: provides `modelscope`
```

Studio looks for the tools on `PATH`, in `~/.local/bin`, `~/bin`, Homebrew, and common conda environments such as `~/miniforge3/bin` and `~/anaconda3/bin`. A tool whose Python interpreter no longer exists is skipped in favor of one that works. To point at a specific executable, set `HF_CLI_PATH` or `MODELSCOPE_CLI_PATH` before launching Studio.

### Download in the app

With no models installed, the window lists the recommended downloads. Click **Download**; the row shows progress and you can cancel. For anything else use **Download Another Model…** and enter a repository ID such as `mlx-community/Qwen4-35B-A3B-4bit`.

The same downloads from a terminal:

```bash
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/models/Qwen4-35B-A3B-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

Notes:

- A Hugging Face token, if you need one, is entered in the download dialog. It is passed to the tool through its environment and is not saved or logged.
- The tool reads its own environment variables, so `HF_ENDPOINT` works for mirrors when Studio is launched from a shell that sets it.
- Only one download runs at a time. The target must be a single folder directly inside the Models folder.

## Engine options

Main options are the ones worth changing; the rest are under **Advanced**.

| Option | Default | Values |
|---|---|---|
| Context length | Auto | Auto leaves the choice to the engine (1M for Qwen4, with memory growing as needed); or a fixed 32K, 64K, 128K, 256K, 1M |
| DFlash 2 speculative decoding | On | Uses the draft model detected next to the main model |
| ANE prefill | Auto | Auto, or GPU only |
| Keep engine warm | On | Keeps the model ready between requests |
| **Advanced** | | |
| KV cache precision | 8-bit | 8, 16, or 4 bit |
| Strict math | On | Safe shader math. The engine's own default is off; Studio turns it on because DFlash 2 output only matches a plain decode with it on M1–M4 |
| Port | 8089 | |
| Loop adapter | Off | Auto lets the engine look for a loop adapter |
| Models folder | `~/models` | Where models are scanned and downloaded |
| Suffix cache folder | empty | Empty keeps the prefix cache in memory only |

One engine process runs at a time. Changing the selected model or its options while the engine runs restarts it.

## Use the local model in coding agents

The **Coding Agents** menu next to Start connects a coding agent to the running engine.

| Agent | What Studio does | Verified |
|---|---|---|
| **DSH** (DeepSeek Harness desktop app) | Registers the engine as a provider in the app's profile and opens the app | Provider shape tested against DSH with a running engine; opening the desktop app not tested from the menu |
| **OpenCode** | Starts `opencode` in Terminal with a provider passed through `OPENCODE_CONFIG_CONTENT` | Yes, version 1.18 |

**DSH.** The desktop app boots a profile that its own command line refuses to launch with overrides, so Studio edits that profile's patch file instead: `~/.dsh/profiles/desktop/cordis.patch.yml`. Studio never rewrites anything you wrote there: it adds one provider called `qwen4-metal-studio` and leaves every other entry, including a provider you added by hand for the same address, exactly as it is. The provider carries a placeholder `Authorization` header, because DSH requires a credential and the engine checks none. A dated backup is written beside the file before every change. After the app opens, pick **Qwen4 Metal Studio** and a model in its model picker; Studio leaves the app's default model alone, so the app keeps working when the engine is stopped.

**OpenCode.** Studio writes a small config to `~/Library/Application Support/com.qwen4metal.studio/agents/` and a `.command` script that exports it. The agent's own configuration is not touched.

The engine has to be running before an agent can be launched. The menu lists agents that are not installed under **Install guide**. Pi is listed there too: it is not launched from Studio yet.

## HTTP API

While the engine runs, the OpenAI-compatible endpoint is `http://127.0.0.1:8089/v1`. Studio uses these read-only routes to display its statistics; they are safe to call from other tools as well:

| Route | Returns |
|---|---|
| `GET /health` | Whether the engine is up |
| `GET /v1/status` | Model, context, KV cache size, speculative decoding state, GPU allocation, memory, uptime |
| `GET /v1/stats` | Cumulative request statistics: decode and prefill speed, time to first token, acceptance rate |
| `GET /v1/models` | The model served under this engine |

Request formats, streaming, and every launch flag are documented in the engine README.

## The engine

`qwen4-metal4` is a C++20 / Metal inference engine for `Qwen4-35B-A3B` adapted from [`mometal`](metal4_engine/NOTICE.md). Studio launches it as a child process and never modifies it. This branch adds the read-only status and statistics routes above to the engine. Its models, speed, and command-line behavior are the same as on `main`.

- **Engine README, with architecture, kernels, benchmarks, and all command-line options:** [`main` branch README](https://github.com/GavinHome/qwen4-35b-a3b-metal-inference/blob/main/README.md)
- **Build the engine from source:** the Quickstart in that README, or [`metal4_engine/README.md`](metal4_engine/README.md)

## Build from source

Studio is a Swift package plus an Xcode project in [`studio/`](studio/), with no third-party dependencies. It needs a Swift 6.2 or later toolchain (Xcode 26 or later; it is developed on Xcode 26.4).

```bash
cd studio
swift build && swift test
open Qwen4MetalStudio.xcodeproj   # or: swift run
```

When run from a checkout, Studio finds the engine at `metal4_engine/build/qwen4-metal4`. To use another executable, set `QWEN4_METAL_ENGINE`. Details, including the full search order and how the engine is supervised, are in [`studio/README.md`](studio/README.md).

## Attribution & License

Released under the [MIT License](LICENSE). The engine in `metal4_engine/` is adapted from [`mometal`](metal4_engine/LICENSE) (Copyright (c) 2026 Rijad Tinjak / starmo.ai, MIT License). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [metal4_engine/NOTICE.md](metal4_engine/NOTICE.md).
