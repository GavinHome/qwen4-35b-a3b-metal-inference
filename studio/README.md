# Qwen4 Metal Studio

A native macOS SwiftUI control panel for `qwen4-metal4`. The app provides engine lifecycle controls, a local model library, streaming chat, runtime logs, and persistent launch profiles. It uses only Apple frameworks and has no third-party dependencies or web assets.

- **Product name:** Qwen4 Metal Studio
- **Bundle identifier:** `com.qwen4metal.studio`
- **Platform:** macOS 15 or later on Apple Silicon
- **Swift tools:** 6.2
- **Design:** Original dark-first SwiftUI interface using native materials, SF Symbols, and `NavigationSplitView`

## Install the packaged app

The packaged app carries the inference engine inside its own bundle. Nothing has to be compiled and no Xcode, CMake, or Metal toolchain is needed on the Mac that runs it.

### Requirements

| Item | Needed |
|---|---|
| macOS | 15 or later |
| Chip | Apple Silicon (M1 or later) |
| Memory | 32 GB recommended. The 4-bit model keeps about 21 GB on the GPU while it runs; Studio warns below 24 GB and 16 GB machines are not expected to run it (not tested) |
| Disk | About 25 GB free for the 4-bit model plus the DFlash 2 draft |
| Model download | The `hf` or `modelscope` command-line tool, see below |

Studio checks the first three items and the engine at launch and shows the result at the top of its window.

### First open

The app is ad-hoc signed and not notarized. The first time, macOS refuses to open it:

- Right-click **Qwen4MetalStudio.app** in Finder and choose **Open**, then confirm in the dialog, or
- run `xattr -dr com.apple.quarantine /Applications/Qwen4MetalStudio.app` once after copying it into `/Applications`.

### Get a model

Out of the box there are no models. Downloads call a command-line tool that you install yourself; Studio does not bundle Python.

```bash
python3 -m pip install --user -U 'huggingface_hub[cli]'   # Hugging Face
python3 -m pip install --user -U modelscope               # ModelScope
```

Relaunch Studio after installing. It finds the tools on `PATH`, in `~/.local/bin`, `~/bin`, Homebrew, and common conda environments (`~/miniforge3/bin`, `~/anaconda3/bin`, and similar). A tool whose interpreter no longer exists is skipped in favour of a working one. Set `HF_CLI_PATH` or `MODELSCOPE_CLI_PATH` to point at a specific executable.

In **Models**, use the suggested entries or **Download Another Model…**. New models are saved into the **Models folder** (Advanced), `~/models` by default.

The engine README's sources:

```bash
hf download mlx-community/Qwen4-35B-A3B-4bit --local-dir ~/models/Qwen4-35B-A3B-4bit
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
```

Hugging Face honors its usual environment variables in the tool's own process, for example `HF_ENDPOINT` for a mirror and `HF_TOKEN`.

## Build and run

### Swift Package

From this directory:

```bash
swift build
swift run
swift test
```

`swift run` builds and launches the SwiftUI application. The Swift Package executable target is `Qwen4MetalStudio`; the test target is `Qwen4MetalStudioTests`.

### Xcode

Open `Qwen4MetalStudio.xcodeproj`, select the shared `Qwen4MetalStudio` scheme, and Run. The app target uses the same sources as the Swift Package and has the bundle identifier `com.qwen4metal.studio`.

```bash
open Qwen4MetalStudio.xcodeproj
```

The Xcode target does not enable App Sandbox because Studio must spawn the local engine process and read model directories.

### Build the engine

Studio does not build or modify the inference engine itself. To run from a checkout, build it from the repository root:

```bash
cmake -S metal4_engine -B metal4_engine/build -DCMAKE_BUILD_TYPE=Release
cmake --build metal4_engine/build -j --target qwen4-metal4
```

Studio searches for the executable in this order:

1. `QWEN4_METAL_ENGINE`
2. Inside the app bundle, at `Contents/Resources/engine/qwen4-metal4` (packaged builds)
3. Beside the `.app`
4. The development checkout at `metal4_engine/build/qwen4-metal4` or `metal4_engine/build/mometal`
5. `~/qwen4-metal4`
6. `/usr/local/bin/qwen4-metal4`

Set `QWEN4_METAL_ENGINE` to use a different executable.

## Models

Place model folders directly under the **Models folder**, `~/models` by default (changeable under Advanced). A typical layout is:

```text
~/models/
  Qwen4-35B-A3B-4bit/
    config.json
    model.safetensors
    model.safetensors.index.json
  Qwen4-35B-A3B-Dflash2/
    config.json
    draft.safetensors
```

The scanner recognizes Qwen4 configurations and DFlash 2 drafts, reads safetensors sizes and quantization metadata, and validates indexed shard completeness. Deletion is restricted to regular model directories directly inside `~/models` and always requires confirmation in the UI. If `~/models` is a symlink, Studio resolves it first and uses the real directory for scanning, downloads, and deletion.

### Downloading models

Install the command-line tools for the sources you want to use:

```bash
python3 -m pip install --user -U 'huggingface_hub[cli]' modelscope
```

- Hugging Face requires the `hf` executable from `huggingface_hub`.
- ModelScope requires Python and the `modelscope` package, which provides the `modelscope` executable.
- Studio searches `PATH`, the optional `HF_CLI_PATH` / `MODELSCOPE_CLI_PATH` overrides (or `HF_BIN` / `MODELSCOPE_BIN`), `~/.local/bin`, `~/bin`, `/opt/homebrew/bin`, `/usr/local/bin`, and common conda environments. GUI apps often have a minimal `PATH`, so a `--user` install in `~/.local/bin` is supported directly.

In **Models**, choose **Download**, select **Hugging Face** or **ModelScope**, and enter:

- A repository ID in `namespace/name` form, such as `mlx-community/Qwen4-35B-A3B-4bit`.
- A single local folder name. The target must be a direct child of the resolved models directory; nested paths and traversal are rejected.
- The intended kind: Main model, Draft, or MTP.
- An optional Hugging Face token. It is passed only through the child process's `HF_TOKEN` environment variable and is never persisted or logged.

Studio runs one of these argument-safe commands:

```bash
hf download <repo> --local-dir <target>
modelscope download --model <repo> --local_dir <target>
```

Combined stdout/stderr is streamed into **Logs**, tqdm-style percentages update the sheet, and **Cancel** sends SIGTERM followed by SIGKILL if needed. Only one download can run at a time. After a successful exit, Studio rescans the library and enables **Open Folder** and **Use Model** when the downloaded files are recognized as a ready model of the selected kind.

### Package a release

```bash
studio/scripts/package.sh                # Release app with the engine embedded, zipped into studio/dist
studio/scripts/package.sh --build-engine # rebuild the engine first
```

The script copies `metal4_engine/build/qwen4-metal4` into the bundle after the Xcode build and re-signs the app (ad-hoc). To ship a build that opens without the Gatekeeper prompt, sign and notarize the zip with a Developer ID instead.

## Architecture

```text
Qwen4MetalStudioApp.swift
  RootView / NavigationSplitView
    DashboardView
    ModelsView
    ChatView
    LogsView
    SettingsView

AppState
  ConfigurationPresets / ConfigurationStore
  EngineSupervisor
  EngineClient
  ModelLibrary
  ModelDownloadManager
  LogStore
```

### Engine supervision

`EngineSupervisor` uses Foundation `Process` to launch and terminate the engine, captures combined stdout/stderr incrementally, exposes PID and lifecycle state, and supports start, stop, and restart. A nonblocking `flock` PID lock in Application Support prevents two Studio instances from launching duplicate engines.

Commands are built as argument arrays rather than shell strings. The launch environment always sets `MOMETAL_STRICT_MATH` to `1` or `0`; strict math defaults to enabled for DFlash 2 consistency on M2 Pro. Supported options include:

- `serve --model <path> --host 127.0.0.1 --port <port>`
- `--max-seq <context-length>`
- `--kv-bits 4|8|16`
- `--dflash auto|off|<path>` or `--no-dflash`
- `--mtp auto|off|<path>` and optional `--mtp-depth`
- `--ane-models auto|off|<path>`
- `--model-name`
- optional API key via the `MOMETAL_API_KEY` environment variable

### HTTP and streaming

`EngineClient` defines local Codable schemas for the expected APIs and uses `URLSession` without external packages:

| Endpoint | Purpose | Behavior |
| --- | --- | --- |
| `GET /health` | Health, model, architecture, cached position | Used by Dashboard and Chat |
| `GET /v1/models` | OpenAI-compatible model list | Populates the Chat model picker |
| `GET /v1/status`, fallback `/status` | Detailed engine status | Used when available |
| `GET /v1/stats`, fallback `/stats` | Runtime statistics | Used when available |
| `POST /v1/chat/completions` | Streaming chat | OpenAI SSE with cancellation support |

Chat streaming parses SSE events incrementally, supports multiline `data:` fields, `[DONE]`, `reasoning_content`, usage chunks, and error envelopes. Cancelling a stream cancels its Swift concurrency task and underlying `URLSession` request.

### Persistence and logs

Launch profiles are stored as JSON in the UserDefaults suite `com.qwen4metal.studio`. The API key is excluded from that JSON and stored separately in the macOS Keychain under the service `Qwen4 Metal Studio`.

`LogStore` buffers partial lines and split UTF-8 sequences, retains the newest 10,000 entries, parses common timestamp/level prefixes, filters by text and level, and exports the current filtered view as plain text.

## Tests

The test suite covers:

- Engine command construction, validation, path expansion, and shell quoting
- Qwen4/DFlash 2 metadata detection, quantization, completeness, and deletion boundaries
- Model download repository validation, resolved target confinement, CLI lookup/command construction, and progress parsing
- Incremental log ingestion, UTF-8 boundaries, parsing, filtering, export, and capacity
- SSE framing and end-of-stream flushing

## Integration caveats

- The client supports the planned `/v1/status` and `/v1/stats` payloads, with `/status` and `/stats` fallbacks for compatibility. Older engine builds without these endpoints remain supported; the app simply omits detailed statistics.
- Chat assumes the OpenAI-compatible request and response schemas defined in `EngineClient.swift`. If the engine changes those payloads, update the local schemas rather than adding a networking dependency.
- Studio binds the engine to loopback. It does not expose a remote host setting.
- Model scanning covers direct children of `~/models`; Hugging Face cache snapshots are not recursively indexed.
- API keys are kept in Keychain and are never written to the launch profile or passed as command-line arguments.
