# MiniCPM Live

Talk to MiniCPM-o 5.5 in a browser. Speak over an answer, share a camera
frame once a second, type a follow-up or copy the conversation. Optional
microphone captions appear beside the assistant's replies. With client
tools enabled you can also watch the assistant work in an Alpine Linux
guest that runs in your browser tab.

## If you already have the worker

Start a MiniCPM Realtime worker on loopback port 8000 with
`--cors-origin http://127.0.0.1:8080`. Then run this from the repository root
with Node.js 24.20 or newer.

```sh
node examples/minicpm-live/server.mjs
```

Open [MiniCPM Live](http://127.0.0.1:8080/live/) in a current desktop
browser. Wait for **Ready**, then type a message or select **Start call**.
The camera and microphone buttons control what you share. To start with
just your voice, turn the camera off first. To start without granting any
media access, type a message. **End call** releases the worker.

The basic demo uses only Node built-ins. There is no npm install, frontend
build, Python inference service or external CDN. The browser uses native
JavaScript modules, Canvas, an AudioWorklet and a single WebSocket.
The example server serves a fixed set of assets, checks the worker's
capabilities and relays the Realtime connection. All model inference runs
in xe-serve.

## From a source checkout

Use a revision with the [MiniCPM Realtime API](../../docs/models/minicpmo/minicpmo55.md).
The minimum engine change is [#642](https://github.com/SergiioB/xe-serve/pull/642)
and its prerequisites. Captions need [#643](https://github.com/SergiioB/xe-serve/pull/643).
The Linux tools need [#645](https://github.com/SergiioB/xe-serve/pull/645).
Use a direct worker for this example. No router is required.

### 1. Prepare xe-serve and the checkpoint

Follow the [Linux setup](../../README.md#quick-start) for the Level Zero runtime,
compiler, CMake and Xe kernel pack. Install Boost 1.81+ headers for Realtime.
Build the worker from the same revision as the kernel sources.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DXE_SERVE_REALTIME=ON
cmake --build build --parallel 4
```

Use a kernel pack that includes the current MiniCPM kernels. If you have an
older pack, follow the repository's kernel build instructions with a matching
`ocloc` toolchain. With the rest of the pack already installed, rebuild the
affected modules from the checkout.

```sh
ONLY_STEMS=minicpmo55_ops,minicpmo55_ops_decode128,muse_glimmer_ops kernels/build_all.sh
```

The example accepts local model paths. To reproduce the single-card W4
configuration, use the Hugging Face CLI and the pinned GPTQ checkpoint
plus just the base metadata. Review the model terms before downloading.
Keep all weights, prepared files and private keys outside this repository.

```sh
export DATA="$HOME/models/minicpm-live"
export MODEL="$DATA/gptq"
export BASE="$DATA/base"
mkdir -p "$DATA"
hf download openbmb/MiniCPM-o-5_5-GPTQ --local-dir "$MODEL" \
  --revision 464196aaa4baf49d33b5dd538f2595522d0123b6 \
  --include '*.json' '*.safetensors' 'chat_template.jinja'
hf download openbmb/MiniCPM-o-5_5 --local-dir "$BASE" \
  --revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be \
  --include '*.json' 'chat_template.jinja'
```

### 2. Start the worker

In the same shell, from the repository root, run the following. This first
configuration accepts microphone audio, camera frames and typed text and
returns text. Add the optional flags below before starting it if you want
the full voice demo. Use headphones or enable echo cancellation.

```sh
build/xe-serve serve --no-auto --host 127.0.0.1 --port 8000 \
  --model "$MODEL" --base-metadata "$BASE" --served-model-name omni \
  --max-seq 32768 --prefill-chunk 192 --minicpm-realtime \
  --cors-origin http://127.0.0.1:8080
```

In a second terminal run `node examples/minicpm-live/server.mjs` as above.
The example detects optional features from `GET /v1/realtime/status`.
You can also use `--no-vision` on the worker for microphone and text only.

### 3. Add spoken replies or microphone transcripts

These are independent. Use a separate Python environment for one-time
conversion and keep the resulting files private. No converter runs in
the serving process.

**English voice.** Use a recording you have permission to use. The
following command uses the base model's English reference. The converter
checks the four pinned vocoder assets.

```sh
hf download openbmb/MiniCPM-o-5_5 --local-dir "$BASE" \
  --revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be \
  --include 'assets/ref_audio_en.wav' 'assets/token2wav_causal_vocoder/*'
# Offline conversion dependencies: numpy scipy soundfile onnxruntime
python3 tools/xe_prepare_minicpmo55_voice.py "$BASE/assets/token2wav_causal_vocoder" \
  "$BASE/assets/ref_audio_en.wav" "$DATA/voice.safetensors"
```

Add `--minicpm-voice "$DATA/voice.safetensors"` to the worker command. The
UI plays mono 24 kHz audio and displays the generated text. Muting the
speaker affects local playback.

**Your words in the chat.** Obtain the matching
[Silero VAD v6 graph](https://github.com/SYSTRAN/faster-whisper/tree/master/faster_whisper/assets)
as `$DATA/silero_vad_v6.onnx`. The converter verifies its SHA-256 digest.
Use the Nano BF16 weights, which require about 1 GiB of extra device memory.

```sh
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir "$DATA/nano" \
  --revision d99838e261282b5198596c33d7a106ca66230ff0 \
  --include model.safetensors config.json processor_config.json tokenizer.json
# Offline conversion dependencies: numpy onnx safetensors
python3 tools/xe_prepare_silero_v6.py "$DATA/silero_vad_v6.onnx" "$DATA/vad.safetensors"
```

Add both `--minicpm-asr "$DATA/nano"` and `--minicpm-vad "$DATA/vad.safetensors"`.
Open **Settings** before a call to choose automatic detection, English,
German or off. MiniCPM receives the original 16 kHz microphone stream.
Silero segments it and Cohere revises a single chat bubble per utterance
through `xe.transcript`. Both conversation modes omit the transcription
field when the worker does not advertise microphone captions. The UI
never sends a transcript back as a typed prompt. A final short microphone
block on hang-up goes only to captions.

## Optional browser Linux

Use a browser with WebAssembly JSPI and origin-private file storage. In the
example directory install the locked optional dependencies once.

```sh
cd examples/minicpm-live
npm ci --ignore-scripts --no-audit --no-fund
npm run setup:agent
node server.mjs --agent
```

The setup checks the Alpine image and WebAssembly kernel hashes and prepares
local assets under `web/vendor/`. For a cached Alpine image pass
`npm run setup:agent -- --image /path/to/alpine.erofs`. The base UI and
the model server never download a Linux guest automatically.

During a call, the tab runs Unkernel in a dedicated worker with 256 MiB of
guest RAM. Try “Save milk and bread to my notes” or “Which Linux kernel are
you using?” Select **Show terminal** to see commands and output. Use the
expand button and Escape to move between full size and the dock.

* Only completed client tool calls are dispatched. The model can run shell
  commands as a dedicated guest user, including changing or deleting guest
  files. There is no host command endpoint or host directory mount.
* The working directory `/data/work` persists per browser profile **and
  origin**. Clearing the conversation keeps it. Changing the port or host
  selects a different workspace. Export important files under **Settings →
  Workspace files** before clearing browser site data.
* Keep private data out of the guest. Results go to the model. The terminal
  is a read-only view of the agent's activity.

### Optional network access

From the same directory, after `npm ci`, run the following instead of the
local-only agent setup and server.

```sh
npm run setup:web
node server.mjs --allow-web
```

Setup fetches curl and its dependencies in a temporary Alpine guest using
the distribution's package repositories. The browser guest verifies the
archive hash and installs the signed packages offline. The archive reflects
the repository versions at setup time. Re-run setup to refresh them.

In **Settings** enable **Web access for this call**. This resets on hang-up.
Try “What is tomorrow’s forecast in Paris?” Weather uses Open-Meteo,
search uses DuckDuckGo or Wikipedia, and the news tool reads publisher
feeds. External providers receive requests and may rate-limit them. A
page reader can return a partial excerpt of a large document.

The Wisp relay limits guest TCP connections to public IPv4 destinations
on port 443 while the associated model connection is open. It blocks IP
literals and local destinations. Downloads share a WebSocket. When the
send queue reaches 512 KiB, the relay pauses TCP reads, including for
new streams. It resumes them at 128 KiB or less. The 1 MiB queue limit
and per-stream transfer limits still apply.

The relay permits outbound data and does not inspect the content inside
TLS. A web page can influence a model. Only enable this on a trusted
network with a disposable workspace. The default server has no relay.
Disable web access at the server by omitting `--allow-web`.

## Connection options

* The default browser URL uses loopback, which permits camera and
  microphone access. Open the printed address exactly. The worker's
  `--cors-origin` must match its scheme, host and port, without `/live/`.
* To change ports, use `node server.mjs --port 8081 --engine-port 8001`
  and update the worker's port and allowed origin. The upstream host is
  always loopback. For a worker requiring an API key, set
  `MINICPM_API_KEY` in the server environment. It stays on the server.
* For another computer, forward the loopback UI with
  `ssh -N -L 8080:127.0.0.1:8080 user@worker-host`. Then open the same
  loopback URL. Alternatively, supply a private IPv4 address and an HTTPS
  certificate trusted by the browser for that address.

```sh
node server.mjs --host "$LAN_IP" --cert "$CERT_FILE" --key "$KEY_FILE"
# Set --cors-origin "https://$LAN_IP:8080" on the worker.
```

The example has **no browser authentication**. Anyone who can reach the
UI can use the configured worker and enabled tools. Keep it on loopback
or a trusted, firewalled LAN. Do not expose it on the public Internet.

## Checks and troubleshooting

Run `node --test test/*.test.mjs` in this directory to test the HTTP and
WebSocket contract with local fixtures. These tests require no model or
GPU. After optional setup, run `npm run test:agent` for the extra checks.

| Symptom | Check |
| --- | --- |
| Check xe-serve | Select the status badge. Check the build option, worker port, model paths and API key. |
| Ready, then connection closes | Check the exact `--cors-origin` and that the worker accepts `map.realtime`. |
| Busy | End the active call before starting another on that worker. |
| Text replies only | Check `realtime.audio_output` and the prepared voice path. |
| No microphone captions | Check both ASR flags and the per-call language. The model can still hear you. |
| No terminal | Check client tool support, the server's agent flag and browser JSPI support. |
| Workspace locked | End the call in the other tab using this origin. |

The repository includes only example source and the npm lockfile. Model
files, reference audio, guest images, generated bundles, private keys and
user data stay outside Git. See the [Unkernel source and notices](https://github.com/pithings/unkernel)
and the locally prepared `web/vendor/LICENSE`, `LICENSE-MIT`,
`THIRD-PARTY.md` and `PARSER-LICENSES.txt` before redistributing any optional assets.
