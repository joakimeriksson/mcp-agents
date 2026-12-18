# CandyTron 4000

A robot arm that hands out candy. You talk to it, it recognises you, looks at
the table and picks the candy you ask for. Everything runs on one Mac: gemma4
through Ollama is the brain, YOLO finds the candy, and a Niryo Ned2 moves it.
There is also a simulated table, so you can run it without the robot.

**Guide:** <https://joakimeriksson.github.io/mcp-agents/>
([running it](https://joakimeriksson.github.io/mcp-agents/run.html),
[teach it a new candy](https://joakimeriksson.github.io/mcp-agents/yolo.html),
[how it works](https://joakimeriksson.github.io/mcp-agents/inside.html)).
The source of the guide is in [`docs/`](docs/).

## Quick start (Mac)

```bash
git clone https://github.com/joakimeriksson/mcp-agents.git
cd mcp-agents
./CandyTron.command
```

That is the only command you need. Later you can double-click
`CandyTron.command` in Finder instead.

1. The first run installs anything missing. It downloads ~13 GB of models,
   so it takes a while.
2. The control panel opens at <http://127.0.0.1:8090>. No robot? Tick
   *sim robot*.
3. Press **Start**, wait for **READY**, and say hello.
4. To stop, close the Terminal window.

More help is in [Start here](#start-here) below. You don't need the helper scripts in `scripts/`.

## Repositories

CandyTron is spread over a few repositories. The installer clones the ones it
needs next to this one, so they end up side by side:

| Repository | What it is | Needed? |
|---|---|---|
| [mcp-agents](https://github.com/joakimeriksson/mcp-agents) (this one) | The robot server, the speech client, the control panel, the face and people memory | yes |
| [candy-dataset](https://github.com/joakimeriksson/candy-dataset) | Candy photos with boxes, and the trained YOLO models; cloned to `../candy-yolo11-dataset` | for the real table camera |
| [kokoro-voice-server](https://github.com/joakimeriksson/kokoro-voice-server) | The voice server: Kokoro voices incl. Swedish, speech recognition, voice id; cloned to `../kokoro-voice-server` | no, Piper speaks without it |
| [swedish-kokoro](https://github.com/joakimeriksson/swedish-kokoro) | How the Swedish voices were made (`pip install kokoro-sv`); also has the reference clips for the expressive voices | no |
| [candytron-demo](https://github.com/cluster1-arrowcolony/candytron-demo) | An earlier CandyTron built as Arrowhead/ColonyOS services | no, separate demo |

Outside software it uses: [Ollama](https://ollama.com) with
[gemma4](https://ollama.com/library/gemma4),
[Ultralytics YOLO](https://docs.ultralytics.com),
[pyniryo](https://github.com/NiryoRobotics/pyniryo) for the
[Niryo Ned2](https://niryo.com/products-cobots/robot-ned-2/),
[InsightFace](https://github.com/deepinsight/insightface),
[Whisper (MLX)](https://huggingface.co/mlx-community/whisper-large-v3-turbo),
[Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) and
[Piper](https://github.com/rhasspy/piper).

## In this repository

| Folder | What is in it |
|---|---|
| `CandyTron.command` | The start file: checks, installs what is missing, opens the control panel |
| [`candytron_mcp/`](candytron_mcp/README.md) | The MCP server: table camera, YOLO, board calibration, the arm, the simulator, candy descriptions (`transtable.py`), training-photo tools (`yolo_capture.py`, `yolo_labels.py`) |
| [`mcpclient_speech/`](mcpclient_speech/README.md) | The speech client and the control panel (`webpanel.py`); settings in `config.toml` |
| [`face/`](face/README.md) | Listening, speaking, face recognition, people memory, the prompts |
| `scripts/` | Installer (`setup.sh`) and start/stop helpers |
| [`docs/`](docs/) | The guide (GitHub Pages) |
| Other folders | Smaller MCP examples, see [the end of this file](#other-mcp-examples) |

## CandyTron in detail

### Start here

**Double-click `CandyTron.command`** in Finder (or run `./CandyTron.command`).

1. It first checks that everything is installed and every model is
   downloaded, and prints a list with **OK**, **MISSING** (with how to get
   it) or **NOTE** (optional). If something needed is missing, it offers to
   run `scripts/setup.sh`, which installs and downloads it. The first time this
   takes a while: about 23 GB of models, of which ~13 GB are needed and the
   rest are the nicer voices.
2. The control panel opens in the browser at <http://127.0.0.1:8090>.
3. Choose what to use:
   - **No robot at hand:** tick *sim robot* and pick *Simulated table (no
     camera)* as table camera.
   - **Real robot:** connect the Ned2 with the Ethernet cable and switch it on
     (it takes 1–2 minutes to boot). Its address on the cable is
     `169.254.200.200`; the *Find* button next to *Robot IP* searches if it is
     not there. The Mac's Ethernet port needs an address in the same range
     (169.254.x.x): macOS usually gives itself one; if not, set one by hand
     (System Settings → Network → the Ethernet adapter → Details → TCP/IP:
     Manually, `169.254.200.1`, subnet `255.255.0.0`). Untick *sim robot*, then pick the
     table camera (looking down at the board) and the people camera by their
     pictures.
   - **Microphone:** pick the one closest to the visitors.
4. Press **Start** and wait for **READY**. Then say hello and ask for a candy.

**Stop** in the panel stops the robot, voices and listening; the panel then
shows camera previews again. **Closing the Terminal window** quits
everything and frees the cameras. The panel remembers your choices for next
time.

| Problem | What to do |
|---|---|
| Robot not found | Is it on and done booting? Is the cable in? Does the Mac's Ethernet port have a 169.254.x.x address (see *Real robot* above)? Press *Find* next to *Robot IP*. |
| A camera shows "in use" or black | Another program has it (Zoom, Teams, an old panel). Close that program. |
| It does not hear you | Pick another microphone (Stop, change, Start). The live transcript shows what it heard. |
| The panel does not open | Open <http://127.0.0.1:8090> by hand. |
| Something is stuck | Close the Terminal window, run `scripts/stop-demo.sh`, double-click again. |

`./CandyTron.command --check` only runs the check, without starting anything.

| Model | Size | Needed for | Where it comes from |
|---|---|---|---|
| `gemma4:latest` (Ollama) | ~10 GB | always: the brain | `ollama pull gemma4:latest` |
| Whisper large-v3-turbo (MLX) | ~3 GB | hearing, when the panel's ear is *whisper* (default) | HuggingFace, downloaded by `setup.sh` |
| InsightFace `buffalo_l` | ~300 MB | recognising faces | downloaded by `setup.sh` |
| Piper voices | ~500 MB | speech when the voice server is off | `setup.sh` (`face/download_models.py`) |
| YOLO `best-m.pt` | 40 MB | the real table camera (not the simulator) | `models/candytron-yolo11m-17cls.pt` in [candy-dataset](https://github.com/joakimeriksson/candy-dataset); `setup.sh` clones it next to this repo and copies it |
| Kokoro, Swedish voices, voice id | ~3 GB | the nicer voices (kokoro-voice-server) | HuggingFace, on the voice server's first start |
| VoxCPM2 + Klara/Viktor clips | ~6 GB | the expressive voices (optional) | HuggingFace, plus clips from the `swedish-kokoro` checkout |

The sections below are for running parts by hand.

### Setup (one command)

```bash
scripts/setup.sh
```

Idempotent — installs/verifies `uv`, `portaudio`, Ollama + `gemma4:latest`
(audio-capable: it is the chat model *and* the speech-to-text model), syncs the
three uv projects (`candytron_mcp`, `mcpclient_speech`, `face`), downloads the
Piper voices (offline fallback), clones and syncs
[kokoro-voice-server](https://github.com/joakimeriksson/kokoro-voice-server)
as a sibling checkout (`../kokoro-voice-server`, override with
`KOKORO_VOICE_SERVER_DIR`), and warms the InsightFace face model.

It also downloads the Whisper model and fetches the YOLO candy model
`candytron_mcp/models/best-m.pt`, which is not in this repo: it is
`models/candytron-yolo11m-17cls.pt` in
[candy-dataset](https://github.com/joakimeriksson/candy-dataset), cloned to
`../candy-yolo11-dataset` (or set `CANDY_YOLO_WEIGHTS`). It ends with the same
check as `./CandyTron.command --check`.

### Run

```bash
scripts/start-candytron.sh --sim                       # simulated robot + camera
scripts/start-candytron.sh --robot-ip 10.10.10.10      # real Niryo Ned 2 + table camera
```

`start-candytron.sh` brings up the whole stack in order — Ollama, the
kokoro-voice-server on `:8880` (left alone if one is already running; TTS
falls back to Piper if it isn't available), `candytron_mcp` on `:7999`, then
the CandyTron eye/speech client — and Ctrl-C stops what it started.
`scripts/start-demo.sh` is the same as `--sim`; `scripts/stop-demo.sh` kills stragglers
(`--all` also stops the voice server).

`--sim` runs a **simulated table**: real candy pictures on a drawn board, the
real YOLO vision on it, and a simulated Ned2 arm (drawn from above) that really moves the candy. Watch
it at <http://127.0.0.1:7999/sim> or in the control panel; see
[candytron_mcp/README.md](candytron_mcp/README.md#simulated-table-no-robot-no-camera).

Options: `--robot-ip IP` (or `$NIRYO_IP`), `--robot-camera N` for the table
camera, `--simulate-robot` / `--simulate-camera` individually,
`--no-voice-server`, `--face-agent` to use the face agent as the client.
Anything else goes to the client, e.g. `--camera` (people camera), `--mic N`,
`--debug-audio`.

**Cameras are picked by name, not index.** An iPhone waking up as a Continuity
Camera renumbers every index — and when it is idle it streams black frames, so
the demo looks broken. Both `--camera` and `--robot-camera` therefore accept
part of a device name, which does not move:

```bash
scripts/start-candytron.sh --robot-camera brio --camera macbook
```

`mcpclient_speech/config.toml` defaults the people camera to `"macbook"` (the
built-in laptop camera). `-l` lists cameras with their names, `-m` the
microphones. A named device that turns out to be black is skipped and the next
match is tried.

**Direct audio** — `--direct-audio` (or `direct_audio = true` under `[llm]` in
`mcpclient_speech/config.toml`) sends the captured speech straight into gemma4:
one call does hearing + persona + live candy scene + tool calls (≈0.4 s per turn
vs ≈1 s for the STT→text path). The transcript for the history/log is produced
in the background. The classic two-step path remains the default.

The eye window can show an audio debug panel — VU meters (mic level, VAD
probability, end-of-utterance countdown) and separate in/out oscilloscopes.
Toggle it with `[debug] audio_panel` in `mcpclient_speech/config.toml` or
force it on with `--debug-audio`.

### Voice identity (who is actually talking)

With the voice server started with `--speaker ecapa` (the launcher does this),
every utterance also gets a **speaker embedding**, matched on this machine
against the visitor in focus. Once a visitor has spoken once, a sentence that
is clearly someone else's voice is dropped instead of answered — the crowd
problem the noise gate only halves. Decisions are only made on clips of about
two seconds or more; shorter ones, an unknown voice, or a server without the
endpoint all fail open (the robot keeps answering).

Privacy, by construction:

- The voice server keeps no audio and no identities; it returns a vector and
  forgets the clip. All matching happens in the client.
- Nothing is written to disk by default. Voiceprints are biometric data, so
  the store lives in memory and dies with the process.
- `persist_named = true` in `[voice_id]` keeps voices in
  `mcpclient_speech/known_voices/` (gitignored) — and only for people who
  gave a name, never provisional visitors. `scripts/stop-demo.sh --purge` deletes it.
- Everything runs on `127.0.0.1`; no audio, embedding or transcript leaves
  the machine. The speaker model is fetched once from HuggingFace into the
  local cache; set `HF_HUB_OFFLINE=1` for a guaranteed no-network run.

Thresholds in `[voice_id]` (`confirm`, `reject`, `min_seconds`) were
calibrated on the synthetic Kokoro voices; expect to loosen `confirm` a little
after a session in a real room. Face enrolments are a separate, older store
(`face/known_faces/`) and are still written to disk by the tracker.

### Run with the Face Agent

Alternatively, drive CandyTron from the face agent — it recognizes and
remembers people, and adopts the server's CandyTron persona, name, and
init/exit lifecycle via `--service-server`:

```bash
cd candytron_mcp && uv run candytron_mcp.py --simulate-robot --simulate-camera --port 7999
cd face && uv run agent.py --llm-model gemma4 --service-server http://127.0.0.1:7999/sse
```

The standalone face agent (camera + conversation, no robot) is documented in
[face/README.md](face/README.md).

### Real robot, by hand

The same thing `start-candytron.sh` does, step by step:

```bash
cd ../kokoro-voice-server && uv run python voice_server.py --engine kokoro-svml --voice Greta --port 8880 --whisper base
cd candytron_mcp && uv run candytron_mcp.py --port 7999 --robot-ip 10.10.10.10   # add --camera N for the table camera
cd mcpclient_speech && uv run mcpclient_speech_face.py --server http://127.0.0.1:7999/sse
```

## Other MCP examples

This repository started as example code for MCP servers and agents. Besides
CandyTron it has:

- [`mcpclient_text/`](mcpclient_text/README.md): a text chat client for any FastMCP server.
- [`mcpscreen/`](mcpscreen/README.md): an MCP server that serves screenshots.
- [`mcpwebcam/`](mcpwebcam/README.md): an MCP server that serves and analyses webcam pictures.
- [`xledplus_mcp/`](xledplus_mcp/README.md): an MCP server that controls a Twinkly LED string.
- `dirigera/`: home automation through the IKEA Dirigera hub (below).

### Dirigera
Dirigera is MCP and Agents for home automation via the IKEA dirigera hub.

#### Installation
You will need a Dirigera Hub and then use the dirigera library to get a token.



```bash
pip install dirigera
```


