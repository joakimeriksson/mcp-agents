#!/usr/bin/env bash
# Start the full CandyTron 4000 stack and connect to the robot:
#   1. kokoro-voice-server on :8880 (skipped if one is already running)
#   2. candytron_mcp on :7999 — real Niryo Ned 2 + table camera, or simulated
#   3. mcpclient_speech_face (the CandyTron eye + face/speech client)
#
# Usage:
#   scripts/start-candytron.sh --sim                         # simulated robot + camera
#   scripts/start-candytron.sh --robot-ip 10.10.10.10        # real robot
#   scripts/start-candytron.sh --robot-ip 10.10.10.10 --robot-camera 1 --camera 0
#
# Options (everything else is passed through to the client, e.g. --camera N,
# --mic N, --llm-model, --debug-audio):
#   --sim                   simulate robot AND camera (no hardware)
#   --simulate-robot        simulate only the arm (real table camera)
#   --simulate-camera       simulate only the camera (real arm)
#   --robot-ip IP           Niryo Ned 2 address (default $NIRYO_IP or 10.10.10.10)
#   --robot-camera N        camera index for the TABLE camera (candytron_mcp)
#   --loose-pick            let the arm pick candy lying OUTSIDE the boxes (test first!)
#   --no-voice-server       don't start kokoro-voice-server (Piper only)
#   --face-agent            use face/agent.py (person memory, direct-audio capable)
#                           instead of mcpclient_speech_face as the client
#
# Run scripts/setup.sh once first. Ctrl-C stops everything this script started
# (a voice server that was already running is left alone).
# CANDYTRON_KEEP_VOICE_SERVER=1 (set by launch-candytron.sh) starts the voice
# server detached so it survives a restart of the rest of the stack.

set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
VOICE_DIR="${KOKORO_VOICE_SERVER_DIR:-$ROOT/../kokoro-voice-server}"
VOICE_PORT="${VOICE_PORT:-8880}"
VOICE_LANGS="${VOICE_LANGS:-sv,en,de,fr,es,it}"
VOICE_DEFAULT="${VOICE_DEFAULT:-Klara}"
# Expressive VoxCPM2 voices (styled lines + thinking fillers), cloned from
# these reference clips. A voice is only enabled if its clip exists.
VOX_REFS="${VOX_REFS_DIR:-$ROOT/../swedish-kokoro/data-gen/refs}"
VOX_VOICES=("Klara=$VOX_REFS/vox_female_ref.wav" "Viktor=$VOX_REFS/vox_male2_ref.wav")
# Extra Swedish voice packs not (yet) on HuggingFace, e.g. the VoxCPM2-fitted
# Klara / Viktor from swedish-kokoro (docs/VOX_VOICES_PLAN.md).
EXTRA_VOICES="${KOKORO_SV_EXTRA_VOICES:-$ROOT/../swedish-kokoro/data-gen/fitted_voices/extra}"
PORT=7999
LOG_DIR="${CANDYTRON_LOG_DIR:-/tmp}"
# Session transcript (JSONL) of every turn, tool call and VAD capture. On by
# default: after the first fair we had no record of what actually happened.
SESSION_LOG_DIR="${CANDYTRON_SESSION_LOG_DIR:-$ROOT/mcpclient_speech/logs}"

SERVER_ARGS=()
CLIENT_ARGS=()
START_VOICE=1
CLIENT=speech
while [[ $# -gt 0 ]]; do
    case "$1" in
        --sim)              SERVER_ARGS+=(--simulate-robot --simulate-camera); shift ;;
        --simulate-robot)   SERVER_ARGS+=(--simulate-robot); shift ;;
        --simulate-camera)  SERVER_ARGS+=(--simulate-camera); shift ;;
        --loose-pick)       SERVER_ARGS+=(--loose-pick); shift ;;
        --robot-ip)         SERVER_ARGS+=(--robot-ip "$2"); shift 2 ;;
        --robot-camera)     SERVER_ARGS+=(--camera "$2"); shift 2 ;;
        --no-voice-server)  START_VOICE=0; shift ;;
        --face-agent)       CLIENT=face; shift ;;
        -h|--help)          sed -n '2,27p' "$0"; exit 0 ;;
        *)                  CLIENT_ARGS+=("$1"); shift ;;
    esac
done

STARTED=()
cleanup() {
    echo
    for pid in "${STARTED[@]:-}"; do
        [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null && { echo "[candytron] stopping pid $pid"; kill "$pid" 2>/dev/null || true; }
    done
    wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

up() { curl -sf -m 2 -o /dev/null "$1"; }
wait_for() {  # url name seconds
    local i
    for ((i = 0; i < $3; i++)); do
        up "$1" && { echo "[candytron] $2 up"; return 0; }
        sleep 1
    done
    echo "[candytron] $2 did not come up in $3s" >&2
    return 1
}

# ---------- 0. Ollama ----------
if ! up http://localhost:11434/api/tags; then
    echo "[candytron] Ollama not running — starting"
    nohup ollama serve >"$LOG_DIR/candytron-ollama.log" 2>&1 &
    wait_for http://localhost:11434/api/tags "ollama" 30
else
    echo "[candytron] ollama already running"
fi

# ---------- 1. Voice server ----------
if [[ $START_VOICE -eq 1 ]]; then
    if up "http://127.0.0.1:$VOICE_PORT/health"; then
        echo "[candytron] voice server already running on :$VOICE_PORT (leaving it)"
        if ! curl -sf -m 2 "http://127.0.0.1:$VOICE_PORT/health" | grep -q '"speaker":true'; then
            echo "[candytron] note: that server was started without --speaker ecapa; voice id will run fail-open (off)" >&2
        fi
    elif [[ -f "$VOICE_DIR/voice_server.py" && -d "$VOICE_DIR/.venv" ]]; then
        echo "[candytron] starting kokoro-voice-server on :$VOICE_PORT (log: $LOG_DIR/candytron-voice-server.log)"
        EXTRA_ARGS=()
        [[ -d "$EXTRA_VOICES" ]] && EXTRA_ARGS+=(--extra-voices "$EXTRA_VOICES")
        for vv in "${VOX_VOICES[@]}"; do
            if [[ -f "${vv#*=}" ]]; then
                EXTRA_ARGS+=(--vox-voice "$vv")
            else
                echo "[candytron] note: no reference clip ${vv#*=} - VoxCPM2 voice ${vv%%=*} disabled" >&2
            fi
        done
        if [[ "${CANDYTRON_KEEP_VOICE_SERVER:-0}" == 1 ]]; then
            set -m   # own process group: a Ctrl-C / stop of the stack doesn't reach it
        fi
        (cd "$VOICE_DIR" && PYTORCH_ENABLE_MPS_FALLBACK=1 exec uv run python voice_server.py \
            --engine kokoro-svml --voice "$VOICE_DEFAULT" --port "$VOICE_PORT" --langs "$VOICE_LANGS" \
            --whisper base --speaker ecapa \
            ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}) \
            >"$LOG_DIR/candytron-voice-server.log" 2>&1 &
        VOICE_PID=$!
        if [[ "${CANDYTRON_KEEP_VOICE_SERVER:-0}" == 1 ]]; then
            set +m
            disown "$VOICE_PID"
            echo "[candytron] voice server pid $VOICE_PID runs detached (kept when the stack stops)"
        else
            STARTED+=("$VOICE_PID")
        fi
        # cold start loads Kokoro + Whisper (+ VoxCPM2 and its fillers in the
        # background): allow a few minutes
        wait_for "http://127.0.0.1:$VOICE_PORT/health" "voice server" 300 || {
            echo "[candytron] continuing with Piper voices only" >&2
        }
    else
        echo "[candytron] kokoro-voice-server not set up at $VOICE_DIR (run scripts/setup.sh) — Piper voices only" >&2
    fi
fi

# ---------- 2. candytron_mcp ----------
if nc -z 127.0.0.1 "$PORT" 2>/dev/null; then
    echo "[candytron] something already listens on :$PORT — stop it first (scripts/stop-demo.sh)" >&2
    exit 1
fi
echo "[candytron] starting candytron_mcp on :$PORT ${SERVER_ARGS[*]:-(real robot + camera)}"
(cd "$ROOT/candytron_mcp" && exec uv run candytron_mcp.py --port "$PORT" ${SERVER_ARGS[@]+"${SERVER_ARGS[@]}"}) &
SERVER_PID=$!
STARTED+=("$SERVER_PID")
# Calibration waits for a person to put 4 candies in the corners, so there is
# no timeout: wait as long as candytron_mcp is alive (it prints its progress).
until nc -z 127.0.0.1 "$PORT" 2>/dev/null; do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[candytron] candytron_mcp exited before becoming ready (robot/camera problem?)" >&2
        exit 1
    fi
    sleep 0.5
done
nc -z 127.0.0.1 "$PORT" 2>/dev/null || { echo "[candytron] candytron_mcp never opened :$PORT" >&2; exit 1; }
echo "[candytron] candytron_mcp up"

# ---------- 3. Client ----------
if [[ $CLIENT == face ]]; then
    echo "[candytron] starting face agent (--service-server)"
    (cd "$ROOT/face" && exec uv run agent.py --llm-model gemma4:latest \
        --service-server "http://127.0.0.1:$PORT/sse" ${CLIENT_ARGS[@]+"${CLIENT_ARGS[@]}"}) &
else
    echo "[candytron] starting mcpclient_speech_face"
    (cd "$ROOT/mcpclient_speech" && exec uv run mcpclient_speech_face.py \
        --server "http://127.0.0.1:$PORT/sse" --log-dir "$SESSION_LOG_DIR" \
        ${CLIENT_ARGS[@]+"${CLIENT_ARGS[@]}"}) &
fi
CLIENT_PID=$!
STARTED+=("$CLIENT_PID")

# Foreground-wait on the client; the trap stops the rest.
wait "$CLIENT_PID"
