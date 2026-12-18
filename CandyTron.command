#!/usr/bin/env bash
# CandyTron 4000 -- double-click this file in Finder to start everything.
#
#   1. It checks that everything is installed and downloaded, and says what is
#      missing and how to get it. If something needed is missing it offers to
#      run scripts/setup.sh.
#   2. It opens the control panel in the browser: http://127.0.0.1:8090
#      Pick "simulated" or the real robot and cameras there, press Start.
#   3. To stop everything: close this window (Stop in the panel only pauses).
#
# From a terminal:
#   ./CandyTron.command           check, then start
#   ./CandyTron.command --check   only check (exit 1 if something needed is missing)
#   ./CandyTron.command --sim     check, then start with the simulator preselected
#                                 (other options go to the panel too)
set -uo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
PANEL_URL="http://127.0.0.1:8090"
VOICE_DIR="${KOKORO_VOICE_SERVER_DIR:-$(dirname "$ROOT")/kokoro-voice-server}"
SWEDISH_KOKORO="${SWEDISH_KOKORO_DIR:-$(dirname "$ROOT")/swedish-kokoro}"
VOX_REFS="${VOX_REFS_DIR:-$SWEDISH_KOKORO/data-gen/refs}"
EXTRA_VOICES="${KOKORO_SV_EXTRA_VOICES:-$SWEDISH_KOKORO/data-gen/fitted_voices/extra}"
OLLAMA_MODEL="${OLLAMA_MODEL:-gemma4:latest}"
YOLO="$ROOT/candytron_mcp/models/best-m.pt"
YOLO_REPO="https://github.com/joakimeriksson/candy-dataset"
YOLO_SRC="${CANDY_YOLO_WEIGHTS:-$(dirname "$ROOT")/candy-yolo11-dataset/models/candytron-yolo11m-17cls.pt}"
HF="${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}"

if [[ -t 1 ]]; then G=$'\e[32m'; R=$'\e[31m'; Y=$'\e[33m'; B=$'\e[1m'; N=$'\e[0m'; else G= R= Y= B= N=; fi
ok()   { printf "  ${G}OK${N}       %s\n" "$1"; }
miss() { printf "  ${R}MISSING${N}  %s\n" "$1"; [[ -n "${2:-}" ]] && printf "           -> %s\n" "$2"; }
note() { printf "  ${Y}NOTE${N}     %s\n" "$1"; [[ -n "${2:-}" ]] && printf "           -> %s\n" "$2"; }
have() { command -v "$1" >/dev/null 2>&1; }
# A HuggingFace model is downloaded when its cache has at least one snapshot file.
hf_has() { [[ -n "$(find "$HF/models--${1//\//--}/snapshots" -type f -o -type l 2>/dev/null | head -1)" ]]; }

check() {
    core_missing=0; real_missing=0; voice_missing=0
    echo "${B}CandyTron 4000 -- checking what is installed${N}"
    echo; echo "${B}Basics${N}"
    if have uv; then ok "uv $(uv --version 2>/dev/null | awk '{print $2}')"
    else miss "uv (runs all the Python parts)" "brew install uv   (or scripts/setup.sh)"; core_missing=1; fi
    if have ollama; then
        if curl -sf -m 3 http://localhost:11434/api/tags >/dev/null; then
            if curl -sf -m 3 http://localhost:11434/api/tags | grep -q "\"name\":\"$OLLAMA_MODEL\""; then
                ok "Ollama running, $OLLAMA_MODEL downloaded (the brain + hearing)"
            else
                miss "Ollama model $OLLAMA_MODEL (the brain, ~10 GB)" "ollama pull $OLLAMA_MODEL"; core_missing=1
            fi
        elif ollama list 2>/dev/null | awk '{print $1}' | grep -qx "$OLLAMA_MODEL"; then
            ok "$OLLAMA_MODEL downloaded (Ollama not running now; started automatically)"
        else
            miss "Ollama model $OLLAMA_MODEL (could not check: Ollama is not running)" \
                 "ollama serve &   then   ollama pull $OLLAMA_MODEL"; core_missing=1
        fi
    else
        miss "Ollama (runs the gemma4 model)" "install from https://ollama.com  (or: brew install ollama)"; core_missing=1
    fi
    if have brew; then
        if brew list --versions portaudio >/dev/null 2>&1; then ok "portaudio (microphone access)"
        else miss "portaudio (needed by the microphone code)" "brew install portaudio"; core_missing=1; fi
    fi

    echo; echo "${B}Python environments${N}"
    for d in candytron_mcp mcpclient_speech face; do
        if [[ -x "$ROOT/$d/.venv/bin/python" ]]; then ok "$d"
        else miss "$d (Python packages not installed)" "scripts/setup.sh   (or: cd $d && uv sync)"; core_missing=1; fi
    done

    echo; echo "${B}Models${N}"
    # Piper: the offline voice for every language (fallback when the voice server is off)
    if [[ -x "$ROOT/face/.venv/bin/python" ]]; then
        piper_missing=$(cd "$ROOT/face" && .venv/bin/python -c 'import os; from languages_config import get_language_models as g; print(" ".join(m for m in g().values() if not (os.path.isfile(f"piper_models/{m}.onnx") and os.path.isfile(f"piper_models/{m}.onnx.json"))))' 2>/dev/null || echo "(could not list them)")
        if [[ -z "$piper_missing" ]]; then ok "Piper voices (offline speech, every language)"
        else miss "Piper voices: $piper_missing" "cd face && uv run download_models.py"; core_missing=1; fi
    fi
    if compgen -G "$HOME/.insightface/models/buffalo_l/*.onnx" >/dev/null; then
        ok "Face recognition model (InsightFace buffalo_l)"
    else
        miss "Face recognition model (InsightFace buffalo_l, ~300 MB)" \
             "scripts/setup.sh downloads it (or it downloads on the first start, which then takes long)"
        core_missing=1
    fi
    # The panel's choice (default whisper) wins over config.toml.
    ear=$(grep -o '"ear": *"[a-z0-9]*"' "$HOME/.config/candytron/launcher.json" 2>/dev/null | sed -E 's/.*"([a-z0-9]*)"$/\1/')
    [[ -n "$ear" ]] || ear=$(grep -E '^[[:space:]]*ear[[:space:]]*=' "$ROOT/mcpclient_speech/config.toml" 2>/dev/null \
                            | head -1 | sed -E 's/^[^=]*=[[:space:]]*"?([a-z0-9]+).*/\1/')
    [[ -n "$ear" ]] || ear=whisper
    lid="${CANDYTRON_LID_MODEL:-mlx-community/whisper-large-v3-turbo}"
    if [[ "$ear" == "whisper" ]]; then
        if hf_has "$lid"; then ok "Speech recognition: Whisper ($lid)"
        else miss "Speech recognition: Whisper $lid (~3 GB)" \
                  "cd face && uv run python -c \"from huggingface_hub import snapshot_download as s; s('$lid')\""
             core_missing=1; fi
    else
        ok "Speech recognition: gemma4 hears directly (ear = \"${ear:-gemma4}\")"
    fi
    if [[ -f "$YOLO" ]] && (( $(stat -f %z "$YOLO" 2>/dev/null || echo 0) > 1000000 )); then
        ok "Candy recognition (YOLO): candytron_mcp/models/best-m.pt"
    else
        real_missing=1
        if [[ -f "$YOLO_SRC" ]]; then
            miss "Candy recognition (YOLO) -- needed for the real table camera" \
                 "mkdir -p candytron_mcp/models && cp \"$YOLO_SRC\" \"$YOLO\""
        else
            miss "Candy recognition (YOLO) -- needed for the real table camera (the simulator then skips YOLO)" \
                 "git clone $YOLO_REPO ../candy-yolo11-dataset && scripts/setup.sh   (copies models/candytron-yolo11m-17cls.pt)"
        fi
    fi

    echo; echo "${B}Voices (kokoro-voice-server: Swedish Klara & co.; without it Piper speaks)${N}"
    if [[ -f "$VOICE_DIR/voice_server.py" && -x "$VOICE_DIR/.venv/bin/python" ]]; then
        ok "kokoro-voice-server at $VOICE_DIR"
        for m in "hexgrad/Kokoro-82M:Kokoro base voices" "Joakim/kokoro-sv-voices:Swedish voices" \
                 "Systran/faster-whisper-base:its speech recogniser" \
                 "speechbrain/spkrec-ecapa-voxceleb:who-is-talking (voice id)"; do
            if hf_has "${m%%:*}"; then ok "  ${m#*:} (${m%%:*})"
            else note "  ${m#*:} (${m%%:*}) not downloaded yet" "downloads on the voice server's first start (needs internet, takes a few minutes)"; voice_missing=1; fi
        done
        vox=0
        for f in vox_female_ref.wav vox_male2_ref.wav; do [[ -f "$VOX_REFS/$f" ]] && vox=$((vox + 1)); done
        if (( vox == 2 )); then
            if hf_has mlx-community/VoxCPM2-8bit; then ok "  Expressive voices Klara/Viktor (VoxCPM2 + reference clips)"
            else note "  Expressive voices: VoxCPM2-8bit not downloaded yet" "downloads on the voice server's first start (~6 GB)"; fi
        else
            note "  Expressive voices Klara/Viktor off: no reference clips in $VOX_REFS" \
                 "they live in the swedish-kokoro checkout (data-gen/refs); plain Kokoro voices are used instead"
        fi
        [[ -d "$EXTRA_VOICES" ]] || note "  Extra Swedish voice pack not found ($EXTRA_VOICES)" "optional; from the swedish-kokoro checkout"
    else
        note "kokoro-voice-server not installed at $VOICE_DIR -- the robot speaks with Piper instead" \
             "scripts/setup.sh  (clones github.com/joakimeriksson/kokoro-voice-server next to this repo)"
        voice_missing=1
    fi

    echo
    echo "${B}Summary${N}"
    if (( core_missing )); then
        echo "  ${R}Not ready${N}: fix the MISSING lines above (scripts/setup.sh fixes most of them)."
    else
        echo "  ${G}Simulated demo: ready${N}"
        if (( real_missing )); then echo "  ${R}Real robot + table camera: needs the YOLO model${N} (see above)"
        else echo "  ${G}Real robot + table camera: ready${N} (robot and cameras are checked in the panel)"; fi
        (( voice_missing )) && echo "  ${Y}Voices: Piper, or Kokoro after its first-start download${N}" \
                            || echo "  ${G}Voices: Kokoro (Swedish Klara & co.)${N}"
    fi
}

pause() { [[ -t 0 ]] && read -r -p "Press Return to close." _; }

if [[ "${1:-}" == "--check" ]]; then
    check
    exit "$core_missing"
fi

# Already running (double-clicked twice)? Just show the panel again.
if curl -s -m 2 -o /dev/null "$PANEL_URL/api/state"; then
    echo "The control panel is already running -- opening $PANEL_URL"
    open "$PANEL_URL"
    exit 0
fi

check
if (( core_missing )); then
    echo
    ans=y
    [[ -t 0 ]] && read -r -p "Run scripts/setup.sh now to install what is missing? It can take a while. [Y/n] " ans
    if [[ "${ans:-y}" =~ ^[Yy]?$ ]]; then
        scripts/setup.sh || { echo; echo "${R}Setup failed${N} -- see the messages above."; pause; exit 1; }
        echo; check
    fi
    if (( core_missing )); then
        echo; echo "${R}Cannot start yet${N}: fix the MISSING lines above, then start again."
        pause; exit 1
    fi
fi

echo
echo "${B}Opening the control panel: $PANEL_URL${N}"
echo "  1. Choose simulated or real robot, the cameras and the microphone"
echo "  2. Press Start, wait for READY, say hello!"
echo "  Close this window to stop everything."
echo
scripts/launch-candytron.sh "$@"
status=$?
if (( status != 0 )); then
    echo
    echo "${R}The control panel stopped with an error${N} (exit $status) -- see above."
    pause
fi
exit $status
