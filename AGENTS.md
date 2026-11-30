# AGENTS.md

Working notes for coding agents on this repository. The canonical
installation target is a Raspberry Pi OS device, user `pib`, checkout at
`/home/pib/app/pib-backend`; `setup/setup-pib.sh` installs and
`setup/update-pib.sh` updates via `git pull --ff-only origin main` and
`docker compose` (no `-f`, so an untracked `docker-compose.override.yml`
next to `docker-compose.yaml` is auto-merged and survives updates).

## Repository map

| Path | Meaning |
|---|---|
| `pib_api/flask` | Cerebra REST API (Flask + SQLAlchemy + marshmallow) |
| `pib_hermes_config/` | Shared config used by API and voice assistant (`local_model.py` is the on-device model client) |
| `pib_mcp_server/` | Local MCP tool server (motors, poses, programs, scene, `capture_image`) |
| `ros_packages/voice_assistant/` | Voice chat node: STT, TTS, chat dispatch, tool loops |
| `public_api_client/` | Typed client of the public API (used by voice node and others) |
| `pib_memory/` | Local SQLite memory (never cloud) |
| `models/manifest.yaml` | OAK-D camera NN blobs (compiled, run on the camera; not LLMs) |
| `setup/` | Install/update scripts, `setup/ollama/Modelfile` (qwen-fast) |
| `docs/runbooks/` | Operational deep dives; read before touching an area |

## Chat architecture (as of the local-ai fork)

- A personality has a **channel** (`smart` = Hermes CLI agent on the host,
  `direct` = backend's own completion) and a **model** from the catalogue
  in `pib_api/flask/provider_registry.py`. Default model is pib.Cloud
  (paid). Cloud providers need keys from the Flask key store.
- The **on-device model** is `qwen-fast` on an Ollama daemon, reached via
  `PIB_OLLAMA_BASE_URL` (compose default `http://host.docker.internal:11434`,
  so the daemon must bind non-loopback). No key, no internet. Its tag name
  is pinned (`API_NAME` in `pib_hermes_config/local_model.py`); the weights
  behind the tag are free (Pi: qwen2.5:1.5b; a LAN host may serve anything).
  Ollama is only installed by setup on 8 GiB variants (pib5edu/advanced/museum).
- **STT**: faster-whisper small int8 on the Pi (`/data/voice/models/whisper/`).
  **TTS**: Supertone supertonic-3 ONNX (`/data/voice/models/supertone/`).
  Wake word is transcript-based. All local.
- **Vision, two layers**: perception runs as blobs on the OAK-D itself
  (manifest above; fully local). Image *understanding* in chat is separate:
  upstream it is cloud-only. The Direct tool loop
  (`ros_packages/voice_assistant/voice_assistant/direct_tool_loop.py`) is
  pinned to Gemini 3.8 Flash via `generativelanguage.googleapis.com`
  (`PINNED_PROVIDER`/`PINNED_MODEL`, `supports_tool_endpoint`); the camera
  tool is `capture_image`, and a frame rides the `on_tool_image` channel,
  never the message content.
- Turn dispatch lives in `chat_hermes_mixin.py::_execute_chat_turn`:
  smart → Hermes; pib.Cloud → `pib_cloud_stream`; local → plain
  `iter_reply`; else the Gemini tool loop. Model needs a key?
  `_model_needs_provider_key` gates on the key store mode.

## Fork-specific: local tool loop (this is a fork of pib-rocks/pib-backend)

Remotes: `origin` = upstream `pib-rocks/pib-backend`, `fork` =
`zubasoft/pib-backend`. The fork's `main` carries the patches
(`local-ai` branch) so the robot's `update-pib` keeps working unchanged.
Sync recipe from this clone:

    git fetch origin && git checkout local-ai && git merge origin/main
    git push fork local-ai:main

The patch (commit e08cb93f) is fully env-gated and default-off:

- `PIB_LOCAL_TOOL_LOOP=1` on `ros-voice-assistant`: a Direct turn on the
  on-device model runs MCP tools. Transport:
  `voice_assistant/local_tool_loop.py` supplies the OpenAI-compatible
  `complete` callback to the unchanged `run_direct_turn` loop (declarations,
  executor, tracing, image channel reused).
- `PIB_LOCAL_IMAGES=1` (default on with the loop): `capture_image` is
  offered; frames travel as data-URI `image_url` parts appended as a user
  message after the tool result.
- Thinking models: requests carry `think: false`; replies pass through
  `strip_reasoning` (`pib_hermes_config/local_model.py`); a reasoning-only
  reply raises instead of speaking silence.
- The local model row keeps upstream capabilities (`offline` on,
  `images: false`) — `tests/unit/test_local_model_catalogue.py` pins
  `hasImageSupport is False`, so do not flip row flags; `allow_image` for
  the local turn comes from the env switch instead.
- LAN setup, Modelfile and compose override are documented in
  `docs/runbooks/local-ai-lan.md`. The override file on the robot carries
  `PIB_OLLAMA_BASE_URL`, `PIB_LOCAL_TOOL_LOOP`, `PIB_LOCAL_IMAGES`.

## Testing

- Canonical: `tests/run_unit_suite.sh` (Linux; pytest over
  `tests/unit` + one infrastructure file). `tests/pytest.ini` sets
  `pythonpath = ../pib_api/flask ../public_api_client`.
- Unit env: `pib_api/flask/requirements.txt` plus
  `tests/requirements-unit.txt` plus `pytest`, `httpx`, `mcp`, `black`.
  Code is black-formatted, line length 88 (`pyproject.toml`).
- On Windows the Flask app does not import (Unix-only `fcntl` etc.). A
  throwaway `fcntl.py` shim on `PYTHONPATH` plus a venv with the pinned
  deps gets the unit tests running; `tests/unit/test_chat_hermes_routing.py`
  has 3 pre-existing Windows failures (Hermes preflight/asyncio) that also
  fail on pristine `main` — not regressions.
- Style in tests: inject `opener=` into HTTP callers (see
  `local_model.iter_reply`, `local_tool_loop.openai_complete`), set up
  `sys.path` at the top of the test file (see `test_direct_tool_loop.py`).

## Gotchas and constraints

- Production modules may not carry strings that look like catalogue model
  ids (`test_production_models_are_in_the_catalogue` exempts
  `provider_probes.py` only). Never invent model ids; unconfirmed ids carry
  `# TODO(confirm id)`.
- The catalogue in `provider_registry.py` is the single source of model
  truth; DB rows are seeded from it; a personality on a removed model is
  refused, never migrated.
- Voice code changes need a container rebuild to reach the robot
  (`docker compose --profile all up --force-recreate --build -d`).
- The API is unauthenticated by design: trusted LAN only, never expose to
  the internet. Same stance applies to an Ollama daemon bound to
  `0.0.0.0`.
- Hermes (Smart channel) needs its own provider credentials in
  `~/.hermes/.env` on the host; the local-ai setup avoids it entirely
  (Direct channel, optionally install with `--direct-llm`).
