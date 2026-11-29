# Local AI over LAN: Ollama on a second machine

This fork runs the robot's chat LLM on an Ollama daemon elsewhere on the
LAN (for example a MacBook), with no provider key and no internet. STT
(faster-whisper) and TTS (Supertone) stay on the robot; only the chat
model moves.

Two environment switches extend the local model beyond plain chat. Both
default off, so an install that sets neither runs exactly the upstream
code:

- `PIB_LOCAL_TOOL_LOOP=1` - a Direct turn on the on-device model offers
  the MCP tools (motors, poses, programs, scene) and loops until the
  model answers. Transport: the OpenAI-compatible
  `/v1/chat/completions` on `PIB_OLLAMA_BASE_URL`
  (`voice_assistant/local_tool_loop.py`).
- `PIB_LOCAL_IMAGES=1` (default on once the loop is on) - the
  `capture_image` tool is offered; a captured frame travels to the model
  as a data-URI image part. Requires a vision-capable model behind the
  `qwen-fast` tag. Set `0` for a text-only model.

A thinking model is handled twice: requests carry `think: false` and the
reply text is passed through `strip_reasoning`
(`pib_hermes_config/local_model.py`), so an inline chain of thought is
never spoken.

## The LLM host (for example the MacBook)

1. Install Ollama.
2. Build the model tag. The name `qwen-fast` is pinned by the backend;
   the weights behind it are free:

   ```dockerfile
   FROM qwen3.6:35b-a3b
   PARAMETER num_ctx 8192
   PARAMETER num_predict 512
   PARAMETER temperature 0.5
   PARAMETER top_p 0.9
   SYSTEM "Du antwortest nur auf Deutsch. Antworte extrem knapp und direkt. Keine Füllwörter, keine Floskeln und keine Höflichkeitsformeln. Keine Einleitung und kein Abschied. Nur die gefragte Antwort."
   ```

   ```bash
   ollama create qwen-fast -f Modelfile
   ```

   Images consume context: with `PIB_LOCAL_IMAGES=1`, raise `num_ctx`
   when frames should be discussed in longer turns.
3. Reachable on the LAN: `launchctl setenv OLLAMA_HOST 0.0.0.0`, restart
   the Ollama app (or `OLLAMA_HOST=0.0.0.0:11434 ollama serve`). There is
   no auth on that port; trusted-LAN only.
4. Give the host a stable address (DHCP reservation or `name.local`).

## The robot

`docker-compose.override.yml` next to `docker-compose.yaml` (the
checkout at `/home/pib/app/pib-backend`). The file is untracked;
`update-pib` does `git pull --ff-only` and merges it automatically:

```yaml
services:
  flask-app:
    environment:
      - PIB_OLLAMA_BASE_URL=http://your-mac.local:11434
  ros-voice-assistant:
    environment:
      - PIB_OLLAMA_BASE_URL=http://your-mac.local:11434
      - PIB_LOCAL_TOOL_LOOP=1
      - PIB_LOCAL_IMAGES=1
```

Apply with `sudo docker compose --profile all up -d`, then set each
personality in Cerebra to the model **Local (qwen-fast)** and the channel
**Direct**.

No Ollama is needed on the Pi itself; on 4 GiB variants the setup script
skips it anyway.

## Verify

```bash
curl http://your-mac.local:11434/api/tags        # from the Pi; must list qwen-fast
docker logs ros-voice-assistant 2>&1 | grep "local tool loop"
```

The health indicator of the local model in Cerebra is driven by the same
tags probe. With the tool loop on, a turn that uses a tool logs
`local tool loop chat=... images=...` and the tool trace appears in the
chat like on a Gemini tool turn.

## Limits

- The Smart (Hermes) channel is untouched; it still needs its own
  provider credential. All-local means the Direct channel.
- `vision_analyze` (the Smart-channel skill) is not part of this path;
  image understanding happens through `capture_image` in the Direct tool
  loop.
- Live duplex voice (Gemini Live / pib.Cloud stream) remains cloud-only.
- When the LLM host is unreachable, turns on the local model fail; there
  is no cloud fallback.
