# TRAC Phase 1.1: always-listening wake/trigger-word voice-command

Phase1.1 for the thesis prototype TRAC, a person-followign robotic tool carrier. This will run
on a computer (not exclusive to raspberry pi) with a microphone to always listen and wait for the word
TRAC, then wait and listen for a pre-defined command like a voice assistant to show the voice command 
feature to be implemented in TRAC

> **Visual report simulation only.**

## What Phase 1.1 does

- Continuously monitors audio via Vosk offline speech recognition
- Listens for a single valid command within (default 4 s)
- Maps commands to structured system intents
- Simulates robot state transitions
- Logs every interaction, test trial, and false-wake event to structured CSV files

| Say after the wake word | Intent | Simulated result | State |
|---|---|---|---|
| "follow" | `FOLLOW_REQUEST` | Follow mode requested| `FOLLOW_REQUESTED` |
| "stop" | `SAFE_STOP_REQUEST` | Zero-velocity command simulated. | `PAUSED` |
| "engine tools" | `SELECT_ENGINE_TOOLS` | Engine Service compartment selected. | `ACCESS_PENDING` |
| "chassis tools" | `SELECT_CHASSIS_TOOLS` | Chassis Service compartment selected. | `ACCESS_PENDING` |
| "electrical tools" | `SELECT_ELECTRICAL_TOOLS` | Electrical Service compartment selected. | `ACCESS_PENDING` |
| "tool status" | `QUERY_TOOL_STATUS` | Pretend there is tools rn | unchanged |
| "cancel" | `CANCEL_PENDING_ACTION` | Pending request cancelled. | `PAUSED` if a stop was requested, else `STANDBY` |

## Setup

```bash
python scripts/download_model.py       # small English Vosk model (~40 MB) into models/
```

Manual alternative: download `vosk-model-small-en-us-0.15` from https://alphacephei.com/vosk/models, unzip, and place
the folder at `models/vosk-model-small-en-us-0.15`. After this everything runs offline.

## Limitations

- "Track" is an ordinary English word, so expect some false-positive in conversation
  Raise `cooldown_ms`/`debounce_ms`, set `use_partial_results: false`
- The wake stage keeps a speech recognizer running continuously -> which uses some CPU/battery.
- No noise suppression
- Hot-plug detection is best-effort
