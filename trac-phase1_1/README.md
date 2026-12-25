# TRAC Phase 1.1: always-listening wake/trigger-word voice-command

Phase1.1 for the thesis prototype TRAC, a person-followign robotic tool carrier. This will run
on a computer (not exclusive to raspberry pi) with a microphone to always listen and wait for the word
TRAC, then wait and listen for a pre-defined command like a voice assistant to show the voice command 
feature to be implemented in TRAC

> **Adapter for supervisor**

## What Phase 1.1 does

- Continuously monitors audio via Vosk offline speech recognition
- Listens for a single valid command within (default 4 s)
- Maps commands to structured system intents
- Simulates robot state transitions
- Logs every interaction, test trial, and false-wake event to structured CSV files

> **OUTDATED TABLE THIS IS ONLY FOR TESTING**

| Say after the wake word | Intent | Simulated result | State |
|---|---|---|---|
| "follow" | `FOLLOW_REQUEST` | Follow mode requested| `FOLLOW_REQUESTED` |
| "stop" | `SAFE_STOP_REQUEST` | Zero-velocity command simulated. | `PAUSED` |
| "engine tools" | `SELECT_ENGINE_TOOLS` | Engine Service compartment selected. | `ACCESS_PENDING` |
| "chassis tools" | `SELECT_CHASSIS_TOOLS` | Chassis Service compartment selected. | `ACCESS_PENDING` |
| "electrical tools" | `SELECT_ELECTRICAL_TOOLS` | Electrical Service compartment selected. | `ACCESS_PENDING` |
| "tool status" | `QUERY_TOOL_STATUS` | Pretend there is tools rn | unchanged |
| "cancel" | `CANCEL_PENDING_ACTION` | Pending request cancelled. | `PAUSED` if a stop was requested, else `STANDBY` |
| "close drawer" | `CLOSE_COMPARTMENT` | Closure requested. Phase 3 confirms movement. | `PAUSED` if a stop was requested, else `STANDBY` |

## Setup

```bash
python scripts/download_model.py       # small English Vosk model (~40 MB) into models/
```

## Limitations

- "Track" is an ordinary English word, so expect some false-positive in conversation
- The wake stage keeps a speech recognizer running continuously -> which uses some CPU/battery.
- No noise suppression... YET
- Hot-plug detection is best-effort
