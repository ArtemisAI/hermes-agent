# Claude-Mem MemoryProvider for Hermes Agent

This directory contains a Hermes `MemoryProvider` plugin that connects Hermes to the pi-mem (claude-mem) worker API on `localhost:37777`.

## What it does

- Initializes a pi-mem session on Hermes `initialize()`
- Injects cross-session context via `prefetch()` using `/api/context/inject`
- Stores Hermes memory writes/delegations as observations
- Triggers summarization on pre-compression and completes on session end
- Exposes Hermes tools:
  - `memory_search` (semantic recall via `/api/search`)
  - `record_observation` (manual observation fallback)

## Tool observation workaround

Hermes does not provide per-tool lifecycle hooks. This provider uses two fallback paths:

1. `sync_turn()` parses assistant text for tool-call patterns and records inferred observations.
2. `record_observation` lets the model explicitly submit important outcomes.

## Installation (Hermes host)

Copy this plugin into Hermes:

```bash
mkdir -p ~/.hermes/hermes-agent/plugins/memory/claude-mem
cp -R plugins/memory/claude-mem/* ~/.hermes/hermes-agent/plugins/memory/claude-mem/
```

Enable it in `~/.hermes/config.yaml`:

```yaml
memory:
  memory_enabled: true
  user_profile_enabled: true
  provider: claude-mem
```

Optional environment variables:

- `CLAUDE_MEM_HOST` (default `127.0.0.1`)
- `CLAUDE_MEM_PORT` (default `37777`)