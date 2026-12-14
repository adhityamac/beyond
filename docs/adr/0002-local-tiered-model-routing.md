# Local-Only Tiered Model Routing by Intent and Explicit Trigger

Beyond routes everyday voice **Turns** to a `fast` (~4B) local model and escalates to a `heavy` larger local model only for specific high-complexity tool groups (e.g., `coding`, deep `knowledge` synthesis) or explicit user requests, with no cloud API fallback and no automatic retry-on-failure.

## Considered Options

- **Retry-on-failure**: Run every **Turn** on `fast` first and re-run on `heavy` if it fails. Rejected because it doubles latency on hard turns and causes frequent VRAM model swaps on 6–8 GB GPUs.
- **Cloud API fallback**: Escalate hard turns to a remote commercial LLM. Rejected to preserve Beyond's local-first, zero-mandatory-cloud privacy invariant.

## Consequences

- `agent/router.py` (or a sibling model-tier selector) determines the **Model Tier** up front based on routed tool groups, explicit user intent, and the active **VRAM Profile**.
- On `standard` (6–8 GB) **VRAM Profiles**, `heavy` escalation is constrained or requires explicit model-swap budget.
