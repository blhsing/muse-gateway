# Agent instructions

Maintain equivalent Muse Codex and Claude adapter behavior across
muse-gateway and CopilotManager. Fixes and improvements must be implemented,
verified and pushed in both projects. Keep native authentication, transport
and protocol behavior in muse-sdk. Never copy corporate credentials,
infrastructure settings, customer data or private conversation logs here.

Use explicit structured tool/outcome validation, never infer completion from
the wording of a reply. Caller tools are run by the caller. Do not execute
model-generated commands in the gateway. Preserve per-account serialization
across configuration changes and native turns, sticky routing, and verified
conversation-prefix reuse. Never retry a possibly accepted send.

Run `python -m unittest discover -s tests -v` before committing.
