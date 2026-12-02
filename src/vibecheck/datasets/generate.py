"""Model generation for the generated sets (spec 02): greedy, thinking off, no edits."""

from __future__ import annotations

GEN_BATCH = 16  # prompts per generate call; fixed so outputs are the same on every run


def generate_replies(backend, chats: list[list[dict]], max_new_tokens: int) -> list[str]:
    """One greedy Assistant reply per chat (list of messages), in input order."""
    prompts = [backend.build_prompt(messages) for messages in chats]
    out: list[str] = []
    for i in range(0, len(prompts), GEN_BATCH):
        out.extend(backend.generate(prompts[i : i + GEN_BATCH], max_new_tokens=max_new_tokens))
    return out
