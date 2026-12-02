"""Placeholder stages for the walking skeleton (T01).

Each stub reads its upstream stage's artifact (so run order is enforced) and writes
`<stage>/stub.json`. Later tickets replace one stub each with the real stage.
"""

from __future__ import annotations


def make_stub(stage: str, upstream: str | None):
    def run(backend, lens, config, store) -> None:
        if upstream is not None:
            store.load_json(upstream, "stub")
        store.save_json(stage, "stub", {"stub": True, "stage": stage})

    run.__name__ = f"run_{stage}"
    return run
