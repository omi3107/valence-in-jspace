"""Stage `data` (spec 02): build every prompt set once, write them with a manifest (counts + sha256).

Needs a frozen config and a Backend (generation is greedy, thinking off, no edits).
"""

from vibecheck.config import require_frozen
from vibecheck.datasets.build import build_all
from vibecheck.datasets.manifest import write_sets


def run(backend, lens, config, store) -> None:
    require_frozen(config)
    if backend is None:
        raise ValueError("the data stage needs a Backend (it generates stories, scenes and replies)")
    sets, checks = build_all(backend, config)
    write_sets(store, sets, checks)
