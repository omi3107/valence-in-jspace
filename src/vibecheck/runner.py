"""Plain runner: run exactly one stage (spec 01, Plain runner).

Colab (dev run) and the Modal wrappers both call `run_stage`, so a bug fixed in one
place is fixed everywhere. Usage:

    python -m vibecheck.runner --stage pilot --config configs/config.dev.toml
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

from vibecheck.config import Config, load_config, require_frozen
from vibecheck.store import Store

# Run order (overview §6). `fit_lens` is dev only (T11): the main run skips it.
STAGES: tuple[str, ...] = ("download", "fit_lens", "pilot", "data", "h1", "h2", "h3", "analysis")
# The later check (spec 07): after h3, each with its own OK; `analysis` reads them when they exist.
EXTRA_STAGES: tuple[str, ...] = ("later", "later_split")

# Only these may run before the researcher freezes the config.
UNFROZEN_OK = frozenset({"download", "fit_lens", "pilot"})


def run_stage(name: str, config: Config, store: Store, backend=None, lens=None) -> None:
    if name not in STAGES + EXTRA_STAGES:
        raise ValueError(f"unknown stage {name!r}; stages are {', '.join(STAGES + EXTRA_STAGES)}")
    if name not in UNFROZEN_OK:
        require_frozen(config)
    module = importlib.import_module(f"vibecheck.stages.{name}")
    module.run(backend, lens, config, store)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run one pipeline stage.")
    parser.add_argument("--stage", required=True, choices=STAGES + EXTRA_STAGES)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--root", type=Path, default=None,
                        help="results root; default: store.root from the config, else ./results")
    args = parser.parse_args(argv)

    config = load_config(args.config)
    root = args.root or Path(config.get("store", {}).get("root", "results"))
    store = Store(root, config)
    from vibecheck import setup  # builds only what the stage needs (no model for download/analysis)

    need_backend, need_lens = setup.needs(args.stage)
    backend = setup.build_backend(config) if need_backend else None
    lens = setup.build_lens(config, backend, store) if need_lens else None
    run_stage(args.stage, config, store, backend=backend, lens=lens)


if __name__ == "__main__":
    main()
