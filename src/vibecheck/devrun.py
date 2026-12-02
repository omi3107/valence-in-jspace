"""Glue for the Colab dev run notebook (T11). No stage logic: it builds what a stage needs,
calls the same `run_stage` as the CLI and Modal, times it, and zips the run folder for copy-back.

    run = DevRun(config, Store("results", config), outbox="/content/outbox")
    run.stage("download")      # -> {"stage", "seconds", "zip"}; download the zip, unpack locally
"""

from __future__ import annotations

import tempfile
import time
from pathlib import Path

from vibecheck import setup, sync
from vibecheck.runner import run_stage
from vibecheck.stages import fit_lens


class DevRun:
    def __init__(self, config, store, outbox, backend=None):
        self.config, self.store, self.outbox = config, store, Path(outbox)
        self.backend = backend  # pass the old one in after the freeze to skip reloading the model
        self.lens = None

    def _ready(self, stage: str) -> None:
        need_backend, need_lens = setup.needs(stage)
        if need_backend and self.backend is None:
            self.backend = setup.build_backend(self.config)
        if need_lens and self.lens is None:
            self.lens = setup.build_lens(self.config, self.backend, self.store)

    def pack(self, label: str) -> Path:
        self.outbox.mkdir(parents=True, exist_ok=True)
        return sync.pack(self.store.run_dir, self.outbox / f"{self.store.run_dir.name}__{label}.zip")

    def stage(self, name: str) -> dict:
        self._ready(name)
        t0 = time.time()
        run_stage(name, self.config, self.store, backend=self.backend, lens=self.lens)
        seconds = round(time.time() - t0, 1)
        self.store.append_jsonl("devrun", "timings", {"stage": name, "seconds": seconds})
        return {"stage": name, "seconds": seconds, "zip": str(self.pack(name))}

    def probe_fit(self, n_prompts: int = 2) -> dict:
        """Time the real fitter on a few prompts (nothing saved in the run folder) to estimate the full fit."""
        self._ready("fit_lens")
        settings = {**fit_lens._settings(self.config), "n_prompts": n_prompts}
        full = int(self.config["lens"]["fit_n_prompts"])
        with tempfile.TemporaryDirectory() as tmp:
            t0 = time.time()
            fit_lens.jlens_fitter(self.backend, settings, Path(tmp) / "probe.pt", Path(tmp) / "probe_ckpt.pt")
            seconds = round(time.time() - t0, 1)
        return {"n_prompts": n_prompts, "seconds": seconds, "full_n_prompts": full,
                "estimated_full_seconds": round(seconds / n_prompts * full, 1)}

    def diagnose_pilot(self) -> dict:
        """Dev-only P4/P6 diagnostics after the pilot (report only, never a finding)."""
        from vibecheck import diagnose

        self._ready("pilot")
        rep = diagnose.pilot_diagnostics(self.backend, self.lens, self.config, self.store)
        return {"P4": rep["P4"], "P6": rep["P6"], "zip": str(self.pack("pilot_diag"))}

    def diagnose_swap(self) -> dict:
        """Dev-only: P6 with the swap at one edit layer at a time (report only)."""
        from vibecheck import diagnose

        self._ready("pilot")
        rep = diagnose.single_layer_swap(self.backend, self.lens, self.config, self.store)
        return {"all_layers_success": rep["all_layers_success"],
                "layers": {b: {"success": d["success"], "control": d["control"]} for b, d in rep["layers"].items()},
                "zip": str(self.pack("swap_diag"))}

    def check_main_lens(self, main_config) -> dict:
        info = setup.check_main_lens_structure(main_config, self.store)
        return {"layers": info["layers"], "zip": str(self.pack("lens_check"))}
