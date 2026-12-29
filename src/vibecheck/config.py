"""Load the one pre-registered config file (spec 01, Config).

Rules:
- TOML, parsed with the standard library.
- Required keys must exist; errors name the key.
- model.enable_thinking must be false (D10).
- run.mode is "dev" (small model, Colab) or "main" (Qwen3.6-27B, bf16, Modal).
- The loaded config is read-only and carries the sha256 of the file's bytes.
"""

from __future__ import annotations

import hashlib
import tomllib
from collections.abc import Mapping
from pathlib import Path
from types import MappingProxyType


class ConfigError(ValueError):
    """The config file breaks a rule. The message names the key."""


class FrozenError(RuntimeError):
    """A stage that needs a pre-registered (frozen) config got an unfrozen one."""


REQUIRED = (
    "run.run_id",
    "run.mode",
    "run.frozen",
    "run.seed",
    "model.id",
    "model.dtype",
    "model.enable_thinking",
)

MAIN_MODEL_NAME = "qwen3.6-27b"  # D1; the exact HF org/ID is confirmed in the pilot

# Every key the specs define, by section. A ticket that needs a new key adds it here.
ALLOWED: dict[str, set[str]] = {
    "run": {"run_id", "mode", "frozen", "seed"},
    "model": {"id", "dtype", "enable_thinking"},
    "generation": {"greedy"},
    "store": {"root"},
    "lens": {"kind", "repo_id", "filename", "revision", "layers", "hook", "fit_repo_commit",
             "fit_n_prompts", "fit_max_seq_len", "fit_dim_batch", "fit_run_id",  # fit_*: dev stage fit_lens (T11)
             "sha256"},  # checked by `download`
    "lens_compare": {"repo_id", "filename", "revision", "sha256"},  # ADR 0001: reported next to `lens`, never picks
    "band": {"start", "end", "ablate_layers", "min_recall",
             "min_layers", "fallback",  # P5 rule of 2026-12-26: shortest band; [start, end] when none passes
             "erase_score",  # 2026-12-29: pilot P5 score, mean over the erased layers (trust gate for B and D)
             "min_recall_each"},  # 2026-12-28: each prompt group's own minimum
    "pilot": {"min_hook_agreement", "min_hook_margin", "min_swap_success",
              "accepted_p4_hook"},  # T12: go on past a failed P4 with this hook (still reported as failed)
    "data": {
        "min_stories_per_emotion",
        "story_max_new_tokens",
        "n_heldout_generated",
        "n_heldout_ai_only",
        "n_neutral",
        "n_formal_pairs",
        "n_sentiment",
        "reply_max_new_tokens",  # T04: frozen Assistant replies + formal/casual rewrites
        "desk_point_pairs",      # T04: [[bad, kind], ...] points; the bad desk pays more
        "desk_wordings",         # T04: which insult/kind wording pairs (1-5) to use
    },
    "h1": {"n_emotions", "stories_per_emotion", "read_layer", "skip_tokens",
           "probe_min_accuracy", "min_sign_corr"},
    "h2": {"k_max", "tol", "n_random_null", "topk"},
    "h3": {"chats_per_condition", "doses", "ceiling_sample", "ceiling_topk", "n_random_dirs",
           "max_new_tokens", "fluency_tokens", "n_fluency_prompts", "max_fluency_drop", "min_parse_rate"},
    "later": {"ablate_layers", "read_layer", "erase_score"},  # spec 07: E again at a second set of layers
    "analysis": {"n_bootstrap"},
    "modal": {"gpu", "timeout_s", "h3_timeout_s"},
}


def _check_known_keys(raw: dict) -> None:
    for section, body in raw.items():
        if section not in ALLOWED:
            raise ConfigError(f"unknown section: {section}")
        for key in body:
            if key not in ALLOWED[section]:
                raise ConfigError(f"unknown key: {section}.{key}")


class Config(Mapping):
    """Read-only view of the config file plus where it came from."""

    def __init__(self, data: dict, path: Path, sha256: str, text: str):
        self._data = _freeze(data)
        self.path = path
        self.sha256 = sha256
        self.text = text

    def __getitem__(self, key):
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self):
        return len(self._data)

    @property
    def mode(self) -> str:
        return self._data["run"]["mode"]


def _freeze(value):
    if isinstance(value, dict):
        return MappingProxyType({k: _freeze(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    return value


def lookup(config, dotted: str, hint: str = ""):
    """config["a"]["b"] for "a.b"; a missing key raises ConfigError (a ValueError) naming it."""
    node = config
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            raise ConfigError(f"missing config key {dotted}{hint}")
        node = node[part]
    return node


def _get(raw: dict, dotted: str):
    try:
        return lookup(raw, dotted)
    except ConfigError:
        raise ConfigError(f"missing required key: {dotted}") from None


def _is_main_model(model_id: str) -> bool:
    return model_id.rsplit("/", 1)[-1].lower() == MAIN_MODEL_NAME


def _check_mode(raw: dict) -> None:
    mode = raw["run"]["mode"]
    model_id = raw["model"]["id"]
    if mode == "main":
        if not _is_main_model(model_id):
            raise ConfigError(f"model.id must be Qwen3.6-27B in main mode (D1), got {model_id!r}")
        if raw["model"]["dtype"] != "bfloat16":
            raise ConfigError("model.dtype must be bfloat16 in main mode (D7)")
    elif mode == "dev":
        if _is_main_model(model_id):
            raise ConfigError("model.id must not be Qwen3.6-27B in dev mode (keeps dev and main apart)")
    else:
        raise ConfigError(f"run.mode must be 'dev' or 'main', got {mode!r}")


def load_config(path: str | Path) -> Config:
    path = Path(path)
    data = path.read_bytes()
    text = data.decode("utf-8")
    raw = tomllib.loads(text)
    _check_known_keys(raw)
    for key in REQUIRED:
        _get(raw, key)
    if raw["model"]["enable_thinking"] is not False:
        raise ConfigError("model.enable_thinking must be false (D10 is frozen)")
    _check_mode(raw)
    from vibecheck.hooks import HOOKS  # here: hooks imports this module

    hook = raw.get("pilot", {}).get("accepted_p4_hook")
    if hook is not None and hook not in HOOKS:
        raise ConfigError(f"pilot.accepted_p4_hook must be one of {list(HOOKS)}, got {hook!r}")
    fallback = raw.get("band", {}).get("fallback")
    if fallback is not None and not (isinstance(fallback, list) and len(fallback) == 2
                                     and all(type(x) is int for x in fallback) and 0 <= fallback[0] <= fallback[1]):
        raise ConfigError(f"band.fallback must be [start, end] with 0 <= start <= end, got {fallback!r}")
    each = raw.get("band", {}).get("min_recall_each")
    if each is not None and not (type(each) in (int, float) and 0 <= each <= 1):
        raise ConfigError(f"band.min_recall_each must be between 0 and 1, got {each!r}")
    for section in ("band", "later"):
        score = raw.get(section, {}).get("erase_score")
        if score is not None and not (type(score) in (int, float) and 0 <= score <= 1):
            raise ConfigError(f"{section}.erase_score must be between 0 and 1, got {score!r}")
    if "later" in raw:
        at = raw["later"].get("ablate_layers")
        if not (isinstance(at, list) and at and all(type(x) is int for x in at)):
            raise ConfigError(f"later.ablate_layers must be a list of layers, got {at!r}")
        if raw["later"].get("read_layer") not in at:
            raise ConfigError(f"later.read_layer must be one of later.ablate_layers, got {raw['later'].get('read_layer')!r}")
    if "lens_compare" in raw:
        for key in ("repo_id", "filename", "revision"):
            _get(raw, f"lens_compare.{key}")
    for section in ("lens", "lens_compare"):
        sha = raw.get(section, {}).get("sha256")
        if sha is not None and not (isinstance(sha, str) and len(sha) == 64 and set(sha) <= set("0123456789abcdef")):
            raise ConfigError(f"{section}.sha256 must be 64 lowercase hex digits, got {sha!r}")
    return Config(raw, path, hashlib.sha256(data).hexdigest(), text)


def require_frozen(config: Config) -> None:
    """Called first by data, h1, h2, h3. Only download and pilot may run unfrozen."""
    if config["run"]["frozen"] is not True:
        raise FrozenError(
            "config is not frozen: approve the pilot proposals, set run.frozen = true, then rerun"
        )
