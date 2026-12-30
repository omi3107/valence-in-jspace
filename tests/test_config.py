import pytest

from vibecheck.config import ConfigError, load_config

VALID_DEV = """
[run]
run_id = "dev-001"
mode = "dev"
frozen = false
seed = 20261127

[model]
id = "Qwen/Qwen3-1.7B"
dtype = "float16"
enable_thinking = false
"""


def write(tmp_path, text, name="config.toml"):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def test_loads_a_valid_dev_config(tmp_path):
    cfg = load_config(write(tmp_path, VALID_DEV))
    assert cfg["run"]["run_id"] == "dev-001"
    assert cfg["model"]["id"] == "Qwen/Qwen3-1.7B"


def test_thinking_on_is_refused(tmp_path):
    text = VALID_DEV.replace("enable_thinking = false", "enable_thinking = true")
    with pytest.raises(ConfigError, match="enable_thinking"):
        load_config(write(tmp_path, text))


def test_missing_required_key_is_named(tmp_path):
    text = VALID_DEV.replace('run_id = "dev-001"\n', "")
    with pytest.raises(ConfigError, match=r"run\.run_id"):
        load_config(write(tmp_path, text))


def test_missing_section_is_named(tmp_path):
    text = VALID_DEV.split("[model]")[0]
    with pytest.raises(ConfigError, match=r"model\.id"):
        load_config(write(tmp_path, text))


VALID_MAIN = (
    VALID_DEV.replace('mode = "dev"', 'mode = "main"')
    .replace("Qwen/Qwen3-1.7B", "Qwen/Qwen3.6-27B")
    .replace('dtype = "float16"', 'dtype = "bfloat16"')
)


def test_loads_a_valid_main_config(tmp_path):
    cfg = load_config(write(tmp_path, VALID_MAIN))
    assert cfg["run"]["mode"] == "main"


def test_main_mode_refuses_another_model(tmp_path):
    text = VALID_MAIN.replace("Qwen/Qwen3.6-27B", "Qwen/Qwen3-1.7B")
    with pytest.raises(ConfigError, match=r"model\.id"):
        load_config(write(tmp_path, text))


def test_main_mode_requires_bf16(tmp_path):
    text = VALID_MAIN.replace('dtype = "bfloat16"', 'dtype = "float16"')
    with pytest.raises(ConfigError, match=r"model\.dtype"):
        load_config(write(tmp_path, text))


def test_dev_mode_refuses_the_main_model(tmp_path):
    text = VALID_DEV.replace("Qwen/Qwen3-1.7B", "Qwen/Qwen3.6-27B")
    with pytest.raises(ConfigError, match=r"model\.id"):
        load_config(write(tmp_path, text))


def test_unknown_mode_is_refused(tmp_path):
    text = VALID_DEV.replace('mode = "dev"', 'mode = "test"')
    with pytest.raises(ConfigError, match=r"run\.mode"):
        load_config(write(tmp_path, text))


def test_require_frozen_refuses_an_unfrozen_config(tmp_path):
    from vibecheck.config import FrozenError, require_frozen

    cfg = load_config(write(tmp_path, VALID_DEV))
    with pytest.raises(FrozenError, match="frozen"):
        require_frozen(cfg)


def test_require_frozen_passes_a_frozen_config(tmp_path):
    from vibecheck.config import require_frozen

    cfg = load_config(write(tmp_path, VALID_DEV.replace("frozen = false", "frozen = true")))
    require_frozen(cfg)  # no error


def test_config_hash_is_sha256_of_the_file_bytes(tmp_path):
    p = write(tmp_path, VALID_DEV)
    cfg = load_config(p)
    # Known-good value: sha256 of VALID_DEV's bytes, as the spec defines it.
    import hashlib

    assert cfg.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert len(cfg.sha256) == 64


def test_config_is_read_only(tmp_path):
    cfg = load_config(write(tmp_path, VALID_DEV))
    with pytest.raises(TypeError):
        cfg["run"]["frozen"] = True


def test_unknown_key_is_named(tmp_path):
    text = VALID_DEV.replace("seed = 20261127", "seed = 20261127\nseeed = 1")
    with pytest.raises(ConfigError, match=r"run\.seeed"):
        load_config(write(tmp_path, text))


def test_unknown_section_is_named(tmp_path):
    with pytest.raises(ConfigError, match=r"\bmodle\b"):
        load_config(write(tmp_path, VALID_DEV + '\n[modle]\nid = "x"\n'))


@pytest.mark.parametrize("name, mode, frozen", [("config.dev.toml", "dev", True), ("config.main.toml", "main", True)])
def test_example_configs_load(name, mode, frozen):
    from pathlib import Path

    cfg = load_config(Path(__file__).parents[1] / "configs" / name)
    assert cfg.mode == mode
    assert cfg["run"]["frozen"] is frozen  # frozen only after the pilot (dev: dev-002, 2026-12-03; main: main-004, 2026-12-30)


def test_pyproject_declares_the_allowed_dependencies():
    """Review D1: overview §7's allowed set is declared, so Colab/Modal install the same stack."""
    import tomllib
    from pathlib import Path

    project = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    names = {d.split(">")[0].split("=")[0].split("<")[0].strip().lower() for d in project["dependencies"]}
    assert names == {"torch", "transformers", "accelerate", "huggingface_hub", "numpy", "safetensors"}
    extras = project["optional-dependencies"]
    assert any(d.startswith("pytest") for d in extras["dev"]) and any(d.startswith("modal") for d in extras["modal"])
