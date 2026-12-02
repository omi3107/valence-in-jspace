"""The dev-run notebook stays thin and clean (spec 01, Plain runner; T11)."""

import json
import re
from pathlib import Path

from vibecheck.runner import STAGES

NB = Path(__file__).parent.parent / "notebooks" / "dev_run.ipynb"


def cells():
    return json.loads(NB.read_text(encoding="utf-8"))["cells"]


def code_text():
    return "\n".join("".join(c["source"]) for c in cells() if c["cell_type"] == "code")


def test_saved_without_outputs():
    assert all(not c.get("outputs") and c.get("execution_count") is None for c in cells() if c["cell_type"] == "code")


def test_no_token_value_anywhere():
    text = NB.read_text(encoding="utf-8")
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", text)
    assert "print(os.environ" not in text and 'userdata.get("HF_TOKEN"))' not in text


def test_every_stage_has_a_cell_calling_the_shared_runner():
    for stage in STAGES:
        assert f'run.stage("{stage}")' in code_text(), stage


def test_no_stage_logic_in_the_notebook():
    src = code_text()
    assert "import torch" not in src and "run_stage(" not in src  # all through DevRun -> run_stage
    assert len(re.findall(r"^def ", src, flags=re.M)) == 1  # only the small fetch() helper
