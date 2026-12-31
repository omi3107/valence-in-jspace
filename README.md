# Is valence in a language model's global workspace?

An independent research project in mechanistic interpretability (studying what happens inside a model).

**Question:** does Qwen3.6-27B carry a good/bad signal (valence) in its J-space, a candidate "global workspace"? If we erase that signal there, does the model change what it says and what it does?

These tests are about **function, not feeling**. They can't show whether a model feels anything.

## Results so far (run `main-004`, 2026-12-30)

| Hypothesis | Grade | Main result |
|---|---|---|
| **H1:** valence can be read from the model | Strong | 82.5% accuracy on new texts at layer 42 (bar: 80%). Weaker, 67.5%, on short texts about the AI itself |
| **H2:** valence sits in J-space | Weak | The word part explains 15.5% of the signal; random directions reach 17.6% (95th percentile) |
| **H3:** erasing the J-space part changes behaviour | Can't tell | Rating change +0.47 (97.5% CI 0.00 to 1.08), just short of the bar. The choice test could not show a change |

**Exploratory:** erasing the whole valence signal raised the rating of an insulting desk from 2.08 to 5.45, while random erases of the same size gave 1.67. The effect appeared almost only when the insulting desk came second, so it needs a follow-up before any claim.

## Known limits

- The choice test failed: the model picked the better-paid desk every time, even with nothing erased.
- Ratings were almost always 1 or 10.
- The checks on splitting the signal into a word part and a non-word part were inconclusive, so those results are low-trust.
- One pilot check (P4) failed and was accepted, and some rules changed after the first pilot. All of this is logged.
- One model and small prompt sets.

Full record of every run: [run-notes.md](run-notes.md). Decisions and changes: [tracker.md](tracker.md).

## How it works

```
pilot -> data -> h1 -> h2 -> h3 -> later check -> analysis
```

- The config was frozen before the main run ([config.main.toml](configs/config.main.toml)). Two crash and resume bugs were fixed after the freeze, before any erase.
- Main model: Qwen3.6-27B on a Modal A100-80GB. Test model: Qwen3-1.7B.
- Lenses: a pre-fitted J++ lens (main) and the plain Jacobian lens (comparison). The test model's lens is fitted with [anthropics/jacobian-lens](https://github.com/anthropics/jacobian-lens).

| Folder | What is in it |
|---|---|
| [specs/](specs/) | Design and decision rules for each stage |
| [src/vibecheck/](src/vibecheck/) | The pipeline |
| [tests/](tests/) | Test suite, runs on a CPU |
| [configs/](configs/) | Settings for the test and main runs |
| [reviews/](reviews/) | Code review and prompt reviews |

Raw run outputs are not in the repo.

## Run the tests

```
pip install -e ".[dev]"
python -m pytest
```
