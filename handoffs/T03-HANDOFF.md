# HANDOFF: implement ticket T03 (J-lens loader and readout)

> **For:** a fresh session. **Your job:** implement **T03 only**, test-first, then stop and report.
> **Workspace:** `project root`.
> **Runs in parallel with:** a T02 session (model backend) in the same folder. Stay inside your files (§4).

## 1. Context in 5 lines
- Independent research project: is a model's valence (good/bad signal) on its global workspace (J-space)? Core = H1–H3.
- Code lives in `08-code/` (package `vibecheck`, src layout). T01 (walking skeleton) is **done**: config, artifact store, plain runner, 7 stub stages, 31 tests passing.
- T03 builds the **Lens** (seam S2): safely load a J-lens file, map it to per-layer Jacobians (form A) or lens-vector matrices (form B), check shapes, give lens vectors and readouts, an identity stand-in lens (= logit lens) for tests, and a **structure check** that describes a lens file without needing the model.
- Tests run on **CPU** with toy lens files and a tiny random-weight Qwen3 model (never the 27B model).
- The user wants short, simple language (first-year CS level), tables, and concise summaries.

## 2. Read first (in order)
| File | Why |
|---|---|
| `08-code/tickets/T03-lens.md` | **Your task**: what to build, tests to write first (1–7), done criteria |
| `08-code/specs/04-jlens-h2.md` → "Lens (seam S2)", "Lens in the dev run", Testing criteria 1–3 and 17 | Exact maths, loader rules, the pinned file |
| `02-papers/notes/paper-notes.md` → "J · §2.1 / §2.3 / §2.5" | J-lens maths: `lens(h) = softmax(W_U · norm(J_ℓ h))`, lens vectors = rows of `W_U · J_ℓ` |
| `08-code/specs/00-overview.md` §3 (seams), §7 (shared rules), §9 (pinned lens decision) | Context |
| `08-code/tracker.md` | Code tracker: decisions and environment so far |
| `08-code/src/vibecheck/config.py`, `store.py` and `tests/` | Existing code and test style to follow |
| `docs/agents/issue-tracker.md` | How tickets/status are recorded |

## 3. Environment (already set up; don't reinstall)
| Item | Value |
|---|---|
| Python | 3.15.0, venv `08-code/.venv` |
| Installed | torch 2.15.0+cpu, transformers 5.24.1, safetensors, numpy 2.5.5, accelerate, huggingface_hub, pytest 9.2.0 |
| Test command | from `08-code/`: `.venv/Scripts/python -m pytest -q` (gpu/devgpu/net markers skipped by default) |
| Tiny model that works | `Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=16)` → `Qwen3ForCausalLM`. Use `model.lm_head.weight` as W_U and `model.model.norm` as the final norm |

- Ask the user before installing anything new. The T02 session shares this venv.
- **Pinned real lens file** (from the user): repo `neuronpedia/jacobian-lens`, file `qwen3.6-27b/jlens/Salesforce-wikitext/Qwen3.6-27B_jacobian_lens_n1000.pt`, revision `d2527c3cdbaa60dd4b65cbca1604921f044e989a`. It's probably several GB. The optional "structure check on the real file" done criterion needs a large download: **ask the user before downloading**, stating the file, source and size. Otherwise leave it for T11.

## 4. Files you own (T02 owns `backend.py`, `store.py` and their tests; don't touch those)
| You may create/edit | Notes |
|---|---|
| `08-code/src/vibecheck/lens.py` (new) | Loader, readout, identity lens, structure check |
| `08-code/tests/test_lens.py` (new) | Build the tiny model and toy lens files **inside your own test file** (don't rely on T02's backend or a shared conftest the T02 session may create) |
| `08-code/tickets/T03-lens.md` | Status, ticks, `## Comments` |
| Shared: `08-code/tracker.md`, `08-code/tickets/README.md` | **Only your T03 row** plus your own change-log/decision lines. **Re-read the file right before each edit**, because the T02 session edits these files too |

Don't edit `config.py`, `runner.py`, `store.py` or the stage stubs. The lens config keys already exist (`lens.kind`, `repo_id`, `filename`, `revision`, `layers`, `hook`, `fit_repo_commit`). If you need another key, ask the user.

## 5. How to work
- Use the **`mattpocock-skills:tdd`** skill: one failing test → minimal code → green → next. Seams are already agreed (S2 Lens); test only through the Lens's public interface.
- **Safety:** load `.pt` files **only** with `torch.load(path, weights_only=True, map_location="cpu")`. If that fails, raise. **Never** fall back to `weights_only=False` (the file is a pickle and could run code).
- Maths: lens vector for token t at layer ℓ = row t of `W_U · J_ℓ` (`[V, d]`); readout = `W_U · norm(J_ℓ h)`; `vectors(ℓ)` computed on demand, cached for one layer at a time; unit-normalised copies are for later (T07), not needed here.
- Unknown file layouts → error listing every tensor name and shape found. Checks: d matches the model's `d_model`; form B's V matches the vocab; layer indices are in range.
- With `J = I`, the readout at the last layer must equal the model's own logits (checks hook indexing: layer ℓ = output of block ℓ = `hidden_states[ℓ+1]`; the last block's output is already normed in HF Qwen3, so check carefully which tensor equals the logits, and record the finding in the tracker).
- No secrets in files. Only allowed dependencies (overview §7).

## 6. Done when
- [ ] T03 tests 1–7 pass; the full suite, including T01's 31 tests, is green.
- [ ] T03 ticket: status `resolved`, done criteria ticked, a `## Comments` line with the test count.
- [ ] `08-code/tracker.md`: T03 row updated, change-log entry with the verification command and result, and any decisions or spec deviations logged (especially the hook/norm finding).
- [ ] `08-code/tickets/README.md`: T03 row status updated.
- [ ] Final reply to the user: short, saying what was built, the test result, decisions, and anything open.
