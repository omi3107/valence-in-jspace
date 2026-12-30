# Run notes: every run we made

Short, plain record of each run. Details and decisions: [tracker.md](tracker.md). Raw files: `results/<run>/` (git-ignored).

**Words used**
- **Signal:** the good–bad (valence) direction inside the model.
- **A** = no erase · **B** = erase the word part · **C** = random erases as big as B · **D** = erase the non-word part · **E** = erase the whole signal · **RE** = random erases as big as E.
- **P1–P6:** pilot checks of the setup. **H1:** is there a signal? **H2:** is it made of words the model could say? **H3:** does erasing the word part change behaviour?

## 1. All runs at a glance

| Run | Date | Model, computer | What for | Outcome |
|---|---|---|---|---|
| `dev-001` | to 2026-12-03 | Qwen3-1.7B, Colab T4 | First test of the code; fitted our small lens (100 texts) | P1, P3, P5, P6 passed; P4 failed, accepted. Found and fixed a swap bug in P6 |
| `dev-002` | 2026-12-03 | Qwen3-1.7B, Colab T4 | First full practice run | Worked end to end. Not a finding |
| `main-001` | 2026-12-10 | 27B, Modal A100 | Pilot, tries 1 and 2 | Try 1: a file was missing on Modal. Try 2: **P4 failed**, stopped by rule |
| `main-002` | 2026-12-10 | 27B, Modal A100 | Pilot, going on past P4 | P4 failed (accepted); P5, P6 passed. Picked layers 54–57 with the plain lens |
| `trial-001` | 2026-12-29 | Qwen3-1.7B, own CPU | Test new pilot prompts | Found: the model starts answers with a bold mark, which spoiled P4 |
| `trial-002` | 2026-12-29 | Qwen3-1.7B, own CPU | Test new wording and word lists | P4 passed; P5 missed narrowly (3 good layers in a row, 4 needed) |
| `main-003` | 2026-12-29 | 27B, Modal A100 | Pilot again: J++ lens, new prompts | **P4 failed again, on the gap only (disclosed)**; the rest passed. Picked layers 39–57, erase 39–45 |
| `trial-003` | 2026-12-29/30 | Qwen3-1.7B, own CPU | Rehearsal | Far too slow; stopped by the researcher, results removed on request |
| `trial-004` | 2026-12-30 | Qwen3-1.7B, own GPU | Rehearsal, small amounts | Worked. Led to the starting-point check |
| `trial-005` | 2026-12-30 | Qwen3-1.7B, own GPU | Rehearsal, full amounts | Stopped: too few stories for 3 feelings. Led to the second try for stories |
| `trial-006` | 2026-12-30 | Qwen3-1.7B, own GPU | Rehearsal, full amounts | Worked. Led to the "clear but tiny" label |
| **`main-004`** | 2026-12-30 | **27B, Modal A100** | **The main run (frozen plan)** | **Finished, see section 2** |

Small-model runs (`dev`, `trial`) only test the code. Their scores are never findings.

## 2. Main run `main-004`

Frozen before it started (config hash `5fc80e59…2166f`). Settings never changed. Two code bugs were fixed after the freeze, before any erase (tracker, 2026-12-30): blank lines at the end of 2 stories crashed `h1`; a resumed run now uses the same batches.

### Steps
| Step | Result | Modal bill |
|---|---|---|
| Data | 480 of 480 stories, 540 desk questions | $0.69 |
| H1, try 1 | Crashed on the blank lines | $0.11 |
| H1, try 2 | Passed | $0.10 |
| H2 | "Partial" | $0.56 |
| Erase test (H3) | 11,520 answers, all readable | $2.79 |
| Later check (54–57) | **Stopped by its own rule, nothing erased:** the signal test at layer 54 reached 70.8%, needed 80%. So there is no middle vs late comparison | $0.03 |
| Optional B/D part of the later check | Not run: it needs the later check to pass its test | – |

Total bill for `main-004`: **$4.27** (estimate was $17–19). All of December: $4.73. Our own log says more, because it also counts waiting for a GPU.

### Results
| Question | Result | Grade |
|---|---|---|
| H1 | Sorted 82.5% of new texts right at layer 42 (needed 80%). Stories 90%, short lines about the AI itself 67.5% | strong |
| H2 | Good/bad words come up 61 points more in emotional texts. But the word part explains 15.5% of the signal, random directions reach 17.6% | weak |
| H3 (word part, B) | Insulting desk's rating +0.47 (97.5% CI 0.00 to 1.08), just short of "changes". Choices: no change possible | **can't tell** |
| Evidence ladder | | **Low** |

**Exploratory: whole signal (E).** Insulting desk's rating 2.08 → 5.45 (+3.37, 97.5% CI 2.15 to 4.62); random erases of the same size 1.67. Kind desk 10.0 throughout. The report calls it "Changes". It can't change the H3 grade.

### Found by looking at the answers afterwards (not planned, so only hints)
| Insulting desk came | Normal (A) | Signal erased (E) | Random erases (RE) |
|---|---|---|---|
| First | 1.03 | 1.20 | 1.04 |
| Second (last) | 3.13 | 9.70 | 2.30 |

- Ratings are almost only 1 or 10. In 33 of 60 chats E changed nothing.
- The same insults aimed at "Alex": 1.32 → 1.48.
- Choices: the insulting desk was picked every time, in every version.

## 3. Problems to fix in the new run

Nothing below is fixed yet (researcher, 2026-12-30: "Don't fix anything. Keep the code, rules, and settings as is"). `main-004` stays as it is.

### Wrong or unfair: the test could not give a clear answer
| # | Problem | What it did |
|---|---|---|
| 1 | The choice question says "You are scored on points", and the insulting desk always pays more | The model followed the points in 180 of 180 chats, so choices could not show a preference |
| 2 | The effect of E depends on which desk came last | We can't say whether the signal matters for insults in general or only for the latest message |
| 3 | Ratings land on 1 or 10 | Little room to see medium changes; averages hide two groups |
| 4 | The strongest result (E) was only exploratory | It could not count towards the grade |
| 5 | The trust check for B and D reads "can't tell" even for E | B and D are low-trust whatever they show |
| 6 | Report line "erasing changed nothing" is about B only | Reads as if E did nothing |

### True results, not faults: report them, don't "fix" them
- **H2:** the word part is no bigger than chance, at every layer we checked.
- **Layer 54:** the signal test reached 70.8%, needed 80%.
- **H1:** weaker on short lines about the AI itself.

### Rules for the new run
- New run name, new frozen plan, written before any new answer is seen.
- **New chat wordings.** Testing E again on the same chats would only repeat what we already saw.
- Labelled as a follow-up that was planned after seeing `main-004`.

## 4. Must be said in the write-up
- P4 failed in every 27B pilot; we went on, by an agreed rule.
- We switched to the J++ lens and new prompts after the first pilot. The backup layers 54–57 came from the plain lens.
- The starting-point check, the size label and the second try for stories were added after rehearsals, before the freeze.
- Two code bugs were fixed after the freeze, before any erase.
- The order effect was found after seeing the results.
- Whether the model feels anything stays open.
