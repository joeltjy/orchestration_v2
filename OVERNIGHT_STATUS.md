# Overnight status: simultaneous, score_viewer, continuation

**Updated 2026-12-04 06:35 EST** by the documentation session. This file holds only the latest snapshot and is overwritten every hour. Older snapshots are in git history.

| Agent | Session | State at 06:35 | Working on |
|---|---|---|---|
| simultaneous | `local_83ce887c` | iterating (round 5) | F1 is best; new release-on-clash rule gives clash 0.7%; P3 pretraining; draft report written |
| score_viewer | `local_c6adc676` | **done**, idle | algorithm A finished and evaluated; viewer on port 8813; asks whether to port A to the app's C++ |
| continuation | `local_a0681034` | waiting on Slurm (quiet this hour) | whole-score texc r1/r2 reductions (~3.5–4 h); next check ~07:00, then `cont/data_v1` and `cont_r1` |

---

## simultaneous

**Goal (Joel):** make the simultaneous model sound good. Track the loss per token type, especially the strong-onset prediction. Prefer more iterations over squeezing out 0.01 of loss.

**Draft morning report:** `orchestration/docs/simultaneous_overnight_report.md`, with per-token losses at each run's best checkpoint.

**Results so far** (validation, 365 concerto windows; weighted loss, lower is better)

| Run | What | Best |
|---|---|---|
| A2 | from scratch, 8×512 | 2.280 |
| A3 / A4 | + random transposition (dropout 0.1 / 0.2) | 2.172 / 2.176 |
| C3 | from-scratch control, same size and vocabulary as F1 | 2.141 |
| P2 | PDMX only, never saw a concerto | 2.408 |
| **F1** | **P2 fine-tuned on the concertos** | **1.813** |

- **The control confirms that pretraining helps:** F1 1.813 against C3 2.141.
- **Strong onsets (F1):**
  - next strong onset within 5 cs: 61%;
  - exact timing bin: 33%;
  - next-chord bass top-1: 53%;
  - shape top-1 given the bass: 72%.

**Sampling (F1, 24 windows).** Real music: 46.5 notes per window, median note length 59 cs, clash 2.8%.

| Setting | Notes | Median length | Clash | Strong guesses within 5 cs |
|---|---|---|---|---|
| temperature 0.8 + guard | 35.0 | 28 cs | 2.4% | 39% |
| 0.8, durations at 1.0, + guard | 44.9 | 53 cs | 5.3% | 28% |
| **0.8, durations 1.0, guard + release (new default)** | **44.9** | **44 cs** | **0.7%** | 28% |

- **The guard** blocks orchestra pitches a semitone or major 7th from what the piano holds when the note starts.
- **The release rule** is new and meant for the live engine as well. When the piano strikes a key that clashes with a sounding orchestra note, that note is released at that moment (kept at least 5 cs). It brings density close to real, with almost no clashes.
- **Listening page v3:** the new default, F1 at temperature 0.8 + guard, and the real reduction, on 24 windows. https://claude.ai/artifact/DHiZqkXsVTPeGD5zqMemxM

**Being implemented now**
- **P3:** pretraining on the larger PDMX set (4,492 pieces, 189 h, with transposition). At step 6,000 it scores 2.460 on the concerto validation set, slightly ahead of P2 at the same step (2.479).
- **Next:** when P3 stops, fine-tune it on the concertos (like F1) and compare with F1.

---

## score_viewer

**Goal (Joel):** a deterministic online **algorithm A** that turns the expressive performance into a quantized, beamed lead sheet with chord symbols. It is checked against the ground truth from the MAESTRO deadpan (appoggiaturas count as one chord), with old and new viewers side by side on Joel's logs.

**Status: done at 05:00 and idle.** The session's last question is whether to port algorithm A into the app's C++ score viewer (`ScoreWidget`). It is waiting for Joel.
- **Viewer:** start the preview "leadsheet-viewer", or run `python3 -m http.server 8813 --directory leadsheet/viewer`. The dropdown has 8 runs from Joel's oplogs and 10 held-out MAESTRO test performances. Each shows old and new side by side, plus a ground-truth panel and metrics for the MAESTRO pieces. The session checked it in the browser with no console errors.
- **Results** (held-out test, 60 pairs, first 90 s; tuned on 16 validation pieces):

| | beats | skyline F1 | rhythm | chords | exact chord label |
|---|---|---|---|---|---|
| **A** | 0.73 | **0.89** | 0.67 | **0.67** | 0.61 |
| A given the true beats | 0.97 | 0.87 | 0.84 | 0.74 | 0.69 |
| old viewer | – | 0.65 | – | 0.42 | – |

  The old viewer's numbers are flattering: it saw full note lengths after the fact, while A commits online about 1.6 s behind the playing.
- **Beat tracking** is the remaining gap: A gets 0.73 on its own, against 0.97 given the true beats.
- **Nothing is committed.**

---

## continuation

**Goal:** texc (continuation texture) with the corrected ¼-beat melody, then the **continuation model**, trained on MAESTRO lines that switch between the piano and the texc reduction. Replay mix: 67.5% MAESTRO, 20% concertos, 12.5% SymphonyNet.

**Results**
- **texc r2** (1-GPU rerun) has finished. Its samples are on the listening page, which replaces r1: https://claude.ai/artifact/Cf1N3PKgXuSjM5DVaXXXmJ
- **Accompaniment density**, median notes per beat:

| Controls | r1 | r2 | Real reductions |
|---|---|---|---|
| MAESTRO | 10.8 | 8.0 | 3.6 |
| Orchestra | 8.2 | 8.3 | 3.6 |

  r2 is still about 2.3× denser than real reductions. No density fix has been made yet, since Joel said r1 already sounded good.

**Being implemented now**
- **Whole-score reductions.** There are **230 distinct scores**, not 127, and 9,138 windows in all, which was too slow. Each score is now capped at its first 16 windows (about 1,500 notes), for 3,472 windows.
  - r1: Slurm **3321129–32**, about 15 windows a minute, so roughly 3.5–4 h.
  - r2: Slurm **3321133–34**, waiting on the 8-GPU limit.
- **`cont_build`** has been tested on the first 5 finished scores and works: 38 held-out lines. Reduction stretches carry about 1.5× the notes of piano stretches.
- **Next:**
  1. once about half the r1 scores exist (around 07:00), build `cont/data_v1` and start **`cont_r1`** (base `ovn_m1_r6`);
  2. round 2 rebuilds the data from all scores with the r2 reductions.

---

## Monitor notes (documentation session)
- Sources each hour:
  - each session's transcript: user messages, wrap-up recaps, closing replies, commands run;
  - the Slurm queue, when relevant.
- **Commits:** only this file, `git commit -- OVERNIGHT_STATUS.md`, so other uncommitted work in this repo is never included.
- **Staying alive overnight (03:45):** keep-awake hold until the session is idle, plus a background `caffeinate -i` until about 10:00, so the hourly job (at :07) can fire. Questions for Joel get a logged default instead of a stop, as instructed via the main session.
- **Pushes:** to `origin/expressifier`, and only when the sole unpushed commits are these status commits. If another session has unpushed commits on the branch, the push is skipped and noted here, so nobody's work is published early.
