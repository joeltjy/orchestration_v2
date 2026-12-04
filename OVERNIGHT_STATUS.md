# Overnight status: simultaneous, score_viewer, continuation

**Updated 2026-12-04 05:35 EST** by the documentation session. This file holds only the latest snapshot and is overwritten every hour. Older snapshots are in git history.

| Agent | Session | State at 05:35 | Working on |
|---|---|---|---|
| simultaneous | `local_83ce887c` | iterating (round 4) | PDMX pretrain, then concerto fine-tune (best so far); larger PDMX set (P3); sampling F1 |
| score_viewer | `local_c6adc676` | **done**, idle | algorithm A finished and evaluated; viewer on port 8813; asks whether to port A to the app's C++ |
| continuation | `local_a0681034` | waiting on Slurm | whole-score texc r1/r2 reductions (~3.5–4 h); then the continuation data and `cont_r1` |

---

## simultaneous

**Goal (Joel):** make the simultaneous model sound good. Track the loss per token type, especially the strong-onset prediction. Prefer more iterations over squeezing out 0.01 of loss.

**Results so far** (validation, 365 concerto windows; weighted loss, lower is better)

| Run | What | Best |
|---|---|---|
| A2 | from scratch, 8×512 | 2.280 |
| A3 / A4 | + random transposition (dropout 0.1 / 0.2) | 2.172 / 2.176 |
| P2 | PDMX only, never saw a concerto | 2.408 |
| **F1** | **P2 fine-tuned on the concertos** | **1.811** at 1,750 steps, still running |

- **Strong onsets (F1):**
  - next strong onset within 5 cs: 61% (A3: 46%);
  - exact timing bin: 33%;
  - next-chord bass top-1: 53%;
  - shape top-1 given the bass: 72%.
- **Transposition helps.** Dropout 0.2 changes nothing.
- **Leak check:** 7 PDMX pieces are concertos by composers in the set. None is a validation piece.
- **Sampling defaults:** temperature 0.8 with the **clash guard** (sampling time only). The guard blocks orchestra pitches a semitone or major 7th from what the piano holds. Results:
  - A4 clashes 4.0% of the time, against 2.8% in the real music;
  - 33% of next-onset guesses land within 5 cs;
  - samples are a little sparse and short: 36 notes per window against 46.5, and a median note length of 41 cs against 59.
- **Listening page:** https://claude.ai/artifact/DHiZqkXsVTPeGD5zqMemxM

**Being implemented now (round 4)**
- **Larger PDMX set.** "Each instrument on its own line" now also keeps a string-ensemble or choir track when that track is itself one line. That adds 1,580 pieces, for **4,492 pieces, 189 h** and 81k training windows (`pdmx_sim/sim_v2`).
- **P3:** pretraining on the larger set, with transposition, stopping on the concerto validation loss.
- **C3:** from-scratch control at the same size and vocabulary.
- **F1:** a GPU sampling job is running on its snapshot; A4 samples are being rendered.
- **Next:** fine-tune P3 on the concertos and compare with F1.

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
