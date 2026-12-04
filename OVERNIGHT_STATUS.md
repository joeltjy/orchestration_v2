# Overnight status: simultaneous, score_viewer, continuation

**Updated 2026-12-04 10:05 EST** by the documentation session. **This is the final overnight update:** the hourly refresh stopped at 10:00. Older snapshots are in git history.

| Agent | Session | State at 10:05 | Working on |
|---|---|---|---|
| simultaneous | `local_83ce887c` | iterating | guess models G1/G2 trained (60% close teacher-forced, no orchestra); a live-honest guess score is running (Slurm 3322132) |
| score_viewer | `local_c6adc676` | **done**, idle | algorithm A finished and evaluated; viewer on port 8813; asks whether to port A to the app's C++ |
| continuation | `local_a0681034` | chained, waiting on Slurm (quiet) | r1 reductions on their last 2 tasks (4 h 20 m in), r2 on 2 GPUs; then `data_v2` and `cont_r2` |

---

## simultaneous

**Goal (Joel):** make the simultaneous model sound good. Track the loss per token type, especially the strong-onset prediction. Prefer more iterations over squeezing out 0.01 of loss.

**Draft morning report:** `orchestration/docs/simultaneous_overnight_report.md`, with per-token losses at each run's best checkpoint.

**Results so far** (validation, 365 concerto windows; weighted loss, lower is better)

| Run | What | Best |
|---|---|---|
| A2 | from scratch, 8×512 | 2.280 |
| A3 / A4 | + random transposition | 2.172 / 2.176 |
| C3 | from-scratch control, F1's size | 2.141 |
| P2 / P3 | PDMX-only pretraining, 1st / larger 189 h set (zero-shot on concertos) | 2.408 / 2.205 |
| F1 | P2 fine-tuned on the concertos | 1.813 |
| **F2** | **P3 (step 13,000) fine-tuned on the concertos** | **1.730** |

- **F2 per token:**
  - next-strong timing loss 2.25; teacher-forced guesses within 5 cs 66% (exact bin 39%);
  - next-chord bass top-1 57%, top-3 77%;
  - shape top-1 74%;
  - melody pitch loss 3.27 (A2: 4.95).
- **No F3.** P3's final best (2.205) is only 0.03 better than the snapshot F2 used, so the session moved on to sampling instead.

**Sampling.** Settled on 96 windows at 08:00, after 24-window runs proved too noisy: changing the seed moved results more than changing the temperature.
- **Default:** temperature 0.8, durations at 1.0, guard + release, most likely guess. Real music in brackets:
  - 45.9 notes per window (54.3);
  - median note length 53 cs (56);
  - clash 0.2% (3.6%);
  - 15 empty windows (16).
- **Lower temperatures** make the music sparser and shorter: 0.7 gives 38.9 notes, 0.6 gives 31.5.
- **Listening page v5:** https://claude.ai/artifact/DHiZqkXsVTPeGD5zqMemxM

**Problem found: the live strong-onset guesses are much worse than the training eval suggests.** The earlier "40% within 5 cs" was averaged per window and counted "nothing coming" as correct. Per guess, F2 at 0.8 over 96 windows:
- When no onset is coming, it says so 92% of the time.
- When an onset is coming, the guess lands **within 5 cs only 10%** of the time, and 26% of the time it says "none".
- Errors go both ways; the quartiles are −28 / −4 / +19 cs.

The training eval's 66% has the **real orchestra in context**. The session's hypothesis is that the real orchestra leaks the timing (for example, notes ending exactly at the next strong onset), which live use won't have.

**Diagnosis (done at 08:35, R17).** The `sim_tf_guess.py` check, per guess, with an onset coming within 4 s:
- On the first guess of a window, where there is no orchestra in context yet, teacher-forced and sampled agree 100%. So there is **no sampler bug**.
- On later guesses, teacher-forced is close **67%** of the time and sampled only **15%**; they give the same answer only 10% of the time.
- So the model reads the next strong onset off the **real orchestra's notes**. Live it won't have them, so 15% is the realistic number.

**Guess models (R18).** Teacher-forced, concerto validation, orchestra dropped; "close" means within one next-strong bin when an onset is coming.

| Model | Weighted loss | Close | Exact |
|---|---|---|---|
| F2 with the orchestra removed (step 0) | 2.157 | 56% | 30% |
| G1 (from F2), best at step 750 | 1.499 | 60% | 33% |
| **G2** (from P3), best at step 1,000 | **1.482** | **60%** | 34% |

Both have next-chord bass top-1 57% and shape top-1 74%. So most of the orchestra model's 67% survives **without** the orchestra.

**A second leak.** In teacher forcing, the earlier guess tokens are the true answers: "next onset in 180 cs" at one slot gives away the next slot. Live, they would be the model's own.

**Being implemented now**
- **`sim_guess_live.py` (Slurm 3322132)** replays each window with every guess being the model's own (greedy next-strong, then next-chord), with the piano and given tokens forced. It covers four cases:
  - G1;
  - G2;
  - F2 with the orchestra removed;
  - F2 with the real orchestra but its own guesses.

  The last case separates the two leaks: how much of the drop to 15% comes from the orchestra, and how much from its own earlier guesses.
- **Then:** plug the best guess model into the sampler, so it fills the orchestra model's next-strong / next-chord slots.
- **Draft report:** `orchestration/docs/simultaneous_overnight_report.md`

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

**cont_r1 result**
- It stopped at step 600 and **overfit**: the best held-out MAESTRO loss was 1.017 at step 200, then 1.054 and 1.101. The concerto and SymphonyNet losses stayed flat (0.42 / 0.55).
- The cause is too little data: 917 MAESTRO lines from 79 scores, each seen about 9 times.
- **Handover samples:** 24 held-out lines cut at a switch, step-200 checkpoint. https://claude.ai/artifact/4HVxWdeLPTEcLH8C8dsRmE
  - Handovers work end to end in both directions.
  - **Main problem:** when the reduction takes over from the piano, it often falls into **fast repeated short chords**. This is texc's density (2–3× real) carried into the training data.
  - Reduction→piano continuations are plausible but sparse in places.

**Queue at 09:35:** r1 reductions `texc_piece_r1_2` and `_3` were still running (4 h 20 m in; tasks 0–1 finished). r2 `texc_piece_r2_0` and `_1` were running on 2 GPUs.

**Being implemented now (round 2, chained so it runs without prompting)**
1. When the r1 reductions finish, r2 generation moves from 2 GPUs to 4 (`texc_piece_r2b_{0..3}`, which resumes where it stopped).
2. Build `cont/data_v2` on mobile01: all 230 r1 reductions plus the r2 reductions done by then, as separate sources, with 6 switch patterns per performance per source. A test build gave 7,920 MAESTRO training lines, against 917 in round 1.
3. Submit **`cont_r2`**, again from `ovn_m1_r6` rather than the overfit r1 checkpoint. Same mix, eval every 200 steps, patience 2.

If `cont_r2`'s reductions are still too busy, the next step is fixing texc's density itself.

---

## Monitor notes (documentation session)
- Sources each hour:
  - each session's transcript: user messages, wrap-up recaps, closing replies, commands run;
  - the Slurm queue, when relevant.
- **Commits:** only this file, `git commit -- OVERNIGHT_STATUS.md`, so other uncommitted work in this repo is never included.
- **10:05: final update.** The hourly job was deleted and `caffeinate` has ended. The file is no longer refreshed automatically.
- **Staying alive overnight (03:45):** keep-awake hold until the session is idle, plus a background `caffeinate -i` until about 10:00, so the hourly job (at :07) can fire. Questions for Joel get a logged default instead of a stop, as instructed via the main session.
- **Pushes:** to `origin/expressifier`, and only when the sole unpushed commits are these status commits. If another session has unpushed commits on the branch, the push is skipped and noted here, so nobody's work is published early.
