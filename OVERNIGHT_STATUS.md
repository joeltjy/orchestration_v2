# Overnight status: simultaneous, score_viewer, continuation

**Updated 2026-12-04 04:35 EST** by the documentation session. This file holds only the latest snapshot and is overwritten every hour. Older snapshots are in git history.

| Agent | Session | State at 04:35 | Working on |
|---|---|---|---|
| simultaneous | `local_83ce887c` | iterating (round 3) | transposition-augmented runs A3/A4, a sampler clash guard, PDMX pretrain then fine-tune |
| score_viewer | `local_c6adc676` | iterating | online beat/tatum tracking for lead-sheet algorithm A; viewer UI data built |
| continuation | `local_a0681034` | waiting on Slurm | texc r2 retrain; whole-score texc r1 reductions for the continuation model's data |

---

## simultaneous

**Goal (Joel):** make the simultaneous model sound good. Track the loss per token type, especially the strong-onset prediction. Prefer more iterations over squeezing out 0.01 of loss.

**Done since the last update**
- **Data:** the Totentanz fix (D22) is in, as `sim_data_v1b`. The two Bach Brandenburg movements were already in the data (38 and 9 windows).
- **Dropped:** the warm start from `ovn_m1_r6`. Its positions and causal mask don't fit the longer sequences.
- **Fixed:**
  - the sampler's handling of cut shifts;
  - non-orchestra predictions are now treated as "waiting";
  - piano and given positions now carry a small loss. This fixed the sampler flooding: 59.5 notes per window, against 62.5 in the real data.
- **Round 2 (validation, 365 concerto windows):**

| Run | Model | Best weighted loss | Note |
|---|---|---|---|
| A2 | 8 layers × 512 | **2.280** @ 2,500 steps | early-stopped at 3,000 |
| C2 | 12 × 768 | 2.299 | no better than A2, so the model is **data-limited** at 2.8k windows |
| P2 | PDMX only (pretrain) | 2.786 | zero-shot on the concertos |

  - **Strong onsets (A2):** next-strong timing loss 3.16, with 40% landing within 5 cs (21% exact). Next-chord bass top-1 49%, top-3 69%. Shape top-1 71% given the bass.
  - **Weakest token:** melody pitch, loss 4.95, close to uniform over about 140 pitches.
  - **Clashes in samples:** 13.8% of the orchestra's note time clashes with the piano, against 3.1% in the real reduction. By kind: 12% for chord blocks at strong onsets, 19% for free-running melody.

**Being implemented now (round 3)**
- **A3 and A4:** each training window is randomly transposed by −5..+6 semitones, against overfitting. A3 uses dropout 0.1, A4 dropout 0.2.
- **Sampler clash guard (optional):** being compared at two temperatures.
- **P2:** fine-tuned on the concertos once it stops.
- MP3 rendering for the listening page runs on mobile01, not the Mac.

---

## score_viewer

**Goal (Joel, 08:28):**
1. Ground-truth skyline, bass line and chords from the MAESTRO deadpan. Appoggiaturas count as one chord: F/C with a B→A melody is F major.
2. A deterministic **online algorithm A** that turns the *expressive* performance into a quantized, beamed **lead sheet** with chord symbols matching the ground truth.
3. Evaluated on Joel's downloaded oplogs and sessions.
4. A UI with the old and new viewers side by side; the new one is lead sheet only.

**Being implemented now**
- The ground-truth chord module is done (it reads Schubert correctly). Algorithm A now runs over 16 dev pieces.
- **The main problem is beat tracking from the expressive timing.** The session has gone from a simple tracker, to an online dynamic-programming tracker, to a second-order DP with a tempo-jump penalty and a tempo prior. It is now trying a **tatum tracker plus beat grouper** on shorter grouping windows.
  - With the true beats, algorithm A's chord accuracy is measured separately (the oracle-beats mode), which shows how much is lost to beat errors.
  - Chord timing uses sounding lengths, with legato fill.
- **Viewer:**
  - data built for both the logs and MAESTRO;
  - a server added to the launch config;
  - the old view's staff fixed, with clef choice and whole rests;
  - a skyline register rule added.

---

## continuation

**Goal:** texc, the continuation texture model with the corrected (¼-beat) melody. Then the **continuation model**, trained on MAESTRO lines that switch between the piano and the texc reduction. Joel went to sleep at 03:40 and said to keep iterating without questions.

**Decided**
- **Replay mix:**
  - MAESTRO lines alternating piano and reduction: 67.5%;
  - concertos: 20%;
  - SymphonyNet reductions: 12.5%.
- **One reduction per distinct score:** the 424 MAESTRO performances share 127 distinct scores. Each score's reduction is warped onto each of its performances.
- **The continuation model starts from `ovn_m1_r6`.** It has seen MAESTRO piano lines, whereas texc was never trained with a loss on piano tokens.
- **Round 1** of the continuation model uses texc r1 reductions. **Round 2** regenerates them with texc r2.

**Being implemented now**
- **texc r2 rerun** on 1 GPU (Slurm **3320893**, grad accumulation 10, at most 1,500 steps). The first r2 attempt on 2 GPUs (3320645) hung during multi-GPU setup and failed.
- **Whole-score texc r1 reductions** for the 127 scores, as 4 Slurm jobs × 8 processes (about 55 s per window), after a Slurm quirk with the array job.
- **Code that is ready:**
  - texc sampler with a KV cache (matches full recomputation to 7e-5; context 1020);
  - `texc_piece.py`, which writes whole-piece reductions;
  - `cont_build.py`, which builds the switching lines with alignment checks;
  - the trainer's `--model cont` mode;
  - `runs/cont_r1.slurm`.
- **Next:**
  1. sample r2 on the 24 listening windows;
  2. build the continuation lines;
  3. train continuation r1.

---

## Monitor notes (documentation session)
- Sources each hour:
  - each session's transcript: user messages, wrap-up recaps, closing replies, commands run;
  - the Slurm queue, when relevant.
- **Commits:** only this file, `git commit -- OVERNIGHT_STATUS.md`, so other uncommitted work in this repo is never included.
- **Staying alive overnight (03:45):** keep-awake hold until the session is idle, plus a background `caffeinate -i` until about 10:00, so the hourly job (at :07) can fire. Questions for Joel get a logged default instead of a stop, as instructed via the main session.
- **Pushes:** to `origin/expressifier`, and only when the sole unpushed commits are these status commits. If another session has unpushed commits on the branch, the push is skipped and noted here, so nobody's work is published early.
