# Overnight status: simultaneous, score_viewer, continuation

**Updated 2026-12-04 03:40 EST** by the documentation session. This file holds only the latest snapshot and is overwritten every hour. Older snapshots are in git history.

| Agent | Session | State at 03:40 | Working on |
|---|---|---|---|
| simultaneous | `local_83ce887c` | waiting on Slurm | training the simultaneous (melody + chord-group) model on the 49 expressified concertos |
| score_viewer | `local_c6adc676` | working | ground-truth chords/skyline from MAESTRO deadpan, and a deterministic online lead-sheet algorithm A |
| continuation | `local_a0681034` (fork of "continuation samples") | publishing samples | texc r1 re-sampled with the corrected (¼-beat) melody rule |

---

## simultaneous

**Goal (Joel, 07:46):** make the simultaneous model *sound good*. Iterate overnight and keep track of the average loss per token type, above all the **strong-onset prediction** loss. Weight the losses as needed, and favour more iterations over squeezing out 0.01 of loss.

**Being implemented now**
- **Data.** `sim_build.py` → `sim_data_v1`: 49 concertos, 2,791 training and 365 validation windows (15 s, plus up to 4 s carry-over past the piano). The orchestra is warped through the exp_gan expressive piano timing, using the rest fix (D17). All but 0.6% of chord groups have their own shape token.
- **Training on Slurm** (hai-res-l40s, hai-res-main). The first two jobs ran out of GPU memory. The fix was halved batches, gradient checkpointing and sdpa attention. Resubmitted as:
  - **3320455**: from scratch;
  - **3320456**: warm start from `ovn_m1_r6`.

  Both were pending a GPU at 03:35. A background watcher wakes the session when they start training or fail. Both are logged in the job tracker.
- **PDMX pretraining data.** Filtering runs on mobile01's CPU and keeps about 28% of pieces so far, roughly 95 h of music if that rate holds. Per D21: a piano plus single-line instrument tracks, the same melody + group reduction, no 10% deletion limit.
- **Token set:**
  - `[SHIFT]`;
  - piano `[ON]` `[VEL]` `[OFF]`;
  - groups `[BASS]` `[SHAPE×N]` `[TOP]` `[DUR]` `[VEL]`;
  - melody `[PITCH]` `[DUR]` `[VEL]`;
  - `[PEDAL]` / `[LONE]`;
  - `[ORCH OFF/ON]`;
  - strong-onset tokens, with `[BLOCK_END]` closing each strong block.

**Open, or waiting on another session**
- **Totentanz (spec D22).** The mislabelled program-0 tracks (otros, TROMPAS, Piccolo, ensamble, ensambe 2 pizz) move to the orchestra side and drop out of the warp knots. The code edits are in the local `texture_score.py` (`PROGRAM_FIX`) and `sim_build.py` (`NOT_PIANO`), but are **not yet deployed or rebuilt**. The main session asked simultaneous to hold `texture_melody` / `sim_build` until then. The current `sim_data_v1` still has the old Totentanz.
- **The two Bach Brandenburg movements are not yet in the data.** The harpsichord is kept as the piano part.
- **Kerberos** expires at 12:56 today. It is renewable with `kinit -R`.

---

## score_viewer

**Goal (Joel, 08:28):**
1. From the **MAESTRO deadpan** (aligned PianoCoRe–MAESTRO), extract the ground-truth skyline, bass line and chords. Appoggiaturas count as one chord: F/C in the bass with a B→A melody is F major, not F-C-B and then F-C-A.
2. Design a deterministic **online algorithm A**, with no AI model, that reads the *expressive* performance and writes a **lead sheet** from the skyline:
   - quantized, with beamed 8ths and so on;
   - chord symbols where relevant, matching the ground truth.
3. Evaluate it on Joel's downloaded logs (`~/Downloads/oplogs`, `sessions`).
4. Build a UI showing the old and new score viewers side by side. The new one is lead sheet only, with no bass.
5. Keep iterating overnight until the result is satisfactory.

**Being implemented now**
- The aligned dataset has been copied from the cluster and split into per-piece JSON. Validation pieces have been chosen.
- A shared **chord module**, so the ground truth and algorithm A use identical chord rules. The ground-truth chords read correctly on Schubert's Moment Musical 3 (Fm, Db, F7/C, Bbm).
- Now testing the appoggiatura rule on synthetic cases. The bass rule has been simplified.
- Still to do: algorithm A (online quantization and beaming), the evaluation against the ground truth, and the side-by-side UI on the oplogs/sessions.

---

## continuation

**Goal:** texc, the continuation texture model. It should keep the melody (skyline) right and fix the accompaniment density.

**Being implemented now**
- **Melody-extraction fix (decided 08:23).** In `overnight/skeleton.py`, a note lasting **at least ¼ beat is never figuration**. The rule is on for texc only (`texc_common.configure_skeleton`) and has been deployed to the cluster. The Bach A minor fugue now keeps 100% of its skyline (previously 26%), and La Campanella's runs stay blocked (20%). The decision is logged in `train_continuation.txt`.
- **Slurm 3320388.** The current model (texc r1) re-sampled with the corrected melody on the same 12 MAESTRO and 12 held-out orchestra windows (T 1.0, min_p 0.1). It finished; the samples are rendered and being published on the listening page (artifact `7u6XLxfYXgUWsVAdqkT5xK`). First look: the skyline is back in the Bach fugue and the accompaniment is calmer.
- **Next, in order:**
  1. diagnose the density problem (a fix may need a density control);
  2. rebuild the data with the ¼-beat rule;
  3. train **texc r2**.

  r1 was trained without the rule, so its samples with the new controls are a mismatch until r2 exists.

---

## Monitor notes (documentation session)
- Sources each hour:
  - each session's transcript: user messages, wrap-up recaps, closing replies, commands run;
  - the Slurm queue, when relevant.
- **Commits:** only this file, `git commit -- OVERNIGHT_STATUS.md`, so other uncommitted work in this repo is never included.
- **Pushes:** to `origin/expressifier`, and only when the sole unpushed commits are these status commits. If another session has unpushed commits on the branch, the push is skipped and noted here, so nobody's work is published early.
