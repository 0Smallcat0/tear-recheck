# Plan, written before the main run

**Question.** TeAR corrects the actions of a frozen policy when heat, current or low voltage weakens the arm. Its strongest comparison is an inverse with an assumed capacity `q`: every axis gets `clip(a / q, -1, 1)`. When one axis reaches the limit and the others do not, the motion changes: the translation bends, and translation and rotation no longer finish together. Is it better to give up some speed and keep the motion as it is?

**The change.** `keep6`: compute `a / q` for the six motion axes, then divide all six by the largest absolute value if that is above 1. Same assumed `q`, no training, no extra measurement.

**How it was chosen.** Trial run with seed 900 (run 51247489376, 5 episodes per cell, the paper's eight curves). Success over 480 episodes: frozen policy 40%, assumed inverse 39%, `keep` (translation and rotation scaled separately) 38%, `keep6` 53%. On single tasks: Can 39 / 8 / 14 / 52%, Lift 58 / 82 / 78 / 78%, Square 24 / 26 / 23 / 29%. `keep` is dropped, `keep6` goes into the main run.

**Main run.** The lab's released code at commit `d5bd21f` with its mismatch protocol (`experiments/mismatch/protocol.py`), Lift, Can and Square, low-dimensional robomimic policies (robomimic's own released checkpoints) instead of image policies. Conditions `hot`, `T_mod`, `TC_mod`, `TCV_mod`. 16 capacity curves: the eight of the paper's study and eight new ones from the same sampler (seed 20261223). Seeds 1-5, three episodes per cell: 2,880 episodes per method. Every method starts from the same simulator state.

Methods: frozen policy; assumed inverse; `keep6`; both inverses with the true capacity (upper reference); TeAR trained with the released script (`released`); TeAR trained with the same script and `keep6` targets (`keep6`). Each TeAR version is trained three times (training seeds 42, 0, 1) and its success is the mean of the three.

**Judged by.** For each of the 16 curves, success averaged over tasks and conditions; exact two-sided sign-flip test over the 16 differences, p < 0.05.
1. `keep6` against the assumed inverse and against the frozen policy. The change is worth proposing if it beats both.
2. TeAR with `keep6` targets against TeAR as released.

Results on the eight new curves alone and on each task are reported as well, whatever they show.

**Changed after the start, before any result of the main run was read (23 December 2026, after an outside review).**
- `keep6` was chosen on the paper's eight curves, which are half of the 16. The **main test is therefore the eight new curves alone** (exact sign-flip test, smallest possible p = 0.008), with a 95% bootstrap interval over curves. All 16 curves are the second result.
- New control `same_size`: the assumed inverse, cut axis by axis as released, then shrunk at every step to the length of the `keep6` command. It shows whether `keep6` helps by the shape of the motion or only by being slower.
- New control for question 2: TeAR trained with `group` targets (the axis-by-axis inverse with the same capacity values as the `keep6` targets). The released targets use capacities per joint, so `released` against `keep6` alone changes two things. Three training seeds as well. Each training seed is also reported alone.

**Added after the results of questions 1 and 2 were read (23 December 2026).** The paper's Can adapter was trained with `--sft-input-noise 0.15`, which the runs above leave out. Can is where the two targets differ most, so both TeAR versions are trained again on Can with this noise, three training seeds each, and tested on the same episodes.

**Expected.** 1: a gain of about 10 points against both, mostly from Can, and a small loss against the assumed inverse on Lift. With curves much milder than assumed (`q` above 0.6), a loss against the frozen policy. 2: open; no trial run was made.

**Outcome (added 23 December 2026).** Question 1: `keep6` beats the assumed inverse on every curve; it beats the frozen policy on the paper's curves and ties with it on the new ones, so the first criterion is met only in part. Question 2: met, also with `group` targets and with the input noise. Numbers in the [README](README.md).
