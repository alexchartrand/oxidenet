# Results

One entry per trained model: what it was, how it was trained, how strong it is, and what
we learned. Add new runs at the top of "Models". The run folder holds the checkpoints,
`metrics.csv`, `curves.png` and the `config.yaml` that reproduces the run.

**Validation losses are only comparable between runs with the same `min-elo`, `val-fraction`
and `seed`**: those define the validation games. Elo and puzzle scores compare all models.

## Summary

| Run | Model | Params | Data | Trained | Val loss | Policy loss | Top-1 | Top-5 | Value acc | Elo | Puzzles |
|---|---|---|---|---|---|---|---|---|---|---|---|
| [loopnet/20261208-204016](#loopnet-20261208-204016) | LoopNet d512, 12+2 layers, moves-left head | 31.1M | OTB, Elo ≥ 2100, + 7% endgames | fine-tune of 20261207-201934, 1 epoch, 725k × 512 | 1.600 | 1.165 | 59.0% | 94.8% | 57.0% | 2263 ± 22 | 72.9% |
| [loopnet/20261207-201934](#loopnet-20261207-201934) | LoopNet d512, 12+2 layers | 31.1M | OTB, Elo ≥ 2100 | 0.9 epoch, 600k × 512 | 1.626 | 1.193 | 58.2% | 94.4% | 56.8% | 2144 ± 23 | 70.8% |
| [mlp/20261206-195510](#mlp-20261206-195510) | MLP 2048 × 3 | 19.6M | OTB, Elo ≥ 1800 | 2 epochs, 1.12M × 1024 | 2.114 | 1.660 | 46.6% | 85.5% | 54.2% | 1272 ± 30 | 41.3% |

Val numbers are from `best.pt` (lowest validation loss), on at most 200 validation batches.

## How we measure

- **Elo**: 200 games against Stockfish 19 limited to `UCI_Elo` (10+0.1, `tscale=5`, colors
  alternate, default UCI options), rated with BayesElo as in DeepMind's searchless_chess
  (`elo`, `mm`, `exactdist`, `ratings`) with Stockfish anchored at its `UCI_Elo`.
  `scripts/elo_match.sh ELO 200 runs/<model>/<run>/best.pt` plays the games and rates them;
  PGN and ratings go next to the checkpoint (`match_sf<ELO>.pgn/.txt`). Pick the level with a
  20-game pilot at 1800 first, so the 200-game score lands near 50% (the rating is most
  precise there). Install the tools on a VM with `scripts/setup_eval.sh`. Stockfish's
  `UCI_Elo` is calibrated at longer time controls and against engines (CCRL scale), so the
  number is approximate and not a human Lichess or FIDE rating.
- **Puzzles**: the 10,000 Lichess puzzles of DeepMind's searchless_chess
  (`data/puzzles.csv`), scored as they do: solved only if every solver move matches the
  solution, or the first move that differs mates. The engine plays the UCI move choice
  (mate-in-one, stalemate and repetition filters included).
  `uv run oxidenet eval puzzles runs/<model>/<run>/best.pt --out runs/<model>/<run>/puzzles.csv`
  prints accuracy by puzzle rating (LoopNet: 1 iteration by default, `--iterations N` for others). Starts from the FEN, not
  the PGN, so the network doesn't see the game's earlier positions.
- **Legality**: does the network know the rules without the legal-move mask? The policy is read
  over every move slot (unmasked) on random positions: top-1 legal; top-5 all legal and the
  legal share of the top 5, over positions with at least 5 legal moves. MLP: the policy head.
  LoopNet: its bilinear prior (iteration 0, from the squares alone), since its final policy only
  scores the legal moves it is given. OTB positions come from the run's held-out games.
  `uv run oxidenet eval legality runs/<model>/<run>/best.pt --data data/sample.oxg --positions 5000`

## Models

### loopnet-20261208-204016

`runs/loopnet/20261208-204016`, config: `runs/loopnet/20261208-204016/config.yaml`
(`configs/loopnet-step2.yaml` with `--lr 1e-4`).

- **Model**: the same LoopNet as loopnet-20261207-201934 (dim 512, 8 heads, 12 square layers,
  2-layer looped block, 1..4 iterations per batch), plus a moves-left head (plies to mate per
  legal move). Started from that run's `best.pt` (`--init-from`); the moves-left head is new.
- **Data**: OTB database, both players ≥ 2100, 2% of games held out (the same validation games
  as the previous run). 7% of every training batch comes from `endgames.oxg`
  (tablebase-perfect mating games); validation is OTB only.
- **Training**: 1 more epoch, batch 512, AdamW peak LR 1e-4 (500 warmup steps, cosine to 0),
  moves-left weight 0.1, AMP + `torch.compile`, GPU VM, 28.9 h (725k steps). `best.pt` is step
  720k, `last.pt` the end of the epoch (val loss the same to 4 decimals).
- **Results**:
  - Val: loss 1.600, policy 1.165, value 0.863, top-1 59.0%, top-5 94.8%, value acc 57.0%,
    moves-left 0.037. The loss includes 0.1 × moves-left (0.004), so it is 1.596 against the
    previous run's 1.626 on the same terms.
  - Elo: **2263** (+22 / −22) against Stockfish 19 at `UCI_Elo` 2300: 200 games, +77 =27 −96
    (45%); White +38 =15 −47, Black +39 =12 −49. A second 200-game match at `UCI_Elo` 2100
    gives **2208** (+23 / −22): +117 =20 −63 (64%); White +60 =10 −30, Black +57 =10 −33.
    20-game pilot at 2000: +8 =4 −8, BayesElo 1998 (± 63); the pilot at 1800 broke after two
    unfinished games (cutechess-cli AppImage, since rebuilt from source in `setup_eval.sh`).
    `--iterations 1`, 1 CPU thread on the GPU VM. Games and ratings:
    `match_sf2300/2100/2000.pgn/.txt` in the run.
    - The two 200-game matches disagree by 55 (about 2 standard errors): Stockfish's
      `UCI_Elo` levels aren't spaced exactly. 2263 is the headline number, being nearer 50%.
      Either way it is stronger than the previous run: at nearly the same level (2100 vs
      2050) it scores 64% vs 62% and rates 2208 vs 2144.
    - All wins end in mate (117 at 2100, 77 at 2300). Draws: 15 + 19 threefold repetitions,
      5 + 8 insufficient material. After a lasting lead (≥ +3 material for 8+ plies): 9 of
      the 20 draws at 2100 (2 after ≥ +5) and 7 of 27 at 2300 (3), as in the previous run.
    - Losses: 4 of 63 at 2100 and 7 of 96 at 2300 came after a lasting ≥ +3 lead (0 and 2
      after ≥ +5).
    - Mates no faster: from the start of a lasting ≥ +5 lead to mate takes a median of 24
      plies at 2100 and 27 at 2300, against 25 in the previous run's match.
    - 0.07 s per move (max 0.10 s), Stockfish 0.27 s. Median game 18 s, 105-107 plies.
  - Puzzles: **72.9%** of DeepMind's 10k (`best.pt`, 1 iteration). By rating: <1000 94.9%,
    1000-1499 84.3%, 1500-1999 65.7%, 2000-2499 39.7%, 2500+ 13.7%. Per puzzle:
    `puzzles.csv`, report `puzzles.md` in the run. Against the previous run at 1 iteration
    (70.8%): 464 puzzles gained, 248 lost, better in every rating bucket (+1.4 to +2.8 points).
  - Legality (prior, unmasked, 5000 positions): OTB held-out top-1 legal 30.3%, top-5 all
    legal 0.0%, top-5 legal share 11.8%; endgames 36.3% / 0.3% / 18.7%. Endgames are no longer
    a held-out test: this run trained on `endgames.oxg`.
- **Learned**:
  - The extra epoch helps everywhere: val loss −0.03, top-1 +0.8, puzzles +2.1 points, roughly
    +60 to +120 Elo. Still improving slowly at the end (val loss −0.003 over the last 120k
    steps, as the LR reached 0); train ≈ val, no overfitting.
  - Restarting the LR costs first: val loss rose from 1.626 to 1.656 after 40k steps (the LR
    back up to 1e-4, the endgames and the new head) and only got back to the start at ~360k
    steps, half the epoch. A lower peak LR or a shorter warm restart might reach the same
    point sooner.
  - The endgames and the moves-left head don't show in the games: just as many draws after
    a lasting material lead, and no faster mates. Of the 16 such draws, 9 end with ≤ 5 pieces
    on the board, the kind of position the endgame games cover, and 4 end by insufficient
    material after the lead was given back; 6 are repetitions with 9+ pieces. 7% of batches
    over one epoch doesn't carry over to play, or the endgames (pawnless, ≤ 4 pieces) are
    too far from the endings it reaches. The moves-left head only acts once the value head
    sees a win.
  - The prior knows the rules a little better (top-1 legal 25% → 30% on OTB), with no loss
    aimed at it: more training sharpens its move geometry.
  - Value head barely moves again (57.0% vs 56.8%).

### loopnet-20261207-201934

`runs/loopnet/20261207-201934`, config: `runs/loopnet/20261207-201934/config.yaml`.

- **Model**: LoopNet, a transformer over the 64 squares (dim 512, 8 heads, 12 layers) plus a
  2-layer looped block that refines the legal-move tokens, 1..4 iterations per batch.
  Policy, value (W/D/L). No moves-left head.
- **Data**: OTB database, both players ≥ 2100, 2% of games held out. No endgame games.
- **Training**: 1 epoch planned, batch 512, AdamW peak LR 5e-4 (500 warmup steps, cosine to
  0), AMP + `torch.compile`, GPU VM. Stopped at step ~605k (0.90 epoch, LR already ~1e-5),
  ~24 h. `best.pt` is step 600k.
- **Results**:
  - Val: loss 1.626, policy 1.193, value 0.867, top-1 58.2%, top-5 94.4%, value acc 56.8%.
  - Elo: **2144** (+23 / −22) against Stockfish 19 at `UCI_Elo` 2050: 200 games, +112 =24 −64
    (62%), alike with White (+57 =11 −32) and Black (+55 =13 −32). `--iterations 1`,
    1 CPU thread, on the GPU VM while another run trained. 20-game pilot at 1800: +16 =2 −2,
    BayesElo 2054 (+87 / −68). Games and ratings: `match_sf2050.pgn/.txt`,
    `match_sf1800.pgn/.txt` in the run.
    - All 112 wins end in mate. Draws: 17 threefold repetitions, 6 insufficient material,
      1 stalemate (Stockfish's rook sacrifice left OxideNET one legal move, the capture).
      9 of the 24 draws came after OxideNET held ≥ +3 material for 8+ plies (3 after ≥ +5).
    - The losses are real: only 2 of 64 come after OxideNET held ≥ +5 material for 8+ plies.
    - OxideNET spends 0.07 s per move (one forward pass, max 0.10 s) and Stockfish 0.26 s, so
      the 10+0.1 clock never matters to OxideNET. Games last 19 s and 107 plies (median).
  - Puzzles: 70.8% of DeepMind's 10k (`best.pt`, 4 iterations). By rating: <1000 93.5%,
    1000-1499 82%, 1500-1999 63%, 2000-2499 37%, 2500+ 11%. Per puzzle: `puzzles.csv` in the run.
  - Puzzles by loop iterations (`--iterations`, `puzzles_it<N>.md/.csv` in the run):

    | Iterations | 0 | 1 | 2 | 4 (trained max) | 8 |
    |---|---|---|---|---|---|
    | Solved | 70.6% | 70.8% | 70.8% | 70.8% | 70.8% |
    | Time for 10k (CPU, 4 threads) | 396 s | 511 s | 652 s | 810 s | 1551 s |

    0 → 1 changes 152 puzzles (86 gained, 66 lost); 1 → 2 changes 1; 2, 4 and 8 give
    identical results.
  - Legality (prior, unmasked, 5000 positions; OTB from `sample.oxg` held-out games):
    OTB top-1 legal 25.3%, top-5 all legal 0.0%, top-5 legal share 9.8%; endgames
    (`endgames.oxg`, not trained on) 24.5% / 0.2% / 13.2%.
- **Learned**:
  - The looped block does almost nothing: one iteration adds 0.2 points over the prior alone,
    and further iterations converge to the same moves, even 8, beyond the trained maximum.
    The "more thinking" of the design (loopnet.md) doesn't happen yet; the encoder does the work. So for
    play, `--iterations 1` gives the same strength for less time.
  - Far better at predicting moves than the MLP: top-1 58% vs 47%, top-5 94% vs 86%. It
    passed the MLP's final val loss after only 80k steps (12% of an epoch), though the
    stricter Elo filter (2100) makes its validation games somewhat easier to predict.
  - Still improving when it stopped (val loss -0.01 per 40k steps at the end): no
    overfitting, train loss ≈ val loss. More data / epochs should still help.
  - Value head barely moves (val loss 0.94 → 0.87, accuracy 52% → 57%): game results are
    a noisy target, shared by every position of a game.
  - ~4× slower per sample than the MLP (600k × 512 in 24 h vs 1.12M × 1024 in 5.6 h).
  - Plays at about 2140 on Stockfish's `UCI_Elo` scale with no search, one network call per
    move.
  - With the UCI's mate-in-one, stalemate and repetition filters it does finish won games:
    every win in the Elo match is a mate. Some won positions still end drawn (9 of 24 draws
    after a lasting ≥ +3 lead), mostly by repetition: the filters don't make the policy
    prefer progress (see "Lessons across runs").

### mlp-20261206-195510

`runs/mlp/20261206-195510`, config: `runs/mlp/20261206-195510/config.yaml`.

- **Model**: MLP over the board planes, 3 hidden layers of 2048. Policy and value (W/D/L).
- **Data**: OTB database, both players ≥ 1800, 2% of games held out.
- **Training**: 2 epochs, batch 1024, AdamW peak LR 1e-3 (500 warmup steps, cosine to 0),
  AMP, GPU VM, 5.6 h. `best.pt` is the last step.
- **Results**:
  - Val: loss 2.114, policy 1.660, value 0.908, top-1 46.6%, top-5 85.5%, value acc 54.2%.
  - Elo: **1272** (+28 / −32) against Stockfish 19 at `UCI_Elo` 1600: 200 games, +27 =6 −167
    (15%); White +17 =3 −80, Black +10 =3 −87. 1 CPU thread, on the GPU VM while another run
    trained. 20-game pilot at 1800: +4 =1 −15, BayesElo 1601 (+67 / −81). Games and ratings:
    `match_sf1600.pgn/.txt`, `match_sf1800.pgn/.txt` in the run.
    - Less precise than the LoopNet number: 15% is far from the 50% where BayesElo is most
      precise, and the pilot disagrees by ~330 (only 4 wins in 20 games). Stockfish can't go
      lower than `UCI_Elo` 1320; a 200-game match there would land closer to 50%.
    - All 27 wins end in mate. Draws: 3 insufficient material, 2 threefold repetitions,
      1 fifty-move rule. 12 of the 167 losses came after it held ≥ +3 material for 8+ plies
      (3 after ≥ +5).
    - 0.005 s per move (Stockfish 0.28 s). Median game 95 plies.
  - Puzzles: 41.3% of DeepMind's 10k (`best.pt`). By rating: <1000 75.2%, 1000-1499 50%,
    1500-1999 24%, 2000-2499 8.6%, 2500+ 2.5%. Per puzzle: `puzzles.csv` in the run.
  - Legality (policy, unmasked, 5000 positions; OTB from `sample.oxg` held-out games):
    OTB top-1 legal 0.0%, top-5 all legal 0.0%, top-5 legal share 0.3%; endgames
    (`endgames.oxg`, not trained on) 0.0% / 0.0% / 0.0%.
- **Learned**:
  - Val loss kept falling until the end, flattening only as the LR decayed: no
    overfitting in 2 epochs (train 2.105, val 2.114).
  - Most of the gain came early: top-1 38.5% after 50k steps, 43.4% after epoch 1, 46.6%
    after epoch 2. The second epoch added ~3 points.
  - Value head plateaued near 0.91 loss / 54% accuracy.
  - Plays at about 1270 on Stockfish's `UCI_Elo` scale, ~870 below LoopNet.
  - With the UCI filters it mates in every win; it mostly loses on blunders rather than
    failing to convert.

## ThinkNet endgame sandbox (step 1)

Self-play from zero on KRvK, KQvK and KRRvK (`uv run python -m oxidenet.sandbox`), tiny LoopNet
(d64, 2+1 layers, 140k params), CPU, 256 games and 200 steps of 256 per generation, gamma 0.97,
tau 0.02, twofold repetition = draw. Evaluated after every generation on fixed positions: value
against the exact gamma^DTM (sign accuracy, correlation within the winning side), and the mate test
(attacker to move vs a perfect tablebase defender, 50 positions per endgame) with the policy alone
and with the 1-ply lookahead (argmax of -gamma V(child)). Runs in `runs/sandbox/`.

| Run (2026-12-10) | Start positions | Value target | Act | Gens | V sign | V corr (win) | Policy mate | Lookahead mate |
|---|---|---|---|---|---|---|---|---|
| first-prior | uniform | TD(0) | prior, T = 1 | 4 (stopped) | 0.58 | 0.68 | 1% | 16% |
| curriculum-prior | DTM ≤ 3 + 2/gen | TD(0) | prior, T = 1 | 2 (stopped) | 0.58 | 0.12 | 0% | 19% |
| curriculum-max-lookahead | DTM ≤ 3 + 2/gen (31 at gen 15) | max_a q | 1-ply lookahead, T = 1 | 15 | 1.00 | 0.48 | 17% | 61% |

Last run per endgame, gen 15: lookahead mate rate KRRvK 92% (+3.5 plies over DTM), KQvK 72%
(+27), KRvK 18% (+24); policy alone 24% / 26% / 0%.

Lessons:
- **From zero, sampling the raw policy never gets going.** ~87% of games end in repetition
  draws, ~2% in mate, so V(child) is the same for every move, the 1-ply targets are flat and
  TD(0) along the played line never sees a mate. A DTM curriculum alone didn't fix it.
- **What works: bootstrap from every child, act with the lookahead.** The `max` value target
  sets V(s) = max_a q(a), so every visited mate-in-one gets its exact value at once, and acting
  from softmax(q / tau) plays those mates. Values then spread back from mate (sign accuracy 1.0
  from gen 6) and the policy starts distilling the lookahead (0% to 17%).
- **KRvK is the hardest** (DTM up to 31 plies, needs a plan, not a 1-ply hunt): 18% after
  15 generations. Next: longer runs, n-step / TD(lambda) with the lookahead actor, then the
  thinker (depth D lines) to see whether lookahead beyond 1 ply finds the KRK mates.

### Policy gradient vs the 1-ply target (from the same checkpoint)

All three continue gen 15 of curriculum-max-lookahead (policy mate 17%, lookahead mate 61%) for 10
generations: same seed, same `max` value target (the critic), start positions at any DTM
(`--start-dtm 0`), fresh optimizer. Only the policy loss and the actor differ. `pg` is actor-critic,
-w · A · log pi(move) - 0.01 · H(pi), with A = q(move) - V(s) scaled by its batch std and
w = min(pi(move) / mu(move), 2), mu being the probability the actor gave the move.

| Run (2026-12-10) | Policy loss | Act | Buffer | V corr (win) | Policy mate | Lookahead mate | Self-play mate |
|---|---|---|---|---|---|---|---|
| ft-1ply | 1-ply CE | lookahead | 4 gens | 0.64 | **27%** | **84%** | 51% |
| ft-pg-prior | pg | prior (on-policy) | 1 gen | 0.33 | 0% | 27% | 0% |
| ft-pg-lookahead | pg, importance-weighted | lookahead | 4 gens | 0.51 | 1% | 71% | 38% |

Gen 10, per endgame (KRvK / KQvK / KRRvK): ft-1ply lookahead 70% / 88% / 94%, policy 4% / 24% / 54%;
ft-pg-lookahead lookahead 48% / 66% / 100%, policy 0% / 0% / 4%. The mate test has 50 positions per
endgame, so differences under ~10 points are noise.

Lessons:
- **The 1-ply target wins clearly.** Continuing it keeps improving both the policy (17% to 27%) and
  the lookahead (61% to 84%, KRvK 18% to 70%).
- **On-policy actor-critic collapses.** From gen 2 every self-play game is a repetition draw in ~10
  plies, the policy forgets how to mate (17% to 0%), and with only draws in the buffer the critic
  degrades too (V corr 0.48 to 0.33, lookahead 61% to 27%). One sampled move with a noisy advantage
  per position is far weaker than a target over every legal move, and once games stop reaching mate
  there is no positive signal left to recover from.
- **Off-policy pg is stable but doesn't teach the policy.** With the lookahead acting, the critic and
  the lookahead keep improving (the value target doesn't depend on the policy loss), but the policy
  falls to ~1%: the lookahead's moves are mostly ones pi gives low probability, so the clipped
  weights are small and the entropy bonus dominates.
- Keep the 1-ply target (thinknet.md, "Self-play basics") for ThinkNet's policy; it is also free, since every
  child is already evaluated.

## ThinkNet v1 in the endgame sandbox (step 2)

think-ft-lookahead (2026-12-10, GPU.ai RTX 3080, ~17 s per generation): ThinkNet warm-started
from ft-1ply gen 10 (its LoopNet becomes the prior, `--prior-iterations 1`; the reader is new),
K = 4 lines of depth D = 4, 2 reader layers, 229k params. 20 generations of 256 games and 200 steps
of 256, start positions at any DTM, moves sampled from the 1-ply lookahead, `max` value target,
final policy trained on the 1-ply target (`--final-target 1ply`), prior distilled from the final
policy, `--no-line-grad`. Mate test as in step 1 (50 positions per endgame); "thinker_nomem" is the
same model with its memory tokens dropped.

| Gen | Self-play mate | Policy mate | Lookahead mate | Thinker mate | Thinker, no memory |
|---|---|---|---|---|---|
| 1 | 56% | 35% | 87% | 34% | 35% |
| 8 | 63% | 46% | 90% | 69% | 48% |
| 12 | 68% | 55% | 96% | 94% | 65% |
| 20 | 82% | 72% | 100% | 97% | 69% |

Gen 20 per endgame (KRvK / KQvK / KRRvK): thinker 92% / 100% / 100%, no memory 38% / 86% / 82%,
policy 38% / 82% / 96%. Value sign accuracy 1.00, correlation (win side) 0.66 to 0.84.

Ablation on gen 20 (`uv run python -m oxidenet.sandbox.ablation`, K = 4). Mate in n is solved when
the attacker mates a perfect defender within the DTM (2n - 1 plies); 30 positions per endgame and
per n (90 per column, so differences under ~10 points are noise). Mate rate: any length up to 200
plies, 50 positions per endgame.

| | Mate in 1 | in 2 | in 3 | in 4 | in 5 | Mate rate | Excess plies |
|---|---|---|---|---|---|---|---|
| prior | 72% | 41% | 36% | 19% | 17% | 69% | +4.1 |
| D = 1 | 84% | 67% | 48% | 46% | 31% | 93% | +4.9 |
| D = 2 | 84% | 72% | 47% | 47% | 31% | 97% | +4.9 |
| D = 4 (trained) | 86% | 76% | 47% | 50% | 30% | 99% | +6.0 |
| D = 8 | 86% | 76% | 44% | 50% | 31% | 97% | +5.2 |
| D = 4, memory dropped | 64% | 40% | 31% | 20% | 17% | 69% | +6.6 |
| D = 4, memory shuffled | 64% | 32% | 23% | 13% | 10% | 53% | +13.3 |

(Dropped memory is identical at every D, and so is D = 0.)

Lessons:
- **The reader uses the lines** (the check LoopNet failed). Dropping the memory takes the thinker
  back to the prior's level (97% to 69%), and another position's lines are worse than none (53%):
  the reader trusts what the lines report. The gap opens at gen 8 and stays.
- **It is a 1-ply reader of the top-4 moves, not a deeper one.** D = 1 gives almost all of the gain;
  D = 2, 4, 8 are within noise of it, even on mate in 3 to 5. Nothing rewards depth: the final
  policy's target is the 1-ply lookahead.
- **Top-K limits it.** Mate in 1 stays at ~86%: when the mating move isn't in the prior's top 4, no
  line plays it. The 1-ply lookahead over every legal move is still the best player (100%).
- **The prior distills the thinker:** policy mate 35% to 72%, KRvK 4% (ft-1ply) to 38%.
- Next: the self-amplification target (`--final-target mix`: half 1-ply, half the thinker with
  2K = 8 lines of 2D = 8 plies) so that depth pays, acting with the thinker.

### Self-amplification target vs the 1-ply target (from the same checkpoint)

Both continue think-ft-lookahead gen 20 for 20 generations, acting with the thinker (`--act
thinker`), same seed and settings otherwise; fresh optimizer. think-mix trains the final policy on
`--final-target mix` (half the 1-ply target, half the final policy of the thinker with K = 8, D = 8
at the same root; 22 s per generation), think-1ply-ctrl on the 1-ply target (16 s per generation).

Per-generation mate test at gen 20: thinker 99% / 100%, prior 97% / 92%, 1-ply lookahead 100% /
100% (mix / control). The mate rate no longer separates the models; mate in n within the DTM does.

Long ablation on both gen-20 checkpoints (`--positions 100`: 300 positions per column, the same
positions for both; differences under ~4 points are noise):

| Mate in n solved | 3 | 4 | 5 | 6 | 7 | Excess plies |
|---|---|---|---|---|---|---|
| prior, control | 53% | 49% | 28% | 25% | 16% | +5.5 |
| prior, mix | 56% | 55% | 35% | 27% | 27% | +4.5 |
| D = 1, control | 64% | 57% | 37% | 27% | 18% | +3.5 |
| D = 1, mix | 67% | 58% | 41% | 28% | 28% | +2.9 |
| D = 4, control | 70% | 59% | 41% | 29% | 22% | +2.9 |
| D = 4, mix | 70% | 62% | 45% | 35% | 31% | +2.7 |
| D = 8, control | 67% | 60% | 39% | 29% | 22% | +3.2 |
| D = 8, mix | 71% | 62% | 45% | 35% | 28% | +2.5 |
| memory dropped, control | 51% | 46% | 27% | 23% | 18% | +4.7 |
| memory dropped, mix | 54% | 50% | 33% | 24% | 23% | +4.3 |

(A first ablation with 30 positions per endgame showed mate in 5 at 57% vs 37%; with 300
positions the gap is 45% vs 41%. Small ablations are not enough at this level.)

Lessons:
- **Most of the gain after think-ft-lookahead came from training longer with the thinker acting,
  not from the target.** Both runs end at the same mate rate and similar excess plies.
- **The mix target helps a little on long mates, and the gap grows with n:** 0, +3, +4, +6, +9
  points at D = 4 for mate in 3 to 7. Most of it is in the prior (mate in 7: 27% vs 16%), which
  distills a final policy that was itself trained toward the deeper thinker.
- **Depth beyond 2 plies is still unused.** D = 1 to D = 2 adds 1 to 7 points; D = 4 and D = 8 add
  nothing more, even on mate in 6 and 7, which need lines of 11 to 13 plies. The lines follow the
  prior's top reply for the defender, not the best defence, and the reader gets nothing from
  their ends.
- **The lines are still read:** dropping the memory costs 8 to 19 points at D = 4.
- Mix costs ~40% more self-play time (the bigger thinker at every position).

### How well the prior defends inside the lines

`uv run python -m oxidenet.sandbox.defense runs/sandbox/<run>/gen-020.pt` (200 attacker-to-move roots per
endgame, the prior's top-4 attacker moves played from each: the positions the lines reach at ply 2). Is
the defender's best reply (the longest mate, from the tablebase) the prior's top reply?

| | Best reply is top 1 | in top 2 | in top 3 | Plies of mate lost by top 1 |
|---|---|---|---|---|
| think-mix | 88% | 97% | 99% | 0.3 |
| think-1ply-ctrl | 88% | 97% | 100% | 0.3 |

(Per endgame within 85% to 90%.) The lines' defender is nearly perfect, so their ends are not
misleading because of weak defence: branching on the defender's replies can only add a little. What
holds depth back is the target, which never rewards what the line ends say.

### The lines' D-ply backup as the target (think-backup-wide, think-backup-wide-b2)

Both continue think-mix gen 20 for 20 generations with the settings of think-mix (`--start-dtm 0`,
K = 4, D = 4, acting with the thinker), but `--final-target backup --value-target backup --wide`;
think-backup-wide-b2 adds `--branch 2` (the defender's top-2 replies at ply 2: 8 lines). Both ran at
the same time on one RTX 3090: 32 to 35 s per generation (backup-wide), 32 to 40 s (b2).

Long ablation on the gen-20 checkpoints (`--positions 100`, same positions as think-mix's; mate in n
solved, then excess plies). The ablation keeps each run's own B, so b2 reads 8 lines and the others 4.

| Mate in n solved | 3 | 4 | 5 | 6 | 7 | Excess plies |
|---|---|---|---|---|---|---|
| prior, mix | 56% | 55% | 35% | 27% | 27% | +4.5 |
| prior, backup-wide | 64% | 58% | 36% | 30% | 31% | +4.6 |
| prior, b2 | 68% | 66% | 49% | 39% | 43% | +3.0 |
| D = 1, mix | 67% | 58% | 41% | 28% | 28% | +2.9 |
| D = 1, backup-wide | 62% | 47% | 32% | 23% | 18% | +6.5 |
| D = 1, b2 | 75% | 69% | 51% | 35% | 33% | +3.6 |
| D = 2, mix | 69% | 61% | 43% | 35% | 31% | +2.2 |
| D = 2, backup-wide | 63% | 44% | 31% | 20% | 14% | +6.2 |
| D = 2, b2 | 74% | 66% | 51% | 38% | 35% | +3.1 |
| D = 4, mix | 70% | 62% | 45% | 35% | 31% | +2.7 |
| D = 4, backup-wide | 80% | 61% | 43% | 32% | 31% | +4.7 |
| D = 4, b2 | 83% | 76% | 60% | 55% | 46% | +1.8 |
| D = 8, mix | 71% | 62% | 45% | 35% | 28% | +2.5 |
| D = 8, backup-wide | 65% | 44% | 29% | 18% | 11% | +6.4 |
| D = 8, b2 | 81% | 72% | 56% | 51% | 45% | +2.0 |
| memory dropped, mix | 54% | 50% | 33% | 24% | 23% | +4.3 |
| memory dropped, backup-wide | 56% | 51% | 32% | 27% | 24% | +6.5 |
| memory dropped, b2 | 68% | 65% | 47% | 38% | 37% | +3.2 |

Per-generation evaluation at gen 20 (mix / backup-wide / b2): thinker mate 99% / 99% / 100% (excess
+2.5 / +4.9 / +2.4), 1-ply lookahead mate 100% / 83% / 98%, value correlation on the losing side
0.94 / 0.73 / 0.87.

Lessons:
- **With branching, depth pays for the first time.** b2 at D = 4 against D = 1: +8, +7, +9, +20,
  +13 points for mate in 3 to 7 (D = 1 to D = 2 adds nothing; D = 8 is within noise of D = 4). Against
  think-mix at D = 4: +13 to +20 points, and fewer excess plies (+1.8 vs +2.7).
- **The network itself improved, not only the reading:** b2's prior gains 9 to 16 points over
  think-mix's prior, and its memory-dropped thinker is at the level of think-mix's full thinker.
- **Without branching the backup target overfits to the trained depth.** backup-wide works at
  D = 4 only (mate in 3: 80%, the rest at think-mix's level); at D = 1, 2 and 8 it is worse than
  with no memory at all. Its value head got worse too (lookahead mate 100% to 83%, losing-side
  correlation 0.94 to 0.73). b2, the same run with `--branch 2`, has neither problem.
- One seed each.

Equal-compute check (same 300 positions per column): think-mix read with K = 8 lines (b2's count),
and b2 read with `--branch 1` (K = 4 lines, think-mix's count).

| Mate in n solved | 3 | 4 | 5 | 6 | 7 | Excess plies |
|---|---|---|---|---|---|---|
| D = 4, mix, K = 4 | 70% | 62% | 45% | 35% | 31% | +2.7 |
| D = 4, mix, K = 8 | 69% | 63% | 43% | 35% | 33% | +2.4 |
| D = 8, mix, K = 8 | 67% | 62% | 44% | 34% | 28% | +2.4 |
| D = 1, b2, B = 1 | 75% | 69% | 51% | 35% | 33% | +3.6 |
| D = 4, b2, B = 1 | 84% | 74% | 55% | 51% | 43% | +2.3 |
| D = 8, b2, B = 1 | 81% | 70% | 49% | 46% | 39% | +2.6 |
| D = 4, b2, B = 2 | 83% | 76% | 60% | 55% | 46% | +1.8 |

Short mates (`--mate-in 1,2`, 300 positions per column; K = 4, the run's B):

| | Mate in 1 | in 2 |
|---|---|---|
| prior: mix / backup-wide / b2 | 77% / 79% / 80% | 69% / 71% / 77% |
| D = 4: mix / backup-wide / b2 | 90% / 99% / 100% | 80% / 94% / 94% |
| memory dropped: mix / backup-wide / b2 | 74% / 79% / 79% | 64% / 72% / 78% |

- **More lines at test time don't explain b2's gain.** think-mix with 8 lines is at its 4-line
  level. b2 with 4 lines (B = 1) is still +10 to +16 points over think-mix at the same compute,
  and D = 4 still beats D = 1 by 9 to 18 points.
- **Branching helps in training, barely at test time.** backup-wide and b2 differ only by
  `--branch 2` in training. Read with the same 4 lines at D = 4, b2 is ahead by +4, +13, +12, +19,
  +12 points for mate in 3 to 7 (backup-wide 80% / 61% / 43% / 32% / 31%), and it holds up at every
  D while backup-wide only works at D = 4. Reading b2 with B = 2 instead of B = 1 adds only −1, +2,
  +5, +4, +3 points, at or near noise (~4 points).
- **Why branching helps in training is open.** `--branch 2` changes two things at once: the target
  (min over the defender's top-2 replies, possibly less optimistic than the top reply alone) and
  the self-play (b2 acts with 8 lines, so a stronger thinker plays its games). The defense check
  (top reply best 88% of the time) suggested branching would be a small lever; in training it is
  not. Separating the two needs branching for the target only while acting with B = 1, which no
  flag does yet.
- **`--wide` removes the top-K cap:** mate in 1 goes from 90% to 99 to 100%, mate in 2 from 80% to
  94% (the memory-dropped rows show it is the reader, not the prior).

### Why branching helps in training but not at play time; B = 3 (think-backup-wide-b3)

The branch at ply 2 is on the reply of the side *not* to move at the root. Mate tests only give the
thinker attacker-to-move roots, so at play time it branches on the defender's reply. Self-play trains on
every position, and at half of them the defender is to move: there it branches on the **attacker's**
reply. The defense check measured only the first case. The other half
(`uv run python scripts/attacker_reply_check.py <gen.pt>`, 600 defender-to-move roots, after the
prior's top-4 defender moves; is the prior's top attacker reply a fastest mate?):

| | Best reply is top 1 | in top 2 | in top 3 |
|---|---|---|---|
| defender replying (defense check, think-mix) | 88% | 97% | 99% |
| attacker replying, think-mix | 65% | 79% | 85% |
| attacker replying, backup-wide / b2 / b3 | 63% / 67% / 67% | 78% / 82% / 80% | 86% / 88% / 87% |

Target check (`uv run python scripts/branch_target_check.py <gen.pt> 300 out.json`): the
training targets (K = 4, D = 4, `line_backup`) built with B = 1, 2, 3 by the same network on 900
random tablebase positions, against the exact ±γ^DTM. The value target z = max_a q_backup(a):

| Network (gen 20) | corr, attacker to move, B = 1 / 2 / 3 | corr, defender to move, B = 1 / 2 / 3 | z − exact, defender to move, B = 1 / 2 / 3 |
|---|---|---|---|
| think-mix (start of both runs) | 0.98 / 0.98 / 0.98 | 0.64 / 0.87 / 0.94 | +0.16 / +0.11 / +0.09 |
| backup-wide (B = 1) | 0.94 / 0.95 / 0.95 | 0.64 / 0.77 / 0.80 | +0.26 / +0.20 / +0.18 |
| b2 | 0.96 / 0.96 / 0.96 | 0.64 / 0.82 / 0.90 | +0.09 / +0.06 / +0.04 |
| b3 | 0.97 / 0.97 / 0.97 | 0.59 / 0.80 / 0.87 | +0.11 / +0.06 / +0.05 |

think-backup-wide-b3 continues think-mix gen 20 for 20 generations with b2's settings but
`--branch 3` (12 lines; 38 to 41 s per generation, alone on the RTX 3090). Long ablation (`--positions
100`, mate in 3 to 7, same positions as before), and the same checkpoint read with `--branch 1`:

| Mate in n solved | 3 | 4 | 5 | 6 | 7 | Excess plies |
|---|---|---|---|---|---|---|
| prior, b3 | 68% | 67% | 49% | 43% | 43% | +3.3 |
| D = 1, b3 | 73% | 65% | 44% | 37% | 33% | +3.0 |
| D = 2, b3 | 77% | 72% | 49% | 47% | 38% | +2.6 |
| D = 4, b3 | 88% | 81% | 64% | 57% | 60% | +1.7 |
| D = 8, b3 | 86% | 81% | 63% | 57% | 61% | +3.1 |
| memory dropped, b3 | 68% | 67% | 50% | 42% | 39% | +2.0 |
| D = 4, b3, B = 1 | 85% | 76% | 59% | 55% | 51% | +1.9 |
| D = 4, b2, B = 1 (above) | 84% | 74% | 55% | 51% | 43% | +2.3 |
| D = 4, b2, B = 2 (above) | 83% | 76% | 60% | 55% | 46% | +1.8 |

Per-generation evaluation at gen 20 (backup-wide / b2 / b3): thinker excess +4.9 / +2.4 / +1.9,
1-ply lookahead mate 83% / 98% / 99%, value correlation on the losing side 0.73 / 0.87 / 0.91.

Lessons:
- **Branching repairs the targets at defender-to-move roots, which play never visits.** At attacker
  roots, B changes the value target by nothing (correlation 0.98 at every B). At defender roots, the
  B = 1 target follows one attacker reply, which misses the fastest mate a third of the time, and the
  max over the defender's moves picks those lines: z is optimistic (+0.16) and poorly ordered
  (correlation 0.64). B = 2 takes it to 0.87, B = 3 to 0.94.
- **The error feeds back through the value head.** Both value heads learn z, and the prior's value
  head scores the next generation's lines. 20 generations on B = 1 targets made the targets more
  optimistic (+0.16 to +0.26) and the losing-side value worse (0.94 to 0.73); 20 on B = 2 made them
  less so (+0.09).
- **The attacker's thinker reads defender-to-move values**: every child's value (`--wide`), the
  memory tokens at plies 0 and 2, the 1-ply q of moves without a line. So the repair shows up in
  the attacker's play even read with B = 1, while branching at play time only splits on defender
  replies the prior already gets right.
- **B = 3 helps more, in smaller steps.** Over b2 at D = 4: +5, +5, +4, +2, +14 points for mate
  in 3 to 7 (mate in 7 is the only gap well above noise). Read with 4 lines it is +1, +2, +4, +4, +8
  over b2, against +4, +13, +12, +19, +12 from B = 1 to B = 2. The target check predicted the
  shape: +0.24 of correlation from B = 1 to 2, +0.07 from 2 to 3.
- Its own targets are as optimistic as b2's (+0.05 vs +0.06). The remaining optimism is probably
  the unbranched second opponent move (ply 4). One seed each; the target check uses random
  tablebase positions, not self-play positions; acting with K × B lines is still confounded with
  the target.
- **The training-vs-play asymmetry is a property of the sandbox, not of branching.** The defender is a
  bare king: at most 8 moves, one rule (stay off the edge), a position lost whatever it plays, so its
  replies are easy to predict and its mistakes cost only a few plies of mate. The mate tests also
  only put the thinker on the attacking side. In full chess both sides have many plausible moves and
  the thinker plays both, so branching should matter at play time too. What should carry over is the
  mechanism: a single line per move, then a max over the moves, picks the lines where the opponent
  misplays, and the value head learns that optimism. Against Stockfish (next section) the single
  line is nearly unbiased in real chess and a fixed min over B replies overcorrects.
- Diagram of the training step with and without branching: `docs/thinknet-branching.html` (docs/ is not tracked).

### Branching in real chess, against Stockfish (LoopNet prior, no training)

Does the sandbox's lesson carry over? `uv run --with chess python scripts/chess_branch_check.py`
on GPU.ai: 3000 random positions (ply >= 12) from the 600 games of loopnet/20261208-204016 against
Stockfish 2100 and 2300. The LoopNet prior plays the lines as ThinkNet does (K = 4 root moves, the
opponent's top-B replies at ply 1, then its top move to D = 4, the end scored by its value head, no
discount). Stockfish 19 (300k nodes at the root, MultiPV 8 with 500k nodes at each child, 200k for a
prior reply outside its top 8) gives the truth as expected score E = W - L. Buckets: the replier's E
(better >= 0.3, worse <= -0.3).

The opponent's reply (11,540 children; "good" = within 0.05 of Stockfish's best, "bad" = loses > 0.2):

| | Best in prior's top 1 / 2 / 3 / 4 | Top 1 good | Top 1 bad | Regret, best of top 1 / 2 / 3 / 4 | Good replies (of SF top 8) |
|---|---|---|---|---|---|
| all | 55% / 73% / 83% / 88% | 90% | 6.2% | 0.047 / 0.018 / 0.008 / 0.005 | 5.3 (one only: 23%) |
| replier better | 56% / 74% / 83% / 88% | 90% | 7.7% | 0.060 / 0.022 / 0.010 / 0.005 | 5.6 |
| balanced | 53% / 72% / 81% / 87% | 83% | 8.2% | 0.067 / 0.023 / 0.011 / 0.007 | 3.8 |
| replier worse | 53% / 74% / 83% / 88% | 95% | 2.4% | 0.014 / 0.007 / 0.004 / 0.002 | 6.2 |

Adaptive reply sets (all children): "ratio" (p >= 0.25 p_top, cap 4) uses 2.1 replies, regret 0.013,
bad 1.7%; "mass" (cumulative 0.8, cap 4) uses 2.5, regret 0.008, bad 1.2% (fixed B = 3: 3 replies,
0.008, 1.2%).

The backup target (3000 roots). Bias against the reference line (the same evaluator, Stockfish's best
reply at ply 1); z's rank correlation with Stockfish's E; Stockfish's regret of the policy target's
argmax move:

| | Replies per move | q − ref | z − ref | Rank corr z | Argmax regret | Argmax good / bad | Argmax bad, balanced roots |
|---|---|---|---|---|---|---|---|
| B = 1 | 1 | +0.013 | +0.010 | 0.911 | 0.114 | 82% / 13.1% | 29.5% |
| B = 2 | 2.0 | −0.029 | −0.024 | 0.916 | 0.127 | 81% / 14.4% | 32.0% |
| B = 3 | 2.9 | −0.044 | −0.033 | 0.916 | 0.134 | 80% / 15.0% | 34.4% |
| B = 4 | 3.9 | −0.051 | −0.037 | 0.915 | 0.137 | 80% / 15.3% | 34.7% |
| ratio | 2.1 | −0.030 | −0.023 | 0.915 | 0.128 | 81% / 14.4% | 32.4% |
| mass | 2.5 | −0.038 | −0.029 | 0.916 | 0.131 | 81% / 14.8% | 33.3% |
| Stockfish's reply (ref) | 1 | 0 | 0 | 0.916 | 0.111 | 83% / 12.7% | 28.5% |

Softer backups (rerun with the per-branch line ends kept, same 3000 roots, seed and budgets; B = 1
moved by 0.2 points between the runs, from the extra argmax searches). "mean" = the prior-weighted
mean of the branch ends over the top 2, the top 4, or the mass set; "gap δ" = the top reply's line
unless another branch ends more than δ lower, then the min:

| | Replies per move | q − ref | z − ref | Rank corr z | Argmax regret | Argmax good / bad | Argmax bad, balanced roots |
|---|---|---|---|---|---|---|---|
| B = 1 | 1 | +0.013 | +0.010 | 0.910 | 0.115 | 82% / 13.3% | 29.4% |
| B = 2 (min) | 2.0 | −0.029 | −0.024 | 0.916 | 0.129 | 81% / 14.7% | 33.1% |
| mean, top 2 | 2.0 | +0.026 | +0.006 | 0.917 | 0.108 | 83% / 12.4% | 28.3% |
| mean, top 4 | 3.9 | +0.038 | +0.007 | 0.919 | 0.106 | 83% / 12.3% | 27.7% |
| mean, mass 0.8 | 2.5 | +0.030 | +0.005 | 0.918 | 0.109 | 83% / 12.4% | 28.2% |
| gap 0.1 | 3.9 | −0.041 | −0.031 | 0.915 | 0.134 | 80% / 15.2% | 33.8% |
| gap 0.2 | 3.9 | −0.029 | −0.023 | 0.917 | 0.127 | 81% / 14.4% | 31.6% |
| Stockfish's reply (ref) | 1 | 0 | 0 | 0.916 | 0.114 | 83% / 12.9% | 29.4% |

Paired bootstrap over roots (95% CI): mean over top 4 − B = 1, argmax bad −1.0 points [−1.6, −0.3],
regret −0.009 [−0.016, −0.003]; B = 2 min − B = 1, bad +1.4 points [+0.7, +2.1]; gap 0.2 − B = 1,
+1.2 points [+0.6, +1.8]; mean over top 4 − Stockfish's reply, regret −0.008 [−0.015, −0.001]. The
argmax changes in only 3–5% of roots, so every gap is about a point.

Lessons:
- **The sandbox's lesson does not carry over as is.** The prior's top reply is Stockfish's best only
  55% of the time (the sandbox attacker: 65%), but it is a good reply 90% of the time: there are 5.3
  good replies on average, one only in 23% of positions. Rank was the wrong measure; value lost is
  the right one.
- **With one line per move the target is nearly unbiased here** (+0.010 on z against the reference,
  in the LoopNet's own value scale), not optimistic as at the sandbox's defender roots (+0.16).
- **Fixed branching overcorrects.** The min over B near-equal replies, each line scored by a noisy
  value head, picks the noise: the target goes pessimistic (−0.024 at B = 2, −0.037 at B = 4) and the
  policy target gets slightly worse with every branch (argmax bad 13.1% to 15.3%). Even the
  reference with Stockfish's own reply is only 0.003 better than B = 1: in real chess the policy
  target's errors come from the evaluator and the line depth, not from the reply choice.
- **Adaptive sets cost fewer lines for the same coverage** (mass: B = 3's regret with 2.5 replies;
  ratio: between B = 2 and 3 with 2.1), but they feed the same min, so they share its pessimism.
- **The asymmetry runs the other way from the sandbox:** the better and balanced sides' top replies
  lose the most (bad 7.7% and 8.2%); a worse side's mistakes cost little (2.4%), in part because
  Stockfish's WDL is flat when already lost.
- **A prior-weighted mean over the replies is the backup that helps.** It keeps z unbiased (+0.006)
  and is the only variant to beat B = 1 on the policy target (argmax bad 13.3% to 12.3% over the top
  4, CI clear of zero), even slightly beating the line through Stockfish's own reply. The gain is
  from averaging out the value head's noise over several line ends, not from finding the refutation:
  q per move rises (+0.038), as the less likely replies are weaker. Two replies get most of it (12.4%).
- **The min stays harmful even when gated:** a min only where the ends are apart by more than 0.1 or
  0.2 is as bad as a plain B = 2 min (14.4–15.2%). Where the ends differ that much, the gap is more
  often value-head noise than a real refutation.
- Caveats: LoopNet, not a trained ThinkNet; positions from OxideNET's games; a 4-ply line; one
  Stockfish budget; small effects (about a point, the argmax changes in 3–5% of roots).

## ThinkNet on full chess (step 3)

### Phase 1: checks before training (2026-12-11, GPU.ai RTX 3090)

**Is the backup target better than the prior?** (`scripts/target_puzzle_check.py runs/best.pt --device cuda`,
`runs/phase1/target_puzzles.json`.) LoopNet 20261208-204016 (1 iteration) plays the lines as the
trainer does (every legal move's 1-ply q, K = 4 lines of D plies, B = 2 replies at ply 2, γ = 1); the
engine plays argmax_a q_backup(a) on DeepMind's 10k puzzles (a mate in one is always played, no
moves-left head; the prior with the same rules: 73.3%, vs 72.9% with the moves-left head).

| Target | D = 1 | D = 2 | D = 4 | D = 8 |
|---|---|---|---|---|
| B = 1 | 79.2% | 77.6% | 82.1% | 79.4% |
| B = 2 min | | 78.2% | 83.4% | 82.2% |
| B = 2 mean | | 80.4% | **85.2%** | 84.3% |

(D = 1 is the 1-ply argmax; branching starts at ply 2.) D = 4 B = 2 mean against the prior: solves
1647 puzzles the prior misses, misses 459 it solves. By rating: <1000 98.0%, 1000–1249 95.4%,
1250–1499 91.7%, 1500–1749 86.5%, 1750–1999 79.5%, 2000–2249 68.4%, 2250–2499 49.8%, 2500+ 35.2%.

- **The target passes:** +11.9 points over the prior at D = 4 with the mean, so the reader has
  something to learn.
- **The mean beats the min, and the min beats one line, at every D** (D = 4: +1.8 and +1.3 points),
  as in `chess_branch_check.py`, and by more here (puzzles have one refutation that matters).
- **D = 8 is worse than D = 4 in every variant**, most with one line (−2.7 points; −0.9 with the
  mean). A 2-ply line with one reply is worse than the 1-ply argmax (77.6% vs 79.2%): one line
  through the prior's reply is optimistic, and a longer line adds value-head noise at its end. Train
  at D = 4.

**Throughput** (`thinktrain --amp --lines 4 --line-depth 4 --branch 2 --branch-backup mean --wide`,
d512, `--roots 4096 --train-steps 200 --batch-size 128`, 2 generations on otb.oxg,
`runs/phase1/throughput-metrics.jsonl`):

| Generation | Think (4096 roots) | Train (200 × 128) | Total | Val drift z − V_prior | Val top-1 prior / final |
|---|---|---|---|---|---|
| 1 | 83 s | 92 s | 187 s | +0.143 | 45.9% / 45.3% |
| 2 | 86 s | 99 s | 198 s | +0.110 | 48.0% / 48.0% |

- **~48 roots/s** thinking (Python-bound: move generation and the line loop, as in the smoke run) and
  **~2.1 steps/s** of 128 training. At these settings a generation is ~3.2 min, about half thinking
  and half training: 20 generations ≈ 65 min. Each root is trained on ~6 times over the 4-generation
  buffer (25.6k samples per generation).
- The held-out targets are optimistic after one generation (+0.14), and the drift falls in
  generation 2 (+0.11). Watch it over a longer run.

**Sandbox: does the mean fix the optimistic defender-root targets as the min does?**
(`scripts/branch_target_check.py`, the four gen-20 networks, 900 tablebase roots,
`runs/phase1/branch_target_mean.json`.) No. Defender to move, z against the exact value:

| Network (gen 20) | corr B = 1 / 2 min / 2 mean / 3 min / 3 mean | z − exact, same order |
|---|---|---|
| think-mix | 0.64 / 0.87 / 0.72 / 0.94 / 0.76 | +0.16 / +0.11 / +0.15 / +0.09 / +0.15 |
| backup-wide | 0.64 / 0.76 / 0.70 / 0.80 / 0.72 | +0.26 / +0.20 / +0.25 / +0.18 / +0.25 |
| b2 | 0.64 / 0.82 / 0.69 / 0.89 / 0.73 | +0.09 / +0.05 / +0.09 / +0.04 / +0.09 |
| b3 | 0.59 / 0.80 / 0.69 / 0.87 / 0.72 | +0.10 / +0.06 / +0.10 / +0.05 / +0.09 |

With the mean the bias stays at B = 1's level, and the correlation gains less than half of what the
min gains. The prior's weights sit on its top attacker reply, the one that is often wrong in the
sandbox, so the weighted mean stays close to that line. The argmax is about as good as the min's
(0.73–0.79 optimal). Attacker-to-move rows are unchanged (0.95–0.98). The min fits the sandbox, where
the refutation is a real one the prior misses; the mean fits real chess, where the line ends'
differences are mostly noise. On puzzles, which sit between the two, the mean still wins.

### Phase 2a: fixing the trainer (2026-12-11, GPU.ai RTX 3090)

All with K = 4, D = 4, B = 2 mean, `--wide`, d512, from LoopNet 20261208-204016. Puzzles: the first 2000 of
DeepMind's 10k; validation: 1024 held-out OTB roots. One seed each.

**Phase 1's settings make the network worse** (the throughput run's checkpoints, policy target
softmax(q / 0.05), z = max q): after 2 generations the prior falls from 72.8% to 66.5% on puzzles, its
top-1 on the human move from 57.1% to 47.7%, the thinker is at its no-memory level (66.4%), and the mean
V_prior rises from +0.01 to +0.18.

**Targets compared without training** (`scripts/target_tau_check.py`, `runs/phase2a/target_tau.json`; 10k
puzzles, 4096 held-out OTB roots; the same q_backup in every row):

| Policy target | Puzzles (argmax) | Human top-1 | CE human move | KL from prior | z mean - V_prior |
|---|---|---|---|---|---|
| prior | 73.3% | 57.7% | 1.203 | 0 | |
| softmax(q / 0.05) | 85.2% | 32.8% | 3.231 | 3.415 | +0.099 |
| softmax(q / 0.2) | 85.2% | 32.8% | 2.486 | 3.533 | -0.056 |
| prior x exp(q / 0.02) | 87.1% | 47.7% | 4.696 | 1.733 | +0.110 |
| prior x exp(q / 0.05) | 88.6% | 55.9% | 1.988 | 0.710 | +0.077 |
| prior x exp(q / 0.1) | 89.4% | 59.4% | 1.362 | 0.322 | +0.051 |
| prior x exp(q / 0.2) | 89.1% | 60.6% | 1.180 | 0.132 | +0.024 |
| prior x exp(q / 0.4) | 87.7% | 60.4% | 1.153 | 0.045 | +0.001 |

z = max q is +0.129 above V_prior in every row.

**Pilots** (5 generations of 4096 roots, 25% of them puzzles, and 200 steps of 128; the LoopNet frozen for
generations 1-2; generation 5 below, `runs/phase2a/`):

| | Gen 0 | pilot-warmup | pilot-new | pilot-result1 |
|---|---|---|---|---|
| Targets | | softmax(q / 0.05), max | prior x exp(q / 0.2), mean | as pilot-new |
| `--result-weight` | | 0.1 | 0.1 | 1.0 |
| Puzzles, prior | 72.8% | 76.4% | 78.9% | 79.7% |
| Puzzles, thinker | 72.8% | 77.6% | 82.4% | 81.9% |
| Puzzles, thinker without memory | 72.8% | 75.6% | 80.2% | 80.0% |
| Prior top-1 vs human move | 57.1% | 49.0% | 56.4% | 56.5% |
| Mean V_prior, generations 3 / 4 / 5 | +0.014 | +0.154 / +0.188 / +0.245 | +0.046 / +0.074 / +0.090 | +0.023 / +0.001 / +0.082 |
| Result loss of V_prior, train / held-out | 0.84 held-out | 1.14 / 1.19 | 1.06 / 1.21 | 0.64 / 1.04 |
| Human-move loss, train / held-out | 1.18 held-out | 1.53 / 1.62 | 1.02 / 1.28 | 1.08 / 1.28 |

- **The target must keep the prior.** softmax(q / tau) throws away what the LoopNet knows and ranks value
  noise in quiet positions (human top-1 32.8%). prior x exp(q / tau) beats both the prior and the old
  target on puzzles, and the prior on human moves too. Trained on it, the prior gains 6-7 points on
  puzzles with human top-1 within a point.
- **The warm-up alone isn't enough:** with the old targets human top-1 falls as soon as the LoopNet is
  unfrozen. The new targets were not run without the warm-up.
- **The memory is read, but adds little so far:** +1.9 to +2.2 points over no memory (2000 puzzles).
- **The value still inflates**, and more weight on the game results doesn't stop it: the network memorises
  the results of the few thousand roots it reuses (train 0.64, held-out 1.04, worse than the LoopNet's
  0.84). The human-move anchor overfits too. Hence `--anchor-batch`: both anchors on fresh OTB positions.
- **Fresh anchors stop the memorising, not the drift** (pilot-anchor512: pilot-result1 with `--anchor-batch
  512`). Generation 5: result loss 0.93 train / 0.91 held-out, human-move loss 1.21 / 1.25, but mean V_prior
  +0.042 / +0.075 / +0.091 over generations 3 to 5, as in pilot-new.
- **Without puzzle roots the drift mostly goes, and so does the puzzle gain** (pilot-nopuzzles: pilot-anchor512
  with `--puzzle-fraction 0`). Mean V_prior +0.010 / +0.018 / +0.058 over generations 3 to 5 (the last one is
  still high); but at generation 5 the prior is at 70.8% on puzzles, the thinker 71.8%, without memory
  71.6% (LoopNet 72.8%). The thinker's gain on puzzles in the other pilots came from training on puzzle
  positions, not from thinking on ordinary ones.
- **Puzzle roots for the policies only fix it** (pilot-policypuzzles: pilot-anchor512 with
  `--no-puzzle-value`, 10 generations):

  | Generation | 0 | 2 | 3 | 5 | 8 | 10 |
  |---|---|---|---|---|---|---|
  | Puzzles, prior | 72.8% | 72.8% | 77.4% | 79.5% | 78.8% | 79.0% |
  | Puzzles, thinker | 72.8% | 81.2% | 82.3% | 84.6% | 85.2% | **85.6%** |
  | Puzzles, thinker without memory | 72.8% | 77.4% | 78.7% | 80.0% | 79.5% | 79.7% |
  | Prior top-1 vs human move | 57.1% | 57.1% | 57.1% | 56.6% | 56.8% | 57.9% |
  | Mean V_prior | +0.014 | +0.014 | +0.009 | +0.047 | +0.037 | +0.033 |

  Over generations 3 to 10 the mean V_prior moves between +0.009 and +0.047 without a trend (no climb as
  in the other pilots). The memory is worth 4.6 points at generation 5 (2 in the others) and 5.9 at
  generation 10. The thinker is still improving slowly at the end; the prior is flat from generation 5.
- **Still open:** the held-out result loss stays at ~0.91 (LoopNet 0.84) and the human-move loss rises
  slowly (1.18 to 1.29), without overfitting on the anchors (train 0.94). The WDL encoding of z (a
  balanced z is a sure draw) may explain the first; not tested. One seed, 2000 puzzles, and the puzzle gain
  partly rewards training on puzzles: check thinking on ordinary positions against Stockfish in 2b.

Settings for 2b: `--target-prior --value-target mean --tau 0.2 --freeze-prior 2 --result-weight 1
--anchor-batch 512 --puzzle-fraction 0.25 --no-puzzle-value`. A generation takes ~4 min plus ~3 min of
evaluation (2000 puzzles three times): use `--eval-every 5`.

### Phase 2b: thinking on ordinary positions, and B = 1 against B = 2 in training (2026-12-12, GPU.ai RTX 3090)

`scripts/experiments/thinker_stockfish_check.py` on the 3000 roots of the branching check (849 balanced, |E| < 0.3) and
DeepMind's 10k puzzles; `runs/phase2b/check-2a.json`, `check-b1.json`. Two networks from the same LoopNet and seed, 10
generations with phase 2a's settings: pilot-policypuzzles (B = 2 mean) and b1 (`thinking.branch=1`; generation 0
matches the pilot's). Each is read here at D = 4 with the B it was trained with. Regret = expected score lost per move.

| | Regret, all | Regret, balanced | Rank corr V | abs(V - E) | Puzzles |
|---|---|---|---|---|---|
| LoopNet | 0.0546 | 0.082 | 0.942 | 0.200 | 73.3% |
| B = 2: prior | 0.0587 | 0.085 | 0.937 | 0.225 | 79.2% |
| B = 2: thinker | 0.0522 | 0.077 | 0.950 | 0.218 | 85.2% |
| B = 1: prior | 0.0576 | 0.089 | 0.936 | 0.224 | 78.4% |
| B = 1: thinker | 0.0496 | 0.074 | 0.942 | 0.211 | 85.7% |

Paired differences (95% bootstrap interval over positions; negative regret = the first is better):

| | Regret, all | Regret, balanced | Puzzles, points |
|---|---|---|---|
| B = 1 thinker - B = 2 thinker | -0.003 [-0.007, +0.001] | -0.003 [-0.011, +0.004] | +0.5 [+0.0, +0.9] |
| B = 2 thinker - its prior | -0.007 [-0.010, -0.004] | -0.008 [-0.016, -0.002] | +6.0 [+5.5, +6.5] |
| B = 1 thinker - its prior | -0.008 [-0.012, -0.004] | -0.015 [-0.023, -0.008] | +7.3 [+6.8, +7.9] |
| B = 2 thinker - LoopNet | -0.002 [-0.007, +0.002] | -0.005 [-0.014, +0.003] | +11.9 [+11.2, +12.6] |
| B = 1 thinker - LoopNet | -0.005 [-0.010, -0.000] | -0.008 [-0.019, +0.001] | +12.4 [+11.6, +13.1] |

- **Branching in training is a tie**, so B = 1: a generation takes 2.9 min instead of 3.9. The B = 2 network also
  reads as well with one reply (puzzles 85.2% both ways). The sandbox's large gain from branching does not carry over.
- **Thinking helps on ordinary positions, but little.** The gain over the LoopNet is far smaller than on puzzles, and
  not established on the balanced positions. Both priors are slightly worse than the LoopNet there (not significant).
- **The thinker gets about half of what its target offers** (regret of the target's argmax: 0.042 for B = 2, 0.043 for
  B = 1), and changes the prior's move in only ~4% of the positions (B = 1).
- **Value:** the mean V_prior on the held-out roots ends higher with B = 1 (+0.058, B = 2 +0.033, LoopNet +0.014) and
  the result loss too (0.946, 0.907, 0.840): watch it in a longer run.
- **Depth:** the B = 2 network gains from D = 1 to D = 4 on puzzles (81.8% to 85.2%) and holds at D = 8 (85.8%). Not
  measured for B = 1: its D rows were read with B = 2, which it never saw (its values are off by -0.2 to +0.2).
- One seed each; the intervals cover the positions, not the seed.

### Phase 2c: is the looped block needed? (2026-12-14, local, no training)

loopnet/20261208-204016 with 0 and 1 iterations of its looped block, on 4096 held-out positions of `sample.oxg`
(both players >= 2100). The block is 4.7M parameters with its input projection, 13% of the ThinkNet, as much as the
2-layer reader.

| Iterations | Top-1 | CE human move | Result loss | Mean V |
|---|---|---|---|---|
| 0 | 58.5% | 1.193 | 0.862 | +0.015 |
| 1 | 58.5% | 1.190 | 0.860 | +0.015 |

- **Almost no effect, on the value too:** the same top move in 98.3% of the positions, values correlated at 0.996 (mean
  difference 0.024). The losses' gaps (0.003 +- 0.001 each) are real but tiny. On puzzles it was +0.2 points.
- So a ThinkNet can drop it and spend the parameters in the reader. The sandbox's LoopNet was different: its value
  without the block was much worse (12% lookahead mate instead of 73%).

### Phase 2c: making the reader use its memory (2026-12-14, GPU.ai RTX 3090)

Three runs from the LoopNet with b1's settings and seed (`configs/thinknet/phase2c.yaml`, `runs/phase2c/`, 10
generations each), read with `thinker_stockfish_check.py` alongside b1, at D = 4 and B = 1 (`runs/phase2c/check.json`;
the reference now includes every network's moves, so b1's numbers move slightly from 2b's). All have 36.2M parameters.

| | Reader's root tokens | q loss | Looped block, reader layers | Regret, all / balanced | Puzzles | Changes the prior's move |
|---|---|---|---|---|---|---|
| b1 | z0 | | yes, 2 | 0.0500 / 0.075 | 85.7% | 3.8% |
| encoder | encoder | | yes, 2 | 0.0495 / 0.074 | 86.4% | 4.4% |
| encoder-q | encoder | 1.0 | yes, 2 | 0.0474 / 0.073 | **87.7%** | 6.8% |
| no-loop | encoder | 1.0 | none, 4 | **0.0475 / 0.068** | 86.9% | 6.0% |

Paired against b1 (95% bootstrap over positions; negative regret = better):

| | Regret, all | Regret, balanced | Puzzles, points |
|---|---|---|---|
| encoder - b1 | -0.0005 [-0.0048, +0.0038] | -0.0004 [-0.0091, +0.0080] | +0.7 [+0.3, +1.2] |
| encoder-q - b1 | -0.0026 [-0.0070, +0.0016] | -0.0019 [-0.0104, +0.0067] | +2.0 [+1.5, +2.5] |
| no-loop - b1 | -0.0025 [-0.0073, +0.0020] | -0.0064 [-0.0164, +0.0036] | +1.2 [+0.7, +1.7] |
| no-loop - encoder-q | +0.0001 [-0.0038, +0.0041] | -0.0045 [-0.0140, +0.0044] | -0.8 [-1.3, -0.4] |

- **Hiding z0 alone changes almost nothing** (+0.7 puzzle points, no regret change): the reader wasn't copying the
  prior's refined state.
- **The q loss is the lever.** It makes the memory count for more (the thinker over no memory: +10.1 points on puzzles,
  b1 +6.9), the thinker changes the prior's move more often (6.8% vs 3.8%), and it is the best on puzzles (+2.0 over
  b1). On ordinary positions it points the right way (-0.0026) but the interval still includes 0.
- **The loop's parameters in the reader: a draw.** no-loop is best on the balanced positions and worse on puzzles, both
  within noise of encoder-q or barely out of it; a generation is 18% faster (4.2 vs 5.1 min) and play is too. 
- **The gap to the target closes a little:** thinker 0.0474, target 0.0442 (b1: 0.0500 and 0.0463).
- One seed each; the intervals cover the positions, not the seed.

### Phase 2c: is the reader's size the limit? (2026-12-15, GPU.ai RTX 3090)

reader8: no-loop with 8 reader layers instead of 4 (`model.reader_layers=8`, 44.6M parameters, +8.4M), same settings
and seed, 10 generations (`runs/phase2c/reader8`). Read with the same check, alongside b1, encoder-q and no-loop
(`runs/phase2c/check-reader8.json`; the earlier rows are unchanged). The encoder is 12 layers; the reader's input is
the root's squares and moves plus 16 memory tokens, each already the full encoder's output on a line's position.

| | Reader layers | Regret, all / balanced | Puzzles | Its target | Gap to target |
|---|---|---|---|---|---|
| encoder-q | 2 (+ looped block) | 0.0474 / 0.073 | **87.7%** | 0.0442 | 0.0032 |
| no-loop | 4 | 0.0475 / 0.068 | 86.9% | 0.0445 | 0.0030 |
| reader8 | 8 | **0.0463 / 0.069** | 86.8% | 0.0456 | **0.0007** |

Paired (95% bootstrap over positions; negative regret = better):

| | Regret, all | Regret, balanced | Puzzles, points |
|---|---|---|---|
| reader8 - b1 | -0.0038 [-0.0083, +0.0008] | -0.0061 [-0.0155, +0.0028] | +1.1 [+0.6, +1.6] |
| reader8 - encoder-q | -0.0011 [-0.0047, +0.0026] | -0.0043 [-0.0118, +0.0028] | -0.9 [-1.4, -0.4] |
| reader8 - no-loop | -0.0012 [-0.0044, +0.0018] | +0.0003 [-0.0067, +0.0074] | -0.1 [-0.5, +0.3] |

- **Doubling the reader ties no-loop** on regret and on puzzles. It uses its memory as much (thinker over no memory:
  +10.6 puzzle points, no-loop +10.2) and gains as little from D = 8.
- **It fits its target almost exactly** (gap 0.0007, the others 0.003), but that target is no better than theirs, so
  the reader isn't the limit at this budget: the targets are. A bigger reader may pay once deeper or branched lines
  make the targets better and its job harder.
- A generation took 1.8 to 2.6 min on this instance (32 cores) against 4.2 min for no-loop on the earlier one, so the
  times don't compare across the two.
- One seed each; the intervals cover the positions, not the seed.

### Phase 2c: 20 generations and a second seed (2026-12-16, GPU.ai RTX 3090)

encoder-q and no-loop with seeds 0 and 1, and no-loop with `training.q_weight=3.0` (no-loop-q3, seed 0), 20 generations
each, otherwise phase2c's settings (`runs/phase2c/long/`). All with bf16 + compile, so seed 0 was rerun: the
10-generation runs above predate it, and the reruns' gen-010 are the generation 10 column. Read with the same check at
D = 4, B = 1, alongside b1 (`runs/phase2c/long/check.json`). The LoopNet's prior: regret 0.0555, puzzles 73.3%.

| | Generation | Thinker regret, all / balanced | Puzzles | Prior's regret | Its target |
|---|---|---|---|---|---|
| b1 | 10 | 0.0505 / 0.076 | 85.7% | 0.0584 | 0.0467 |
| encoder-q, seed 0 | 10 | 0.0475 / 0.073 | **87.0%** | 0.0587 | 0.0468 |
| no-loop, seed 0 | 10 | **0.0451 / 0.067** | 86.9% | 0.0590 | 0.0442 |
| encoder-q, seed 0 | 20 | 0.0516 / 0.079 | **87.0%** | 0.0629 | 0.0516 |
| encoder-q, seed 1 | 20 | 0.0478 / 0.076 | 86.8% | 0.0642 | 0.0467 |
| no-loop, seed 0 | 20 | 0.0463 / 0.066 | 86.5% | 0.0593 | 0.0450 |
| no-loop, seed 1 | 20 | 0.0490 / 0.079 | 86.8% | 0.0625 | 0.0459 |
| no-loop-q3, seed 0 | 20 | 0.0465 / 0.077 | **87.0%** | 0.0614 | 0.0464 |

The prior against the LoopNet's (regret, all positions; positive = worse): +0.003 at generation 10 in every run (within
noise), and at 20: encoder-q +0.0074 [+0.0018, +0.0133] and +0.0088 [+0.0041, +0.0138], no-loop +0.0039 [-0.0014,
+0.0092] and +0.0071 [+0.0018, +0.0124], no-loop-q3 +0.0060 [+0.0011, +0.0109].

- **Training longer doesn't help.** Puzzles are flat at 86.5 to 87.0% from generation 10 on; regret at generation 20 is
  no better than at 10, and worse in two of the runs.
- **The prior drifts.** From generation 10 to 20 the prior's regret on ordinary positions grows, beyond the LoopNet's in
  four runs of five (it keeps its puzzle gain, +4.7 to +5.6 points). The targets, built on the prior, drift with it
  (encoder-q seed 0: 0.0468 to 0.0516). The thinker still beats its own prior in every run (regret -0.011 to -0.016,
  puzzles +7.6 to +8.9 points) and its no-memory version (+8.8 to +11.4 points).
- **The seed matters as much as the model.** Two seeds of one model differ by up to 0.004 regret, as much as encoder-q
  and no-loop do (means over seeds: 0.0497 and 0.0477). The rerun of no-loop at generation 10 differs from the earlier
  run by 0.0024 too. encoder-q and no-loop stay tied; no-loop is 18% faster.
- **q_weight 3 changes nothing** (no-loop seed 0: regret 0.0465 vs 0.0463, puzzles 87.0% vs 86.5%).
- So the limit is the prior and its targets drifting, not training time: hold the prior (more `freeze_prior`
  generations, a KL to the LoopNet's prior, or frozen throughout) and stop at about 10 generations.

- **Neither model can finish a won game.** In completely winning positions both keep
  playing without mating, and the game often ends in a threefold repetition. Two causes:
  1. The training data almost never shows the end of a game: most OTB games end by
     resignation, so the network rarely sees how a won position is converted into mate.
  2. When the position is completely winning, nearly every move is good, so the policy
     has no reason to prefer progress towards mate over a move that repeats the position.

  Response (see loopnet.md, "Endgames: learning to mate"): a repetition filter in the UCI,
  tablebase-perfect mating games mixed into training (`endgame-gen`), and a moves-left head
  to pick the fastest mate. With the UCI filters every Elo-match win of every model is a mate,
  but LoopNet still draws about a third of its draws (9 of 24, 9 of 20, 7 of 27) from a lasting
  ≥ +3 lead. loopnet-20261208-204016, the first run with endgames and the moves-left head,
  changes neither that share nor how fast it mates.

- The architecture matters more than training longer: LoopNet after 0.9 epoch beats the
  MLP after 2 epochs by ~11 points of top-1, 29 points of puzzles and ~870 Elo (2144 vs
  1272, against different Stockfish levels, so the gap is approximate).
- Fine-tuning a trained LoopNet for another epoch (with endgames and the moves-left head) adds
  ~2 puzzle points and ~60-120 Elo, but half of the epoch is spent recovering from the LR
  restart.
- No run has overfit so far. The limit is model size and data, not regularization.
- **Neither model has learned the rules.** Without the legal-move mask, the MLP's top move is
  never legal and LoopNet's prior's only 25% of the time. Illegal logits are masked before the
  loss, so they get no gradient: training only ranks legal moves against each other. The MLP's
  top unmasked slots are mostly moves no piece can make (93% fail queen/knight geometry, e.g.
  a7→g6 for the side to move), left at their initial values while legal logits move. LoopNet's
  prior does better (60% of its top slots are geometrically possible) because it is built from
  square pairs. An auxiliary loss pushing illegal logits down would be needed to teach legality.
- The value head learns little from game results alone; better value targets (search,
  thinknet.md) are likely needed.
