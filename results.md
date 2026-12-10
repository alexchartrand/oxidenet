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
  (`output/puzzles.csv`), scored as they do: solved only if every solver move matches the
  solution, or the first move that differs mates. The engine plays the UCI move choice
  (mate-in-one, stalemate and repetition filters included).
  `uv run python -m oxidenet.puzzles runs/<model>/<run>/best.pt --out runs/<model>/<run>/puzzles.csv`
  prints accuracy by puzzle rating (LoopNet: 1 iteration by default, `--iterations N` for others). Starts from the FEN, not
  the PGN, so the network doesn't see the game's earlier positions.
- **Legality**: does the network know the rules without the legal-move mask? The policy is read
  over every move slot (unmasked) on random positions: top-1 legal; top-5 all legal and the
  legal share of the top 5, over positions with at least 5 legal moves. MLP: the policy head.
  LoopNet: its bilinear prior (iteration 0, from the squares alone), since its final policy only
  scores the legal moves it is given. OTB positions come from the run's held-out games.
  `uv run python -m oxidenet.legality runs/<model>/<run>/best.pt --data output/sample.oxg --positions 5000`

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
    The "more thinking" of brain.md doesn't happen yet; the encoder does the work. So for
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
- Keep the 1-ply target (brain.md option (b)) for ThinkNet's policy; it is also free, since every
  child is already evaluated.

## Lessons across runs

- **Neither model can finish a won game.** In completely winning positions both keep
  playing without mating, and the game often ends in a threefold repetition. Two causes:
  1. The training data almost never shows the end of a game: most OTB games end by
     resignation, so the network rarely sees how a won position is converted into mate.
  2. When the position is completely winning, nearly every move is good, so the policy
     has no reason to prefer progress towards mate over a move that repeats the position.

  Response (see brain.md, "Endgames: learning to mate"): a repetition filter in the UCI,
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
  brain.md Phase 2) are likely needed.
