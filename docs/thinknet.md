# ThinkNet: thinking on the board

ThinkNet plays lines on the real board before choosing a move, stores every position of those lines in a memory, and
picks its move by reading that memory with a learned reader. It starts from LoopNet (loopnet.md): LoopNet's encoder and
policy are its prior.

**Status (2026-12-16).** The endgame sandbox and the full-chess trainer work. On DeepMind's 10k puzzles the thinker
reaches ~87% (LoopNet 73.3%). On ordinary positions it beats its own prior, but its gain over LoopNet isn't
established, and with more generations the prior drifts below LoopNet's. The targets, not the reader, are the limit:
see "Grounding the training signal", the current work (backlog, section 1).

## The rule

At play time the engine may look ahead by playing moves on the real board, but every part of the lookahead is learned:
which lines to look at, how to judge a position and how to combine the lines. No search driven by human-built
heuristics (no MCTS/PUCT formula, no alpha-beta, no hand-written evaluation). Exact rule checks are fine (legal moves,
mate, stalemate, repetition); a tablebase lookup is opt-in and off by default. Search, Stockfish and Leela's data are
allowed at training time to make better targets. Training runs on a GPU.ai instance.

(Before 2026-12-10 the rule was one network evaluation per move, which is what LoopNet's looped block was for.)

## Why lines on the board

- **Self-play needs something that plays better than the network.** In AlphaZero that's MCTS: the network learns to copy
  the search. Without search, self-play with a policy gradient is slow and unstable in chess (the sandbox's policy
  gradient collapsed into repetition draws). ThinkNet's lines play the role of the search.
- **LoopNet's loop brought no new information.** Re-reading the same position gave identical puzzle accuracy from 1 to 8
  iterations. ThinkNet's extra compute brings new information: positions further down real lines, and exact results when
  a line ends.
- **Related work:** I2A (Weber 2017) rolls out imagined lines and reads them with a learned network; MCTSnets (Guez 2018)
  learns how to search instead of using MCTS's formulas. Both use a learned model of the environment; here the lines use
  the real rules, so they are exact and a mate found in a line is a fact.
- **From scratch is out of budget** (AlphaZero: ~44M self-play games on thousands of TPUs): start from a network that is
  already strong.

## Design

```
root position s0
   │ encoder (LoopNet's square transformer, reused)
   ├─ prior policy π0, value v0
   │
   ├─ wide: every legal move's child (value, exact result) added to its move token
   ├─ pick K root moves (top-K of π0)
   │     for each: play it, flip the board, then follow the policy for D plies
   │     (optionally branch on the top B replies at ply 2: K × B lines)
   │     (a line stops early at mate / stalemate / repetition: exact result)
   │
   ├─ memory: one token per (line i, ply j)
   │     = pooled encoding of the position + its value
   │       + terminal flag (won / draw / lost) + ply embedding + line embedding
   │
   └─ reader (transformer) over [root squares + legal-move tokens + memory tokens],
      line i's tokens tagged with root move i
      → final policy (prior logits + the reader's correction), final value, per-move q
```

**As built** (`oxidenet.models.thinknet`, `oxidenet.thinking`; `configs/thinknet/phase2c.yaml`): d512, 12 encoder
layers, 4 reader layers, no looped block, 36.2M parameters; K = 4, D = 4, B = 1, wide. The reader's root tokens come
from the encoder, not from the prior's refined state (with it, the reader could follow the prior without reading).
The reader also predicts each move's backed-up value q (the q loss), which is what made it use its memory.

- **Cost:** 1 + K·D encodings per move plus the wide children (~70 at K = D = 4 with B = 2), the lines advancing in
  parallel. ~48 roots/s on an RTX 3090, Python-bound (move generation and the line loop).
- **Learned parts:** which lines (the policy), how to judge a position (the value), how to combine the lines (the
  reader). No minimax or PUCT formula; if the reader does something minimax-like, it learned it.
- **The backup target is not the move picker.** Its argmax is a hand-built backup: a training target and a
  diagnostic, never the play-time choice (the reader picks).

## Training

### Self-play basics it relies on

- **Value by bootstrapping (TD).** One network plays both sides on a flipped board, so the target for V(s) is −V(s′)
  (learned negamax). Terminal positions have exact targets: mated = −1, draw = 0. Correct values spread backward from
  mate one ply per round of training.
- **Discount γ** (e.g. 0.99): mate in n is worth γⁿ, so faster mates score higher and a repetition in a won position
  scores worse than winning. Used in the sandbox; full chess uses γ = 1.
- **Rollout length.** Whole game: the game result (unbiased, very noisy). k plies: n-step TD, usually the best balance.
  A mix: TD(λ), as TD-Gammon and Giraffe.
- **Policy targets by lookahead**, not policy gradient: a target built from the children's values, trained with
  cross-entropy. Stable. ThinkNet's backup target is the bigger version of the 1-ply target.
- **No backprop through the lines.** Playing a move isn't differentiable: lines and games are data in a replay buffer,
  and the learner samples from it like a supervised run.

### The trainer as built

`oxidenet train thinknet`, in generations: N roots (OTB positions with their game's history, 25% puzzle positions) →
1-ply wide expansion and K × B lines with the current network, no grad → targets → replay buffer of the last
generations → M training steps.

- **Backup:** each line's end value from the root's point of view (exact at a line end), the opponent's branches
  backed up with a prior-weighted mean (a min overcorrects in real chess), the 1-ply q for moves without lines.
- **Final policy target:** prior × exp(q / 0.2). softmax(q / τ) alone throws away what the prior knows and ranks value
  noise in quiet positions (it collapsed the network in phase 1's settings).
- **Value target:** z = mean of q under the policy target (the max is biased upwards and feeds back).
- **Prior:** distilled from the final policy, frozen for the first 2 generations.
- **Anchors** on 512 fresh OTB positions per step: the prior on the human move, the prior's value on the game
  result. Puzzle roots train the policies only: their values inflated V.
- **Line positions encoded under `no_grad`** (2.3× faster); the encoder learns from its losses at the root.

### What the experiments taught

- **Sandbox:** the reader uses its memory, but depth pays only with the backup target, and only with branching;
  without it the target overfits to the trained D and the value degrades.
- **Full chess:** the backup target beats the prior on puzzles (+11.9 points at D = 4; D = 8 is worse). Branching ties
  one line, so B = 1. The q loss is the lever that makes the reader use its memory. A bigger reader fits its target
  almost exactly, and the target is no better: **the targets are the limit**. Longer runs let the prior drift.

### Grounding the training signal

Brainstormed 2026-12-16, after phase 2c (results.md): 20 generations do no better than 10, and the prior drifts below
the LoopNet's on ordinary positions, taking its targets with it.

#### The problem

The training loop is closed on itself: prior → lines → value head at the line ends → target → prior. Nothing outside it
says whether a generation went the right way. The only outside signals are the human move and the human game result,
and both describe human play, not ours. reader8 fits its target almost exactly (gap 0.0007), so the limit is the
target, not the reader.

AlphaZero has the same kind of loop but three things we don't:

1. **A strong improvement step.** MCTS with 800 simulations per move; ours is 4 lines × 4 plies with one reply.
2. **On-policy outcomes.** The value learns the result of its *own* games played to the end, over millions of games.
   Our result anchor is a human result on a human position.
3. **A direction check.** AlphaGo Zero promoted a network only if it won 55% of 400 games against the current one.

#### How self-trained systems ground their value

| System | Value grounded by | Policy improved by | Against drift | For us |
|---|---|---|---|---|
| TD-Gammon (Tesauro 1992) | TD(λ) on its own games | greedy on the value | dice give exploration | TD alone works in noisy, smooth games; chess is neither |
| KnightCap, Giraffe (Baxter 1998, Lai 2015) | TD-Leaf(λ) on search leaves; Giraffe starts from database positions | search | search on the leaves | Close to our setup; about IM level |
| AlphaGo (Silver 2016) | self-play results, one position per game (whole games overfit: MSE 0.37 test vs 0.19 train) | REINFORCE against a pool of past versions | opponent pool | Correlated positions make the value memorise results (our pilot-result1) |
| AlphaGo Zero, AlphaZero (2017) | the result z of its own games | MCTS visit counts | gating (AGZ), scale | z of its own games is the ground truth |
| Expert Iteration (Anthony 2017) | the same, on Hex | the search is the expert | | What ThinkNet does, with a weaker expert |
| Leela (Lc0) | `q_ratio`: z mixed with the search's Q; deblunder | MCTS | SPRT gating | Deblunder: see "losing moves" below |
| KataGo (Wu 2019) | z, plus short-horizon value targets (averages of later search values over ~6/16/50 moves), ownership and score | MCTS, playout-cap randomization | many grounded auxiliary targets | More dense, grounded targets per game |
| Gumbel MuZero (Danihelka 2022) | z / n-step | softmax(logits + σ(Q)), improves with 16–32 simulations | | Our prior × exp(q/τ) is this target, without its improvement guarantee |
| MuZero Reanalyse (Schrittwieser 2021) | targets recomputed with the latest network | | stale targets refreshed | Cheap |
| Stockfish NNUE | λ-mix of a depth ~9 search score and the game result, on generated games | | search on the labels | "Search improves its own eval" works with a real search |
| AlphaStar (Vinyals 2019) | game results | RL | exploiter agents, past versions in the league | The working form of "adversarial" |
| Adversarial policies vs KataGo (Wang 2023) | | an adversary trained only to beat a frozen KataGo | | Superhuman nets still have blind spots an adversary finds |
| Go-Exploit (Trudeau 2023) | | self-play from an archive of interesting states | | Choose where self-play starts |

#### Two ideas, and the versions that work

- **Play the game to the end, train on the losing moves only.** Playing to the end is the grounding that's missing.
  Penalising every move of the losing side is not: a 70-ply loss has ~35 of them and one or two lost the game (credit
  assignment), and pushing a move down sends its mass to arbitrary others (the sandbox's on-policy policy gradient
  collapsed into repetition draws). What works is Leela's deblunder with KataGo's surprise weighting: find the ply where
  the value collapsed, re-think that position with a big budget (or Stockfish), and train it on that better target.
  Every position of the game gets the game's own z, mixed with q, as its value target.
- **An adversarial network.** A GAN doesn't fit: there is no "real" distribution to discriminate. What works: (a) an
  **exploiter** (AlphaStar), a copy trained only to beat the frozen main network, whose games show the main network
  real losses where it is wrong. It must be scored by game results, not by our value head, or it finds value-head noise
  (as the min backup did). (b) **Adversarial start positions** (Go-Exploit, prioritised replay): roots where the value
  and the eventual outcome disagree most. Cheaper; do it first.

#### Directions, in order

1. **Split the target's error, no training.** The target's regret against Stockfish with Stockfish's evaluation at the
   line ends instead of the value head, and with wider or deeper lines. If Stockfish leaves make it much better, the
   value head is the bottleneck: ground it (3, 6). If not, the improvement step is too weak: training-time search (4).
2. **Stop going backwards.** Targets from a frozen or slowly averaged target network (DQN-style), and a generation is
   promoted only if its prior's regret against Stockfish (or a match) isn't worse. A direction check per generation,
   even if each sample stays noisy.
3. **On-policy self-play to the end** from OTB start positions, the first moves played with some temperature so games
   don't all look alike: value target λ·z + (1 − λ)·q, deblunder. Thinking runs at ~48 roots/s, too slow for whole
   games: play most moves with the prior and the 1-ply wide check, think on ~25% of them (playout-cap randomization),
   and train the policy only on those. Needs the Rust actor (backlog, section 2), a replay buffer of the last
   generations and SPRT-gated promotion.
4. **Training-time Gumbel search as the expert** (Danihelka 2022, 16–32 simulations instead of hundreds). Search is
   allowed in training, and Gumbel's target improves the policy by construction. It replaces the 4 × 4 lines as the
   source of the target; the thinker still plays alone.
5. **Adversarial, later:** prioritised roots first, an exploiter once self-play games run.
6. **Control:** 10 generations with Stockfish values at the line ends (stage A-like labels). If the prior still drifts
   with good leaves, the trainer or the architecture is at fault; if not, the signal is, and this measures how much
   grounding is needed.

### Outside teachers

Options for better starting weights or an anchor, if grounding needs them.

- **Stage A: Stockfish action values.** DeepMind's ChessBench (the data behind "Grandmaster-Level Chess Without
  Search", 2024: ~2895 Lichess blitz Elo with a plain transformer): ~10M Lichess games with a Stockfish score for every
  legal move. Believed Apache-2.0; check the license. Fits the per-move q directly; the paper found per-move values beat
  imitating the best move. Check whether it keeps "mate in N" (loopnet.md, "Endgames"). Our own labels: Stockfish
  multipv at low depth on OTB positions.
- **Stage B: Leela's public training data.** Zero-knowledge self-play: per position a soft policy target (MCTS visit
  shares), WDL and plies-left. Needs a Rust converter from Leela's chunk format (its 1858-move policy to our 64×64 + 72
  layout, the current position of its 8-position history). Check the license.

## Checking that it thinks

- **Ablation:** the same model with its memory dropped or shuffled must get worse (`--memory none|shuffle`). If not,
  the reader ignores the lines (the LoopNet trap).
- **Depth:** puzzle accuracy and mate-in-n solved vs K and D; D = 4 should beat D = 1.
- **Ordinary positions:** `scripts/experiments/thinker_stockfish_check.py`: regret against Stockfish of the prior, the
  thinker and the target, on 3000 roots (849 balanced), paired against LoopNet with bootstrap intervals. Puzzles alone
  reward training on puzzle roots; this is the pass criterion.
- **Endgames** (sandbox): mate rate and excess length against the DTM optimum, perfect defender.
- **Elo** against Stockfish, once the thinking time fits 10+0.1 (LoopNet: 2263).

## Later

- **Network-chosen branches:** the network picks which replies to branch on (the prior's top B is built).
- **Learned expansion and halting:** the reader chooses which line to extend next and when to stop (PonderNet-style),
  a fully learned search as in MCTSnets, trained with RL (reward: how much the final decision improves).

## Model size and GPU (GPU.ai)

Current runs: 36.2M parameters (d512), up to 44.6M with an 8-layer reader, on an RTX 3090; a generation of 4096 roots
and 200 steps of 128 takes 2–5 min with bf16 and `torch.compile`. Grow the model only once the targets improve (a
bigger reader already fits today's). Use on-demand instances (no spot capacity); checkpoints resume with `--resume`.
