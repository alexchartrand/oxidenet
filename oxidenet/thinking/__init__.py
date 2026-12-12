"""ThinkNet's lines and training targets, shared by the engine, the full-chess trainer and the endgame
sandbox (docs/brain.md, "ThinkNet: thinking on the board").

Value convention: V(s) is the expected score for the side to move, the target for V(s) is -gamma * V(s')
for the position s' after the move, a checkmated side to move is worth exactly -1 and a draw 0. A mate
in n plies is then worth gamma^n.
"""
