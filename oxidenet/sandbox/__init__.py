"""The endgame sandbox (docs/brain.md, "ThinkNet: thinking on the board").

A tiny network learns to mate in KRK, KQK and KRRK from zero by self-play, with TD value targets and
a 1-ply policy-improvement target, measured against the DTM tablebases after every generation (`train`).
The same loop runs a ThinkNet, which reads K lines of depth D played on the board; `ablation` checks that
it uses them and `defense` how truthful they are.
"""
