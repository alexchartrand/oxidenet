"""Reading the settings of runs saved before the sectioned configs: one flat dict of command-line options,
under "args" in their checkpoints."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

POLICY_OPTIONS = {
    "data": "data.path",
    "endgames": "data.endgames",
    "endgame_fraction": "data.endgame_fraction",
    "min_elo": "data.min_elo",
    "val_fraction": "data.val_fraction",
    "num_workers": "data.num_workers",
    "epochs": "training.epochs",
    "batch_size": "training.batch_size",
    "warmup_steps": "training.warmup_steps",
    "lr": "training.lr",
    "grad_clip": "training.grad_clip",
    "value_weight": "training.value_weight",
    "moves_left_weight": "training.moves_left_weight",
    "amp": "training.amp",
    "compile": "training.compile",
    "seed": "training.seed",
    "val_every": "validation.every",
    "max_val_batches": "validation.max_batches",
    "log_every": "logging.every",
    "save_every": "logging.save_every",
}


def convert(args: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    """The sections of a config from the flat options `args` and the weights `state` of an old checkpoint.

    Complete for the policy trainer, whose runs can be resumed. For the ThinkNet trainer and the sandbox, only
    what reading their checkpoints needs: the network, how it thinks, and the data filters or endgames."""
    out: dict[str, dict[str, Any]] = {"model": _model(args, state)}
    if "tablebases" in args or "roots" in args:
        out["thinking"] = {k: args[k] for k in ("branch", "wide", "repetition") if k in args}
    if "tablebases" in args:
        out["data"] = {"endgames": args["endgames"].split(",")}
    elif "roots" in args:
        out["data"] = {"min_elo": args["min_elo"], "val_fraction": args["val_fraction"]}
    else:
        for old, new in POLICY_OPTIONS.items():
            if old in args:
                section, key = new.split(".")
                out.setdefault(section, {})[key] = args[old]
        for key in ("path", "endgames"):
            if out.get("data", {}).get(key) is not None:
                out["data"][key] = _moved(str(out["data"][key]))
        # Runs from before the moves-left head have none.
        out.setdefault("training", {}).setdefault("moves_left_weight", 0.0)
    return out


def _moved(path: str) -> str:
    """The data folder was called output/."""
    return "data/" + path.removeprefix("output/") if path.startswith("output/") else path


def _model(args: Mapping[str, Any], state: Mapping[str, Any]) -> dict[str, Any]:
    name = args.get("model", "mlp")  # runs from before LoopNet
    moves_left = args.get("moves_left_weight", 0) > 0
    if name == "thinknet":
        keys = ("dim", "heads", "enc_layers", "loop_layers", "reader_layers", "prior_iterations", "lines", "line_depth")
        return {"name": name, **{k: args[k] for k in keys if k in args}}
    if name == "loopnet":
        keys = ("dim", "heads", "enc_layers", "loop_layers", "iterations")
        return {"name": name, **{k: args[k] for k in keys}, "moves_left": moves_left}
    # The MLP's sizes are read from the weights: the first runs didn't save them.
    if "value.0.weight" not in state:
        raise ValueError("the checkpoint was saved before the value head was added: retrain it")
    return {
        "name": "mlp",
        "hidden": state["policy.weight"].shape[1],
        "depth": sum(k.startswith("trunk.") and k.endswith(".weight") for k in state),
        "value_hidden": state["value.0.weight"].shape[0],
        "moves_left": "moves_left.weight" in state,
    }
