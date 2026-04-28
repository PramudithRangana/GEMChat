import os
import random
import json
import torch
from pathlib import Path



def get_project_root():
    """Returns the absolute path to GEMChat regardless of where the script is run."""
    # This finds the directory 2 levels up from src/helpers.py
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def resolve_path(relative_path):
    """Converts a relative path like 'DATA/tokens.npy' to an absolute path."""
    return os.path.join(get_project_root(), relative_path.replace("../", ""))


def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_config(path):
    p = Path(path)
    if not p.exists():
        return {}
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_checkpoint(model, optimizer, step, dir_path):
    p = Path(dir_path)
    p.mkdir(parents=True, exist_ok=True)
    filename = f"ckpt_{step}.model"
    out = p / filename
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict() if optimizer is not None else None,
        "step": step
    }, out)
    return str(out)


def load_checkpoint(path, model, optimizer=None, map_location=None):
    import torch
    checkpoint = torch.load(path, map_location=map_location)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])  # supports our save format
    else:
        model.load_state_dict(checkpoint)
    if optimizer is not None and checkpoint.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    return checkpoint.get("step", None)
