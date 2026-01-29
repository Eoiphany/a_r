import os
import sys
import importlib.util
from typing import Tuple

import numpy as np
import torch
from torchvision import transforms

# Get the root directory dynamically
_ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PMNET_PY_PATH = os.path.join(_ROOT_DIR, "PMNet.py")
PMNET_WEIGHTS = os.path.join(_ROOT_DIR, "pmnet_weights.pt")

_CACHE = {"model": None, "device": None}


def _get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_pmnet(model_path: str | None = None) -> Tuple[torch.nn.Module, torch.device]:
    if _CACHE["model"] is not None:
        return _CACHE["model"], _CACHE["device"]

    model_path = model_path or PMNET_WEIGHTS
    pmnet_dir = os.path.dirname(PMNET_PY_PATH)
    pmnet_name = os.path.splitext(os.path.basename(PMNET_PY_PATH))[0]
    pmnet_cls = None
    if os.path.exists(PMNET_PY_PATH):
        spec = importlib.util.spec_from_file_location(pmnet_name, PMNET_PY_PATH)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]
        pmnet_cls = getattr(module, "PMNet", None)
    if pmnet_cls is None:
        sys.path.append(pmnet_dir)
        from PMNet import PMNet

    model = PMNet(
        n_blocks=[3, 3, 27, 3],
        atrous_rates=[6, 12, 18],
        multi_grids=[1, 2, 4],
        output_stride=16,
    )
    device = _get_device()
    
    # Try to load checkpoint if it exists, otherwise use randomly initialized model
    if os.path.exists(model_path):
        try:
            ckpt = torch.load(model_path, map_location="cpu")
            if isinstance(ckpt, dict) and "state_dict" in ckpt:
                ckpt = ckpt["state_dict"]
            model.load_state_dict(ckpt)
            print(f"[PMNet] Loaded weights from {model_path}")
        except Exception as e:
            print(f"[PMNet] Warning: Failed to load weights from {model_path}: {e}. Using randomly initialized model.")
    else:
        print(f"[PMNet] Warning: Model weights not found at {model_path}. Using randomly initialized model.")
    
    model.to(device)
    model.eval()

    _CACHE["model"] = model
    _CACHE["device"] = device
    return model, device


def infer_pmnet(inputs: np.ndarray, model_path: str | None = None) -> np.ndarray:
    """Run PMNet inference.

    inputs: HxWx2 float array in [0,1].
    Returns: HxW float array in [0,1].
    """
    model, device = load_pmnet(model_path=model_path)
    tensor = transforms.ToTensor()(inputs).float().unsqueeze(0).to(device)
    with torch.no_grad():
        pred = torch.clip(model(tensor), 0, 1)
    return pred[0, 0].detach().cpu().numpy()
