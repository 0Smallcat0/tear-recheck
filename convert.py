"""Add the settings that robomimic 0.3 expects and the 2021 policies do not have (all switched off by default).
The weights stay as they are.   python convert.py policy.pth"""
import json, sys
import torch
from robomimic.config import config_factory


def fill(have, default):
    for k, v in default.items():
        if k not in have:
            have[k] = v
        elif isinstance(v, dict) and isinstance(have[k], dict):
            fill(have[k], v)


d = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
c = json.loads(d["config"])
fill(c["algo"], json.loads(config_factory(c["algo_name"]).dump())["algo"])
d["config"] = json.dumps(c)
torch.save(d, sys.argv[1])
