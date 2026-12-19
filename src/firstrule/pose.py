"""SkillCorner body-pose data (two matches), streamed into memory from Hugging Face. Nothing is written to disk.

Pose runs at 25 frames a second; pose frame = round(tracking frame x 2.5). Joints are in pitch metres, in the same
coordinates as the tracking data (before flipping for attacking direction).
"""
from __future__ import annotations

import io
import json
import re
import zipfile

import numpy as np
import requests

POSE_MATCHES = (1925299, 1996435)
_URL = "https://huggingface.co/datasets/SkillCorner/opendata-bodypose/resolve/a62e1ec1e3b82952042a7f7fa9dafd77c0e0822a/raw/{mid}.jsonl.zip"
_NEED = ("nose", "lEar", "rEar", "lShoulder", "rShoulder")


def pose_frame(tracking_frame: int) -> int:
    return int(round(tracking_frame * 2.5))


def load_pose(match_id: int, tracking_frames) -> dict:
    """{tracking frame: {player_id: {joint: (x, y, z)}}} for the requested tracking frames (head and shoulders only)."""
    want = {pose_frame(f): int(f) for f in tracking_frames}
    r = requests.get(_URL.format(mid=match_id), timeout=600)
    r.raise_for_status()
    out, rx = {}, re.compile(rb'"frame":\s*(\d+)')
    with zipfile.ZipFile(io.BytesIO(r.content)) as z, z.open(z.namelist()[0]) as fh:
        for line in fh:
            m = rx.search(line[:60])
            if not m or int(m.group(1)) not in want:
                continue
            d = json.loads(line)
            players = {}
            for p in d["player_data"]:
                j = p.get("joints")
                if j and all(k in j for k in _NEED):
                    players[int(p["player_id"])] = {k: np.array(j[k]["xyz"], dtype=float) for k in _NEED}
            out[want[int(m.group(1))]] = players
    return out


def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def head_direction(j: dict):
    """Where the head points on the ground: nose minus the midpoint of the ears."""
    return _unit((j["nose"] - (j["lEar"] + j["rEar"]) / 2)[:2])


def body_direction(j: dict):
    """Way the chest faces on the ground: perpendicular to the shoulder line, on the side the nose is."""
    s = (j["rShoulder"] - j["lShoulder"])[:2]
    n = np.array([-s[1], s[0]])
    mid = ((j["lShoulder"] + j["rShoulder"]) / 2)[:2]
    if np.dot(n, j["nose"][:2] - mid) < 0:
        n = -n
    return _unit(n)
