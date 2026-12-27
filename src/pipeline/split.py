"""Episode-level split + window construction with hard cross-episode guard.

Lesson carried from the old project: frame-level split leaks, and windows
that cross episode boundaries create noisy labels. Both are made
structurally impossible here: split happens on episode ids only, and every
window is asserted to lie inside a single episode before it is emitted.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass


class CrossEpisodeWindowError(ValueError):
    pass


@dataclass(frozen=True)
class Episode:
    episode_id: str
    source: str          # e.g. "bridge" / "droid" / "ego4d" / "ssv2" / "epic" / "pusht"
    domain: str          # "robot" | "human"
    length: int          # frames
    has_action: bool


def _hash_frac(seed: int, episode_id: str) -> float:
    h = hashlib.sha256(f"{seed}:{episode_id}".encode()).digest()
    return int.from_bytes(h[:8], "big") / 2**64


def split_episodes(episodes, val_frac=0.05, test_frac=0.05, seed=42):
    """Deterministic episode-level split. Same episode never in two splits."""
    assert 0 <= val_frac + test_frac < 1
    train, val, test = [], [], []
    for ep in episodes:
        f = _hash_frac(seed, ep.episode_id)
        if f < test_frac:
            test.append(ep)
        elif f < test_frac + val_frac:
            val.append(ep)
        else:
            train.append(ep)
    ids = [set(e.episode_id for e in s) for s in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2]), \
        "episode leakage across splits"
    return train, val, test


def assert_window_within_episode(episode: Episode, start: int, horizon: int):
    """Raise if [start, start+horizon) is not fully inside the episode."""
    if start < 0 or horizon <= 0 or start + horizon > episode.length:
        raise CrossEpisodeWindowError(
            f"window [{start},{start + horizon}) escapes episode "
            f"{episode.episode_id} (length {episode.length})"
        )


def make_windows(episode: Episode, obs_len: int, act_len: int, stride: int = 1):
    """Yield (episode_id, start) windows; obs+act must fit inside episode.

    Windows that would cross the episode end are simply not emitted
    (no padding, no cross-episode stitching)."""
    total = obs_len + act_len
    starts = []
    for start in range(0, episode.length - total + 1, stride):
        assert_window_within_episode(episode, start, total)
        starts.append((episode.episode_id, start))
    return starts
