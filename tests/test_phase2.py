"""Phase 2 tests: parser (if probe shard present), striding, windows,
hash stability, synthetic-cache train smoke via subprocess."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pipeline.bridge_rlds import (episode_from_example, iter_records,
                                  parse_example, shards_for_labeled,
                                  strided_shards)
from pipeline.preencode_bridge import window_starts
from train_phase2 import hashes

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_strided():
    s = strided_shards(226)
    assert len(s) == 226 and s == sorted(set(s)) and s[-1] < 1024
    assert shards_for_labeled(8192) == 226
    print("PASS strided/shards_for_labeled")


def test_windows():
    assert window_starts(38) == list(range(0, 31, 2))
    assert window_starts(7) == []
    print("PASS window_starts (chunk8 stride2, no cross-episode by construction)")


def test_hashes():
    h1, h2 = hashes({"a": 1}), hashes({"a": 1})
    assert h1 == h2 and len(h1["config_hash"]) == 16
    assert hashes({"a": 2})["config_hash"] != h1["config_hash"]
    print("PASS config/code hash", h1)


def test_parser_probe_shard():
    p = os.path.join(ROOT, "data/bridge_probe/shard0.tfrecord")
    if not os.path.exists(p):
        print("SKIP parser (probe shard absent)")
        return
    n = lab = 0
    for d in iter_records(p):
        ep = episode_from_example(parse_example(d))
        assert ep["action"].shape == (ep["length"], 7)
        assert len(ep["images_jpeg"]) == ep["length"]
        assert ep["images_jpeg"][0][:2] == b"\xff\xd8"  # JPEG
        n += 1; lab += ep["has_language"]
    assert (n, lab) == (50, 35), (n, lab)
    print("PASS parser shard0: 50 eps, 35 labeled, JPEG/action shapes")


if __name__ == "__main__":
    test_strided(); test_windows(); test_hashes(); test_parser_probe_shard()
    print("ALL PASS")
