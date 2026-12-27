"""A small camera bump (about 12 px in a 640 px picture) is reported as a viewpoint change.

The recording is the rendered desk from abdumutalipabay0/what-moved (MIT, see the LICENSE next to it):
12 episodes, the front camera moved 12.3 px after episode 7, the side camera still. Reported in rdq issue #3.
"""

from pathlib import Path

import pytest

DESK = Path(__file__).parent / "data" / "desk_camera_move"


def test_small_camera_move_is_found():
    pytest.importorskip("av")
    from rdq.report import audit

    res = audit(DESK, video_full=True)
    views = [f for f in res["findings"] if f["check"] == "video.viewpoint_change"]
    assert len(views) == 1, views
    assert "front" in views[0]["message"]
    assert views[0]["episodes"] == [8, 9, 10, 11]


def test_camera_bumped_and_put_back():
    """Episodes in the order 0-3, 8-11, 4-7: the camera moves and then returns (issue #3, follow-up)."""
    pytest.importorskip("av")
    import rdq.video as V
    from rdq.report import audit

    seen = []
    orig = V.viewpoints
    V.viewpoints = lambda records: (seen.append(records), orig(records))[1]
    try:
        audit(DESK, video_full=True)
    finally:
        V.viewpoints = orig
    order = [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7]
    remap = {old: new for new, old in enumerate(order)}
    found = [orig([dict(r, episode=remap[r["episode"]]) for r in recs]) for recs in seen]
    found = [f for f in found if f]
    assert len(found) == 1
    assert sorted(map(sorted, found[0]["groups"])) == [[0, 1, 2, 3, 8, 9, 10, 11], [4, 5, 6, 7]]
