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
