"""Exercise wrist depth across a separate PNG fetch, without a device or a streamer."""
import struct
import unittest
from unittest.mock import Mock, patch

from robot import daemon
from robot.motion import SIDES, Target


class WristDepthTest(unittest.TestCase):
    def setUp(self):
        with patch.object(daemon.collision.ArmModel, "for_robot"), patch.object(daemon.fence.FenceGuard, "for_robot"):
            self.session = s = daemon.SessionDaemon("offline", "test", bridge_url="offline", token_file="unused",
                                                    backend=Mock())
        s.bridge = Mock()
        s.state, s.session_id = "running", "test"
        s.commanded = {side: Target([0, 0, 0], [1, 0, 0, 0], 0.5) for side in SIDES}
        s.fence.guard.return_value = {"verdict": daemon.fence.PASS}
        s._pace = lambda start, base, frames, *args: (frames, None, [])
        meta = dict(has_depth=True, captured_at=1.1, depth_captured_at=1.1)
        s.bridge.state.return_value = dict(connected=True, session=dict(id="test", state="active"), observed_at=1.,
                                           cameras={"live": dict.fromkeys(daemon.CAMERAS, meta)},
                                           ideal_joints={side: [0.] * 6 for side in SIDES},
                                           tcp={side: {"grip": 0.5} for side in SIDES})
        s.bridge.request.return_value = b"".join(struct.pack(">BI", i, 1) + b"x" for i in range(3))
        s._depth_png_size = Mock(return_value=(1, 1))
        s._capture("initial")

    def move_left(self):
        s = self.session
        result = s.submit({"waypoints": [{"left": {"pose": [0.02, 0, 0, 1, 0, 0, 0]}}]})
        s.queue.clear()
        action = s.actions[result["id"]]
        action.state = "executing"
        return action

    def check_capture(self, action=None):
        def fetch(camera):
            if camera == "cam_left_wrist":
                # Settle an existing action, or run a whole action between the two reads.
                moving = action if action is not None else self.move_left()
                moving.state = "completed"
            return b"png", 1, 1, 1.

        self.session._fetch_validated_depth = fetch
        record = self.session._depth_snapshot(daemon.CAMERAS)
        self.assertEqual(set(record["depth"]), {"cam_head", "cam_right_wrist"})
        self.assertTrue(record["depth_error"]["cam_left_wrist"].startswith("STALE:"))
        self.session._fetch_validated_depth = Mock(return_value=(b"png", 1, 1, 1.))
        self.assertEqual(set(self.session._depth_snapshot(daemon.CAMERAS)["depth"]), set(daemon.CAMERAS))

    def test_arm_settles_during_fetch(self):
        self.check_capture(self.move_left())

    def test_whole_action_during_fetch(self):
        self.check_capture()
