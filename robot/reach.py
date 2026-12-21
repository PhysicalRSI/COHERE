"""Read-only backend kinematics and path checks. Poses use metres and wxyz quaternions."""
from __future__ import annotations

import math

from .backend import HTTPBackend, RobotBackend, RobotError, endpoints
from .fence import CONTACT, REJECT, START_TOL_M, FenceGuard
from .motion import SIDES, Limits, Target, blend, matrix_to_quat, quat_angle, state_grips, state_joints, tcp_pose, unit

MAX_JUMP_RAD = 0.35            # the device refuses a frame this far from the measured joints (TARGET_JUMP)
# Reject a joint-space leg if the backend diverges too far from its planned branch.
PLAN_TOL_RAD = 0.5
GAP_CAP_M = 0.1                # gap_m: the two arms' distance is resolved up to this (above it: reported as this)
MARGINAL_GAP_M, MARGINAL_FLOOR_M, MARGINAL_LIMIT_RAD = 0.02, 0.01, 0.1   # a passing pose closer than these: marginal
MAX_POSES = 20
YAW180_DEGS = (0.0, 180.0)                                      # free="yaw180": the jaw symmetry
YAW_DEGS = (0.0, 30.0, -30.0, 60.0, -60.0, 90.0, -90.0, 120.0, -120.0, 150.0, -150.0, 180.0)   # free="yaw"
ORIENTATION_PAIRS = (                                           # free="orientation": (tilt about tool x, yaw) deg
    *((0.0, y) for y in (0.0, 45.0, -45.0, 90.0, -90.0, 135.0, -135.0, 180.0)),
    *((p, y) for y in (0.0, 45.0, -45.0, 90.0, -90.0) for p in (20.0, -20.0)),
    (35.0, 0.0), (35.0, 180.0),
)
GOOD_MARGIN_RAD = 0.1          # free-axis choice: a passing orientation this far from every joint limit is kept as is
FREE_MODES = (None, "none", "yaw", "yaw180", "orientation")


def _quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]


def _axis_angle_quat(axis, deg):
    ax, ay, az = unit(axis)
    half = math.radians(deg) * 0.5
    s = math.sin(half)
    return [math.cos(half), ax * s, ay * s, az * s]


def candidate_poses(pose, free):
    """Candidate TCP poses for ``pose`` under the free-axis mode ``free`` (shared by reachable and move_to_pose): the
    requested pose first, the others its orientation turned about the tool axes, q * Rz(yaw) * Rx(tilt)."""
    if free not in FREE_MODES:
        raise RobotError(400, f"unknown free mode {free!r} (expected None, 'none', 'yaw', 'yaw180', or 'orientation')")
    if free in (None, "none"):
        return [list(pose)]
    xyz, q = list(pose[:3]), unit(pose[3:])
    pairs = [(0.0, yaw) for yaw in (YAW180_DEGS if free == "yaw180" else YAW_DEGS)] if free != "orientation" \
        else ORIENTATION_PAIRS
    out = []
    for tilt, yaw in pairs:
        turn = _quat_mul(_axis_angle_quat((0.0, 0.0, 1.0), yaw), _axis_angle_quat((1.0, 0.0, 0.0), tilt))
        out.append(list(pose) if tilt == yaw == 0.0 else xyz + unit(_quat_mul(q, turn)))
    return out


def deviation_deg(requested, pose):
    """Angle in degrees between the orientations of two TCP poses."""
    return math.degrees(quat_angle(unit(requested[3:]), unit(pose[3:])))


def is_good(res):
    """A check result that passes outright (not contact-guarded) with a joint-limit margin of at least
    GOOD_MARGIN_RAD."""
    return (bool(res.get("ok")) and res.get("floor") != "contact"
            and float(res.get("limit_margin_rad") or 0.0) >= GOOD_MARGIN_RAD)


def best_index(candidates, check_results):
    """Index of the candidate to take (``check_results`` follow ``candidates``, maybe fewer: a search that stopped
    early), or None when none passed: the requested orientation (``candidates[0]``) when it passes with a good margin
    (``is_good``), else the passing candidate closest to it in angle, those passing outright (not contact-guarded)
    first, then those with a good margin (ties: the larger margin, then the earlier candidate)."""
    passing = [i for i, res in enumerate(check_results) if res.get("ok")]
    if not passing:
        return None
    return min(passing, key=lambda i: (check_results[i].get("floor") == "contact", not is_good(check_results[i]),
                                       round(deviation_deg(candidates[0], candidates[i]), 3),
                                       -float(check_results[i].get("limit_margin_rad") or 0.0), i))


def candidates_line(check_results):
    """"3/12 candidates ok; failed: 6 IK_REJECTED, 3 COLLISION_RISK" of the candidates checked."""
    failed = {}
    for res in check_results:
        if not res.get("ok"):
            failed[res.get("error_code")] = failed.get(res.get("error_code"), 0) + 1
    ok = len(check_results) - sum(failed.values())
    return f"{ok}/{len(check_results)} candidates ok" + ("; failed: " + ", ".join(
        f"{n} {code}" for code, n in sorted(failed.items(), key=lambda e: -e[1])) if failed else "")


def pick_best_candidate(candidates, check_results):
    """The chosen candidate's result (``best_index``) with ``chosen_pose``, its ``deviation_deg`` from the requested
    orientation and ``candidates`` (``candidates_line``), or the requested one's failure with ``candidates``."""
    best = best_index(candidates, check_results)
    if best is None:
        return {**check_results[0], "chosen_pose": None, "deviation_deg": None,
                "candidates": candidates_line(check_results)}
    return {**check_results[best], "chosen_pose": [round(v, 5) for v in candidates[best]],
            "deviation_deg": round(deviation_deg(candidates[0], candidates[best]), 1),
            "candidates": candidates_line(check_results)}


class BackendIK:
    """Read-only inverse and forward kinematics on the same backend as the session."""

    def __init__(self, backend: RobotBackend):
        self.backend = backend
        bounds = backend.request("GET", "/ik")
        self.lower = self._vector(bounds, "lower", 6)
        self.upper = self._vector(bounds, "upper", 6)
        if any(a >= b for a, b in zip(self.lower, self.upper)):
            raise RobotError(502, "Invalid backend joint limits")

    @staticmethod
    def _vector(reply, key, size):
        values = reply.get(key)
        if (not isinstance(values, list) or len(values) != size
                or not all(type(v) in (float, int) and math.isfinite(v) for v in values)):
            raise RobotError(502, f"Invalid backend vector {key}")
        return values

    def solve(self, arm, tcp, seeds, grips):
        reply = self.backend.request("POST", "/ik", {"arm": arm, "tcp": tcp, "seeds": seeds, "grips": grips})
        if reply.get("ok") is True:
            q = self._vector(reply, "q", 6)
            if any(not lo <= v <= hi for v, lo, hi in zip(q, self.lower, self.upper)):
                raise RobotError(502, "Backend returned a joint outside its limits")
        elif not isinstance(reply.get("error"), str):
            raise RobotError(502, "Invalid backend IK response")
        return reply

    def fk(self, arm, q):
        return self._vector(self.backend.request("POST", "/fk", {"arm": arm, "q": q}), "tcp", 7)


# -- joint-space legs (the daemon's fallback where a straight TCP line flips the IK branch; this module's check) ----
def simulate(ik, frames, seeds, grips, previous=None):
    """The station IK along ``frames`` ([{arm: Target}]: the moving arms' TCP targets) as the device asks it: seeded
    with ``seeds`` ({arm: joints}, both arms: the device's tracked joints), then with each answer; an arm whose target
    did not change (``previous``: {arm: Target} before the first frame) is not asked.  -> ([{arm: joints}] per frame
    passed, None), or (those, {"arm", "code", "why", "frame", "frames", "q": that arm's last joints}) at the first
    refusal or jump > MAX_JUMP_RAD."""
    q, grips, out = dict(seeds), dict(grips), []
    last = {arm: t.pose() for arm, t in (previous or {}).items()}
    for index, targets in enumerate(frames):
        grips.update({arm: t.grip for arm, t in targets.items()})
        for arm, target in targets.items():
            pose = target.pose()
            if arm in last and max(abs(a - b) for a, b in zip(pose, last[arm])) < 1e-9:
                continue
            reply = ik.solve(arm, pose, q, grips)
            where, at = f"at frame {index + 1}/{len(frames)}", {"frame": index + 1, "frames": len(frames), "q": q[arm]}
            if not reply.get("ok"):
                why = reply.get("error") or "IK rejected"
                return out, {"arm": arm, "code": reply.get("code") or "IK_REJECTED", **at,
                             "why": f"{where} the station refuses it: {why}"}
            jump = max(abs(a - b) for a, b in zip(reply["q"], q[arm]))
            if jump > MAX_JUMP_RAD:
                return out, {"arm": arm, "code": "TARGET_JUMP", **at,
                             "why": f"{where} the straight path's joints jump {jump:.2f} rad (an IK branch change; the "
                                    f"device refuses > {MAX_JUMP_RAD:g})"}
            q, last[arm] = {**q, arm: reply["q"]}, pose
        out.append(q)
    return out, None


def joint_line(q0, q1, count):
    """``count`` frames along the straight line in joint space q0 -> q1 (q0 excluded; inside the joint box)."""
    return [[a + (b - a) * k / count for a, b in zip(q0, q1)] for k in range(1, count + 1)]


def joint_leg(ik, arm, q0, goal, seeds, grips, frames, cap, more_seeds=()):
    """A joint-space leg of ``arm`` from its joints ``q0`` to the TCP pose ``goal``: the station IK of the goal seeded
    with ``q0``, with zero and with ``more_seeds`` (e.g. the last good joints of the straight line: a local solve from
    a far branch can diverge), the answer nearest q0, then ``joint_line`` in max(``frames``, ceil(largest change /
    ``cap`` rad a frame)) frames.  -> ([joints] per frame, None) or (None, {"arm", "code", "why"})."""
    best, first = None, None
    for seed in [list(q0), [0.0] * len(q0), *(list(m) for m in more_seeds if m)]:
        reply = ik.solve(arm, list(goal), {**seeds, arm: seed}, grips)
        first = first or reply
        if reply.get("ok"):
            change = max(abs(b - a) for a, b in zip(q0, reply["q"]))
            if best is None or change < best[0]:
                best = (change, reply["q"])
    if best is None:
        why = first.get("error") or "IK rejected"
        return None, {"arm": arm, "code": first.get("code") or "IK_REJECTED",
                      "why": f"the station refuses its goal: {why}"}
    return joint_line(q0, best[1], max(frames, math.ceil(best[0] / cap - 1e-9))), None


def model_tcp(model, q):
    """TCP pose [x, y, z, qw, qx, qy, qz] of joints ``q`` by the arm model's FK (collision.ArmModel)."""
    t = model.tcp(q)
    return [t[3], t[7], t[11]] + matrix_to_quat([t[0:3], t[4:7], t[8:11]])


def guard_leg(guard, arm, qs, targets, start_tcp, start_q, start_grip=None, gripper=False, grip=None):
    """``guard.guard`` of a joint-space leg's frames (joints ``qs``, ``targets``) -> its verdict with "arm" (the
    ``why`` of a hit says the frame); ``start_tcp`` / ``start_q`` / ``start_grip`` (None: unknown): where the move
    starts (an arm already outside may come back); ``gripper``: the action commands this arm's gripper (a floor hit is
    then a reject, as on the daemon's main path); ``grip``: the opening of every frame (default: the targets')."""
    path = [(t.pose(), guard.joints_for(arm, t.pose(), q), t.grip if grip is None else grip, gripper)
            for q, t in zip(qs, targets)]
    verdict = guard.guard(arm, path, start_tcp=start_tcp, start_q=start_q, start_grip=start_grip)
    if verdict["why"]:
        verdict["why"] = f"at frame {verdict['frame']}/{verdict['frames']}: {verdict['why']}"
    return {**verdict, "arm": arm}


def off_plan(sim, planned):
    """The first frame whose station answers leave the ``planned`` joints ({arm: [joints]}) of a joint-space leg by
    more than PLAN_TOL_RAD -> {"arm", "code": TARGET_JUMP, "why"} (the device would track another path), else None."""
    for k, q in enumerate(sim):
        for arm, line in planned.items():
            off = max(abs(a - b) for a, b in zip(q[arm], line[k]))
            if off > PLAN_TOL_RAD:
                return {"arm": arm, "code": "TARGET_JUMP", "why": f"at frame {k + 1}/{len(line)} the station IK leaves "
                                                                  f"the joint-space line by {off:.2f} rad"}
    return None


def refusal(where, straight, fallback):
    """Include both rejected paths while preserving the backend error."""
    return f"the straight TCP line of {where} failed: {straight['why']}; {fallback}"


def check(ik, arm, start_tcp, start_q, other_q, grips, poses, limits=None, guard=None, max_frames=None, stop=None):
    """Each pose as a move from ``start_tcp`` (joints ``start_q``; the other arm at ``other_q``) -> [{ok, error_code,
    why, at, path, turn_rad, limit_margin_rad, limit_joint, gap_m, floor_m, joints, floor?, contact_m?}].  ``path``
    "joint": the straight line failed only with TARGET_JUMP and the daemon's joint-space leg there passes (``guard``
    with an arm model needed).  Margins of a passing pose (``guard`` with an arm model; else None): ``gap_m`` the two
    arms' smallest predicted surface distance at the path's frames (the station guard's sphere model and measure,
    capped at GAP_CAP_M), ``floor_m`` the lowest gripper / wrist-camera point above the table there (GRIPPER_FLOOR's
    measure; from the joints the floor guard checked: the station's when they fit the frame's TCP, else the arm
    model's IK there). A contact verdict rejects ordinary motion and includes the measured floor margin.
    Fewer results than poses when no further pose is started: ``max_frames`` frames were checked (a path started is
    finished), or ``stop(result)`` was true."""
    limits = limits or Limits.from_env()
    step_m, step_deg = limits.max_linear_mps / limits.default_hz, limits.max_angular_dps / limits.default_hz
    other = "right" if arm == "left" else "left"
    start, out, frames = Target.from_pose(start_tcp, 1.0), [], 0
    model = guard.model if guard is not None else None
    mounts = guard.bases if model is not None else None
    # the floor guard's start: joints at the start TCP (start_q within the IK's tolerance, else the model's IK there
    # seeded with it: as the daemon's _floor_starts)
    floor_q0 = guard.joints_for(arm, start_tcp, start_q, tol_m=START_TOL_M) if model is not None else None

    def margins(q, q_floor, res, verdict=None):        # gap_m / floor_m of one frame (station / floor-check joints)
        if mounts and q is not None:
            pair = ((q, grips.get(arm, 1.0)), (other_q, grips.get(other, 1.0)))
            gap = model.clearance(*(pair if arm == "left" else pair[::-1]), mounts, below=GAP_CAP_M)[0]
            res["gap_m"] = min(res["gap_m"], gap) if res["gap_m"] is not None else gap
        floors = [] if q_floor is None else \
            [guard.lowest_world_z(arm, q_floor, grips.get(arm, 1.0))[0] - guard.table_z]
        if verdict is not None and verdict.get("lowest_m") is not None:
            floors.append(verdict["lowest_m"])         # a floor hit: its numbers, whatever joints it came from
        for floor in floors:
            res["floor_m"] = min(res["floor_m"], floor) if res["floor_m"] is not None else floor

    for pose in poses:
        if out and ((max_frames is not None and frames >= max_frames) or (stop is not None and stop(out[-1]))):
            break
        goal = Target.from_pose(pose, 1.0)
        if sum(a * b for a, b in zip(goal.quat, start.quat)) < 0:
            goal.quat = [-v for v in goal.quat]               # the daemon's shortest slerp
        n = max(1, math.ceil(max(math.dist(goal.pos, start.pos) / step_m,
                                 math.degrees(quat_angle(goal.quat, start.quat)) / step_deg) - 1e-9))
        q, floor_path = list(start_q), []
        res = {"ok": True, "error_code": None, "why": None, "at": None, "path": "straight", "gap_m": None,
               "floor_m": None}
        for k in range(1, n + 1):
            frames += 1
            tcp_k = blend(start, goal, k / n).pose()
            if guard is not None:                       # the fence before the IK (the floor below needs joints)
                fence_why = guard.check_fence(arm, tcp_k, start_tcp=start_tcp)
                if fence_why:
                    res.update(ok=False, error_code="FENCE", why=fence_why, at=round(k / n, 2))
                    break
            reply = ik.solve(arm, tcp_k, {arm: q, other: other_q}, grips)
            code, why = ((reply.get("code") or "IK_REJECTED", reply.get("error") or "IK rejected") if not reply.get("ok")
                         else (None, None))
            jump = max(abs(a - b) for a, b in zip(reply["q"], q)) if code is None else 0.0
            if jump > MAX_JUMP_RAD:
                code, why = "TARGET_JUMP", (f"the straight path's joints jump {jump:.2f} rad between two frames (an IK "
                                            f"branch change; the device refuses > {MAX_JUMP_RAD:g})")
            if code:
                res.update(ok=False, error_code=code, why=why, at=round(k / n, 2))
                break
            q_floor = guard.joints_for(arm, tcp_k, reply["q"], seeds=(q, floor_q0)) if guard is not None else None
            floor_path.append((tcp_k, q_floor, grips.get(arm, 1.0), False))
            q = reply["q"]
            margins(q, q_floor, res)
            if q_floor is None and guard is not None and guard.near_floor(arm, tcp_k):
                break                                   # cannot be checked: the floor guard below refuses it
        if guard is not None and floor_path:            # the floor along the frames solved (chained: one path)
            verdict = guard.guard(arm, floor_path, start_tcp=start_tcp, start_q=floor_q0, fence=False, total=n)
            if verdict["verdict"] in (CONTACT, REJECT):
                res.update(ok=False, error_code=verdict["code"], why=verdict["why"],
                           at=round(verdict["frame"] / n, 2))
                if verdict["verdict"] == CONTACT:
                    res.update(floor="contact", contact_m=verdict["descent_m"])
                margins(None, None, res, verdict)
        if res["error_code"] == "TARGET_JUMP" and model is not None:    # as the daemon: a joint-space leg instead
            seeds, grip = {arm: list(start_q), other: other_q}, grips.get(arm, 1.0)
            qs, fail = joint_leg(ik, arm, start_q, pose, seeds, grips, n, limits.max_joint_rps / limits.default_hz,
                                 more_seeds=[q])
            if fail is None:
                frames += len(qs)
                targets = [Target.from_pose(p, grip) for p in [model_tcp(model, v) for v in qs[:-1]] + [pose]]
                leg = guard_leg(guard, arm, qs, targets, start_tcp, floor_q0)
                fail = leg if leg["verdict"] in (CONTACT, REJECT) else None
                if fail is None:
                    sim, fail = simulate(ik, [{arm: t} for t in targets], seeds, grips)
                    fail = fail or off_plan(sim, {arm: qs})
            if fail is None:
                q = sim[-1][arm]
                res.update(ok=True, error_code=None, why=None, at=None, path="joint", gap_m=None, floor_m=None)
                for v, target in zip(qs, targets):
                    margins(v, guard.joints_for(arm, target.pose(), v), res)
                margins(None, None, res, leg)
            else:
                res.update(error_code=fail["code"], why=refusal(
                    "this move", {"code": "TARGET_JUMP", "why": res["why"], "q": q, "frame": k, "frames": n},
                    "a joint-space move there is not safe either: " + fail["why"]))
        limit = [min(v - lo, hi - v) for v, lo, hi in zip(q, ik.lower, ik.upper)]
        j = min(range(len(limit)), key=limit.__getitem__)
        res.update(turn_rad=round(max(abs(a - b) for a, b in zip(q, start_q)), 3),
                   limit_margin_rad=round(limit[j], 3), limit_joint=f"J{j + 1}",
                   gap_m=None if res["gap_m"] is None else round(min(res["gap_m"], GAP_CAP_M), 3),
                   floor_m=None if res["floor_m"] is None else round(res["floor_m"], 3),
                   joints=[round(v, 4) for v in q] if res["ok"] else None)
        out.append(res)
    return out


def solve_start(ik, model, side, pose, seeds, grips):
    """Static IK of a start pose of ``side``, the other arm at ``seeds[other]`` (its own start): the station IK seeded
    with ``seeds[side]`` (the device's current joints), then with zero.  The station also guards the joint path from
    its seed, which a start does not take: a COLLISION_RISK there is checked again at the pose itself -- the local arm
    model's IK from that seed, the station seeded with it (no path).  -> (joints, None) or (None, the refusal)."""
    refused = None
    for seed in (list(seeds[side]), [0.0] * 6):
        reply = ik.solve(side, list(pose), {**seeds, side: seed}, grips)
        if reply.get("ok"):
            return reply["q"], None
        if reply.get("code") == "COLLISION_RISK" and model is not None:
            q, converged = model.solve(seed, pose, iterations=200)
            if converged:
                reply = ik.solve(side, list(pose), {**seeds, side: q}, grips)
                if reply.get("ok"):
                    return reply["q"], None
        refused = refused or reply
    return None, refused


def reachable(robot, arm, poses, after=None, session=None, planned=(None, True), free=None,
              max_frames=None, stop=None):
    """-> {"ok": True, "start": {"from", "pose", "joints", "note"}, "results": [``check``'s, or with ``free``
    ``pick_best_candidate``'s]} or {"ok": False, "error", "error_code"} (a start pose the station refuses); ``brief``
    renders it for the agent.  ``max_frames`` / ``stop`` (without ``free``): end the search early, as in ``check``."""
    if arm not in SIDES:
        raise RobotError(400, f"arm must be left or right (got {arm!r})")
    if not 1 <= len(poses) <= MAX_POSES or any(len(p) != 7 or abs(math.hypot(*p[3:]) - 1) > 0.02 for p in poses):
        raise RobotError(400, f"poses: 1..{MAX_POSES} TCP poses [x, y, z, qw, qx, qy, qz] with a unit quaternion")
    if free not in FREE_MODES:
        raise RobotError(400, f"unknown free mode {free!r} (expected None, 'none', 'yaw', 'yaw180', or 'orientation')")
    if session is not None:
        if robot != session.robot:
            raise RobotError(400, "Session belongs to another robot")
        backend = session.backend
    else:
        default = endpoints(robot)
        backend = HTTPBackend(default["bridge_url"], default["token_file"])
    state = backend.state()
    seeds = state_joints(state, True) or state_joints(state, False)
    if seeds is None:
        raise RobotError(0, "device /state has no joints; is it connected?")
    grips = state_grips(state)
    if None in grips.values():
        raise RobotError(502, "Path checks require current gripper feedback", "DAEMON_ERROR")
    commanded = (session.status().get("commanded") if session else None) or \
        {s: {"pose": tcp_pose(state["tcp"][s])[0]} for s in SIDES}
    starts, source, note = {s: {"pose": commanded[s]["pose"], "current": True} for s in SIDES}, "commanded", None
    if after == "queue":
        end, exact = planned
        source = "queue"
        if end:
            for s, v in end.items():
                starts[s] = {"pose": v["pose"]}
                grips[s] = v.get("gripper", grips[s])
        if not exact:
            note = "the queue's planned end is approximate: an action could not be planned (no dry run / reset)"
    elif isinstance(after, dict):
        source = "given"
        for s, v in after.items():
            if s not in SIDES:
                raise RobotError(400, f"after: unknown arm {s!r}")
            starts[s] = dict(v) if isinstance(v, dict) else {"pose": list(v)}
    other = "right" if arm == "left" else "left"
    guard = FenceGuard.for_robot(robot)
    ik = BackendIK(backend)
    q = dict(seeds)
    for s in (other, arm):                       # a start pose: static IK, the other arm at its own start
        if "joints" in starts[s]:
            q[s] = [float(v) for v in starts[s]["joints"]]
            starts[s]["pose"] = ik.fk(s, q[s])
        elif not starts[s].get("current"):
            q[s], refused = solve_start(ik, guard.model, s, starts[s]["pose"], {**q, s: seeds[s]}, grips)
            if refused:
                return {"ok": False, "error_code": refused.get("code") or "IK_REJECTED",
                        "error": f"start pose of the {s} arm: {refused.get('error')}"}
    if free in (None, "none"):
        results = check(ik, arm, starts[arm]["pose"], q[arm], q[other], grips, poses, guard=guard,
                        max_frames=max_frames, stop=stop)
    else:
        results = []
        for pose in poses:
            cands = candidate_poses(pose, free)
            cand_results = check(ik, arm, starts[arm]["pose"], q[arm], q[other], grips, cands, guard=guard)
            results.append(pick_best_candidate(cands, cand_results))
    return {"ok": True, "start": {"from": source, "pose": [round(v, 5) for v in starts[arm]["pose"]],
                                  "joints": [round(v, 4) for v in q[arm]], "note": note}, "results": results}


def marginal(res):
    """Why a passing pose is marginal (execution differs from this check by millimetres), or None."""
    out = []
    if res.get("limit_margin_rad") is not None and res["limit_margin_rad"] < MARGINAL_LIMIT_RAD:
        out.append(f"{res['limit_joint']} {res['limit_margin_rad']:g} rad from its limit")
    if res.get("gap_m") is not None and res["gap_m"] < MARGINAL_GAP_M:
        out.append(f"arms {res['gap_m'] * 100:.1f} cm apart")
    if res.get("floor") == "contact":
        into = f" {-res['floor_m'] * 100:.1f} cm" if res.get("floor_m") is not None else ""
        out.append(f"gripper model{into} into the table: contact protection required")
    elif res.get("floor_m") is not None and res["floor_m"] < MARGINAL_FLOOR_M:
        out.append(f"gripper {res['floor_m'] * 100:.1f} cm above the table" if res["floor_m"] >= 0 else
                   f"gripper model {-res['floor_m'] * 100:.1f} cm into the table")
    return "; ".join(out) or None


def brief(reply):
    """``reachable``'s reply for the agent: ``start_note`` (when the start is approximate), a ``summary`` ("1/2
    reachable: #2", 1-based), per pose a failure {error_code, at, why} or a pass {gap_m, floor_m, floor: "contact"?,
    limit, turn_rad, marginal?, path: "joint"?}. Null fields are omitted."""
    if not reply.get("ok"):
        return {"ok": False, "error_code": reply.get("error_code"), "error": reply.get("error")}
    out, passing = [], []
    for i, res in enumerate(reply["results"], 1):
        if res["ok"]:
            passing.append(f"#{i}")
            item = {"chosen_pose": res.get("chosen_pose"), "deviation_deg": res.get("deviation_deg"),
                    "gap_m": res.get("gap_m"), "floor_m": res.get("floor_m"), "floor": res.get("floor"),
                    "limit": f"{res['limit_joint']} {res['limit_margin_rad']:g} rad", "turn_rad": res.get("turn_rad"),
                    "marginal": marginal(res), "path": "joint" if res.get("path") == "joint" else None}
        else:
            item = {"error_code": res.get("error_code"), "at": res.get("at"), "why": res.get("why"),
                    "floor": res.get("floor")}
        item["candidates"] = res.get("candidates")
        out.append({k: v for k, v in item.items() if v is not None})
    n, start = len(out), reply["start"]
    summary = f"{len(passing)}/{n} reachable" + (f": {', '.join(passing)}" if 0 < len(passing) < n else "")
    return {"ok": True, **({"start_note": start["note"]} if start.get("note") else {}), "summary": summary,
            "results": out}
