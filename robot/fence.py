"""Workspace, table and wrist-camera collision checks.

A straight move is rejected if its TCP leaves the workspace or the gripper crosses
the floor. A contact verdict distinguishes gripper-only incursions into the configured
contact band. The caller must request contact sensing explicitly. An arm already
outside a bound may retreat without increasing the violation.
"""
from __future__ import annotations

import math

from . import geometry
from .collision import IK_TOL_M, inverse, mul
from .motion import quat_angle, unit

DEFAULT_FLOOR_TOL_M = 0.010
CONTACT_FLOOR_TOL_M = 0.045     # until_contact: TCP allowance below the table; the contact band below the floor line
HOVER_MARGIN_M = 0.010          # a contact-guarded move hovers this far above where the model clears the floor line
# Near the table, missing joint feedback prevents a valid floor check.
FLOOR_REACH_M = 0.16
MATCH_TOL_M = 0.002             # given joints count as a frame's only when the model's FK puts the TCP this close
START_TOL_M = IK_TOL_M          # ... a move's start's (measured / tracked): within the IK's own tolerance, else solved
ESCAPE_M = 1e-4                 # the fence's ESCAPE: back toward the box within this
# The floor's ESCAPE of an arm past the floor line (``guard``): a frame no lower than the highest point so far within
# FLOOR_ESCAPE_M (above the model IK's error, 0.2 mm / 2 mrad; the joints' TCP offset itself is taken out,
# ``lowest_at``), its TCP no further than SLIDE_M sideways in all while past the line.
FLOOR_ESCAPE_M = 5e-4
SLIDE_M = 0.005
TWIST_RADIUS_M = 0.055          # a turn's travel: angle x the finger tips' radius (the arm model's own when it has one)
STILL_M, STILL_RAD = 1e-4, 1e-3     # a frame at its start's TCP within these: the arm does not move (its gripper may)
FLOOR_LINKS = ("link2", "link3", "link4", "link5", "link6", "gripper_base", "link7", "link8")
FINGERS = ("link7", "link8")
GRIPPER_PARTS = FINGERS + ("gripper_base",)    # the parts a contact-guarded descent may lead with
PASS, CONTACT, REJECT = "pass", "contact", "reject"
FLOOR_FIELDS = ("frame", "frames", "at", "link", "lowest_m", "overshoot_m", "descent_m", "lift_m")


def verdict(kind=PASS, code=None, why=None, **floor):
    """A guard verdict: {verdict, code, why, frame, frames, at, link, lowest_m, overshoot_m, descent_m, lift_m} (the
    floor fields None unless a floor hit: ``at`` = path fraction of the frame, ``lowest_m`` = the model's lowest point
    above the table (negative: below), ``overshoot_m`` = below the floor line, ``descent_m`` = the contact-guarded leg,
    ``lift_m`` = a contact verdict whose arm starts past the floor line: straight up this far first)."""
    out = dict.fromkeys(FLOOR_FIELDS)
    return {"verdict": kind, "code": code, "why": why, **out, **floor}


class FenceGuard:
    """Check TCP workspace bounds and the swept height of the links and wrist camera."""

    def __init__(self, layout):
        self.robot = layout.robot
        self.model = layout.arm_model
        self.bases = layout.arm_bases
        self.floor_tol_m = DEFAULT_FLOOR_TOL_M
        self.contact_floor_tol_m = CONTACT_FLOOR_TOL_M
        self.table_z = layout.table_z
        self.x_bounds, self.y_bounds, self.z_bounds = layout.table_box()
        self.wrists = {side: layout.cameras.get(name) for name, side in geometry.WRIST_ARM.items()}
        self.floor_reach = {side: max(FLOOR_REACH_M, math.hypot(*cam["T"][3::4]) + cam["radius_m"])
                            if cam else FLOOR_REACH_M for side, cam in self.wrists.items()}
        self.twist_radius_m = self._finger_radius() or TWIST_RADIUS_M

    def _finger_radius(self):
        """How far the open fingers reach out from the gripper's axis (m: the farthest finger sphere centre from the
        TCP's z axis), the lever of a twist; None without an arm model or fingers."""
        q = [0.0] * len(self.model.limits)
        frames, to_tcp = self.model.frames(q, 1.0), inverse(self.model.tcp(q))
        out = None
        for link in FINGERS:
            spec, frame = self.model.links.get(link), frames.get(link)
            if spec is None or frame is None:
                continue
            t = mul(to_tcp, frame)
            for sx, sy, sz, _ in spec["spheres"]:
                out = max(out or 0.0, math.hypot(t[0] * sx + t[1] * sy + t[2] * sz + t[3],
                                                 t[4] * sx + t[5] * sy + t[6] * sz + t[7]))
        return out

    @classmethod
    def for_robot(cls, robot, arm_model=None):
        return cls(geometry.for_robot(robot, arm_model))

    def fence_bounds(self, until_contact=False):
        """World-frame ``((x_lo, x_hi), (y_lo, y_hi), (z_lo, z_hi))`` envelope in metres."""
        tol = self.contact_floor_tol_m if until_contact else self.floor_tol_m
        return (self.x_bounds, self.y_bounds, (max(self.z_bounds[0], self.table_z - tol), self.z_bounds[1]))

    def check_fence(self, side, tcp_base, start_tcp=None, until_contact=False):
        """Check TCP position in world frame against the workspace fence -> error string or None."""
        wx, wy, wz = geometry.transform_point(self.bases[side], tcp_base[:3])
        sx, sy, sz = (geometry.transform_point(self.bases[side], start_tcp[:3])
                      if start_tcp is not None else (None, None, None))
        bounds = self.fence_bounds(until_contact=until_contact)
        for axis, value, start, (lo, hi) in zip("xyz", (wx, wy, wz), (sx, sy, sz), bounds):
            if lo <= value <= hi:
                continue
            if start is not None and ((start < lo and start - ESCAPE_M <= value < lo)
                                      or (start > hi and hi < value <= start + ESCAPE_M)):
                continue
            return (f"workspace fence: {side} arm world {axis}={value:.3f} m outside "
                    f"[{lo:.3f}, {hi:.3f}] m")
        return None

    def joints_match_tcp(self, side, q, tcp_base, tol_m=MATCH_TOL_M):
        """True when ``q`` are valid in-limit arm joints whose model FK matches ``tcp_base[:3]`` within ``tol_m``."""
        if q is None or len(q) != len(self.model.limits):
            return False
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in q):
            return False
        if not all(lo - 0.2 <= v <= hi + 0.2 for v, (lo, hi) in zip(q, self.model.limits)):
            return False
        t = self.model.tcp(q)
        return math.dist((t[3], t[7], t[11]), tcp_base[:3]) <= tol_m

    def lowest_world_z(self, side, q, grip=1.0):
        """Lowest world z of the link spheres and the configured wrist enclosure."""
        min_z, worst = self.model.lowest_z(
            q, grip=grip, base_to_world=self.bases[side], links=FLOOR_LINKS, deflate=False
        )
        camera = self.wrists[side]
        if camera is not None:
            world_from_tcp = mul(self.bases[side], self.model.tcp(q))
            camera_z = mul(world_from_tcp, camera["T"])[11] - camera["radius_m"]
            if camera_z < min_z:
                min_z, worst = camera_z, f"cam_{side}_wrist"
        return min_z, worst

    def lowest_at(self, side, q, tcp_base, grip=1.0):
        """``lowest_world_z`` of joints ``q`` placed at the TCP pose ``tcp_base``: the height by which their model TCP
        misses it (a frame's joints are taken within MATCH_TOL_M, the IK's within 0.2 mm) taken out, so the frames of a
        move and its start, whatever joints they came from, compare to a fraction of a millimetre."""
        low, link = self.lowest_world_z(side, q, grip=grip)
        if math.isfinite(low):
            t, b = self.model.tcp(q), self.bases[side]
            low += b[8] * (tcp_base[0] - t[3]) + b[9] * (tcp_base[1] - t[7]) + b[10] * (tcp_base[2] - t[11])
        return low, link

    def near_floor(self, side, tcp_base):
        """The complete wrist enclosure contributes to the required clearance."""
        z = geometry.transform_point(self.bases[side], tcp_base[:3])[2]
        return z < self.table_z - self.floor_tol_m + self.floor_reach[side]

    def joints_for(self, side, tcp_base, *candidates, seeds=(), tol_m=MATCH_TOL_M):
        """Joints of ``side`` at ``tcp_base`` for the floor check: the first of ``candidates`` (joint lists the action
        expects there: predicted, station-simulated; None skipped) whose model FK puts the TCP within ``tol_m``
        (MATCH_TOL_M; a start: START_TOL_M) of it, else -- near the floor only -- the arm model's IK seeded with the
        candidates, then ``seeds`` (e.g. the frame before, the start: never taken as they are), then standard seeds
        for singular configurations. Return None when no solution fits."""
        given = [list(q) for q in candidates if q is not None]
        for q in given:
            if self.joints_match_tcp(side, q, tcp_base, tol_m):
                return q
        if not self.near_floor(side, tcp_base):
            return None
        tried = []
        for seed in given + [list(q) for q in seeds if q is not None] + self.standard_seeds(given + list(seeds)):
            if len(seed) != len(self.model.limits) or any(seed == t for t in tried):
                continue
            tried.append(seed)
            q, converged = self.model.solve(seed, tcp_base, iterations=100)
            if converged and self.joints_match_tcp(side, q, tcp_base):
                return q
        return None

    def standard_seeds(self, near=()):
        """IK seeds that do not depend on the move: zero, the joint ranges' middle, and the first of ``near`` (joint
        lists) with its wrist (J4, J6) centred or mirrored -- the solve then finds the wrist configuration that a
        small step from a limit-pinned one does not."""
        n = len(self.model.limits)
        mid = [(lo + hi) / 2 for lo, hi in self.model.limits]
        out = [[0.0] * n, mid]
        q = next((list(v) for v in near if v is not None and len(v) == n), None)
        if q is not None and n >= 6:
            out += [q[:3] + [0.0, q[4], 0.0] + q[6:], q[:3] + [-q[3], q[4], -q[5]] + q[6:],
                    q[:3] + [-q[3], -q[4], -q[5]] + q[6:]]
        return out

    @staticmethod
    def still(tcp, start_tcp):
        """True when the TCP pose ``tcp`` is ``start_tcp``'s (STILL_M / STILL_RAD): the arm does not move there."""
        if start_tcp is None or math.dist(tcp[:3], start_tcp[:3]) > STILL_M:
            return False
        dot = abs(sum(a * b for a, b in zip(tcp[3:], start_tcp[3:])))
        norm = math.sqrt(sum(a * a for a in tcp[3:]) * sum(b * b for b in start_tcp[3:])) or 1.0
        return 2.0 * math.acos(min(1.0, dot / norm)) <= STILL_RAD

    def guard(self, side, path, *, start_tcp=None, start_q=None, start_grip=None, until_contact=False, floor=True,
              fence=True, total=None):
        """FENCE and GRIPPER_FLOOR of one arm's move -> ``verdict`` (module docstring): the first reject, else the
        deepest contact (``at`` / ``frame``: where the floor line is first crossed), else pass.

        ``path``: per frame (TCP pose in the arm's base frame, its joints or None, gripper opening, True when the
        action commands this arm's gripper).  ``start_tcp`` / ``start_q`` / ``start_grip`` (None: unknown): where the
        move starts (ESCAPE; the floor's needs ``start_q``, joints at ``start_tcp`` -- the start's lowest point is taken
        at ``start_tcp`` -- without them every frame past the floor line is judged as if the arm started above the
        line: contact or reject, never the escape's pass).  ``until_contact``: the fence
        with its contact allowance, no floor check.  ``floor`` False: the fence only (the daemon, before its joint
        prediction); ``fence`` False: the floor only (frames already fenced).  ``total``: the move's frame count when
        ``path`` stops early (the daemon stops at a frame that cannot be checked)."""
        n, worst, start_low = total or len(path), None, None
        floor_z = self.table_z - self.floor_tol_m
        band_z = floor_z - self.contact_floor_tol_m
        start_xyz = list(start_tcp[:3]) if start_tcp is not None else None
        if start_xyz is None and start_q is not None:
            t = self.model.tcp(start_q)
            start_xyz = [t[3], t[7], t[11]]           # (unknown start pose: the start joints' own)
        if floor and not until_contact and start_q is not None and path:
            start_low = self.lowest_at(side, start_q, start_xyz, path[0][2] if start_grip is None else start_grip)[0]
        escaping, ref, travel = None, None, 0.0       # the ESCAPE (module docstring)
        prev = (start_xyz, None if start_tcp is None else start_tcp[3:7])

        def gripper_low(k):                           # the deepest point of the gripper frames from frame k on
            return min(self.lowest_at(side, q_g, tcp_g, grip_g)[0]
                       for tcp_g, q_g, grip_g, cmd in path[k - 1:] if cmd and q_g is not None)

        for k, (tcp, q, grip, gripper) in enumerate(path, 1):
            at = dict(frame=k, frames=n, at=round(k / n, 3))
            why = self.check_fence(side, tcp, start_tcp=start_tcp, until_contact=until_contact) if fence else None
            if why:
                return verdict(REJECT, "FENCE", why, **at)
            # the step's travel: sideways, plus a turn's sweep of the finger tips (a twist in place moves them too)
            step = math.inf if prev[0] is None else math.dist(tcp[:2], prev[0][:2]) + (
                0.0 if prev[1] is None else self.twist_radius_m * quat_angle(unit(prev[1]), unit(tcp[3:7])))
            prev = (tcp, tcp[3:7])
            if not floor or until_contact:
                continue
            if q is None:
                if not self.near_floor(side, tcp):
                    escaping = False                  # far above: a frame past the line later is a new descent
                    continue                          # no part of the arm reaches the floor line from that high
                return verdict(REJECT, "GRIPPER_FLOOR", (
                    f"gripper floor: cannot check the {side} arm at frame {k}/{n}: the arm model's IK finds no joints "
                    f"for its TCP within {self.floor_reach[side]:g} m of the table"), **at)
            low, link = self.lowest_at(side, q, tcp, grip)
            if low >= floor_z:
                escaping = False                      # out of it (or never in): past the line again = a new descent
                continue
            if escaping is None:                      # the first frame past the line, from the start: is it there?
                escaping, ref = start_low is not None and start_low < floor_z, start_low
            if escaping:
                travel += step
                if low >= ref - FLOOR_ESCAPE_M and travel <= SLIDE_M:
                    ref = max(ref, low)
                    continue                          # rising out of it, or staying put: never trapped
                escaping = False
            hit = dict(**at, link=link, lowest_m=round(low - self.table_z, 4), overshoot_m=round(floor_z - low, 4))
            where = (f"{side} arm {link} lowest world z={low:.4f} m below floor {floor_z:.4f} m "
                     f"(table z={self.table_z:.3f} m)")
            if gripper:
                clearance = math.ceil(1000 * (floor_z - gripper_low(k)))
                reason = f"gripper path exceeds floor limit by {clearance} mm"
            elif low < band_z:
                reason = f"outside the {1000 * self.contact_floor_tol_m:.0f} mm contact band"
            elif link not in GRIPPER_PARTS:
                reason = "wrist camera below floor" if link not in FLOOR_LINKS else f"arm link {link} below floor"
            else:
                if worst is None or hit["overshoot_m"] > worst["overshoot_m"]:
                    first = (worst or hit)["frame"]
                    worst = {**hit, "frame": first, "at": round(first / n, 3), "where": where}
                continue
            return verdict(REJECT, "GRIPPER_FLOOR", f"gripper floor: {where}: {reason}", **hit)
        if worst is None:
            return verdict()
        where = worst.pop("where")
        descent = round(worst["overshoot_m"] + HOVER_MARGIN_M, 4)
        lift = round(floor_z - start_low + HOVER_MARGIN_M, 4) if start_low is not None and start_low < floor_z \
            else None
        return verdict(CONTACT, "GRIPPER_FLOOR", f"gripper floor: {where}, within the contact band",
                       descent_m=descent, lift_m=lift, **worst)
