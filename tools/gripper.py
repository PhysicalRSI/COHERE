"""Set the absolute gripper opening while holding the commanded TCP pose.

An opening of 0 means closed and 1 means fully open. The action reports
the measured residual and whether the gripper stalled.
"""
import sys
from pathlib import Path

if __package__ in (None, ""):                       # run as a script: make the repo root importable
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tools import _common  # noqa: E402

SPEC = {"name": "gripper", "version": 1, "tier": "primitive", "origin": "seed", "moves_robot": True,
        "description": (
            "Set the opening of one gripper from 0 (closed) to 1 (open). The arm holds its commanded pose. "
            "The action reports a stall and measured residual when available."),
        "params": {"type": "object", "required": ["arm", "opening"], "additionalProperties": False, "properties": {
            "arm": _common.MOVE_PARAMS["arm"],
            "opening": {"type": "number", "minimum": 0, "maximum": 1,
                        "description": "target opening: 0 fully closed, 1 fully open"},
            **{k: v for k, v in _common.MOVE_PARAMS.items() if k not in ("arm", "reference")},
        }}}


def run(arm, *, opening=None, robot=None, duration_s=None, dry_run=False, wait=True, timeout_s=None):
    """Set ``arm``'s gripper to ``opening`` (0 closed .. 1 open). -> result dict (never raises)."""
    values = {}

    def prepare():
        values["opening"] = _common.number(opening, "opening")
        if not 0.0 <= values["opening"] <= 1.0:
            raise _common.SkillError(f"opening must be within 0 (closed) .. 1 (open) (got {values['opening']:g})")
        return dict(values)

    def achieved(before, after):
        return {"gripper": round(after, 4), "change": round(after - before, 4)}

    return _common.move_tcp(SPEC, arm, prepare, lambda ref: (values["opening"], None), achieved, frame=None,
                            field="gripper", robot=robot, duration_s=duration_s, reference="measured",
                            dry_run=dry_run, wait=wait, timeout_s=timeout_s)


def main(argv=None):
    parser = _common.move_parser(SPEC, __doc__, reference=False)
    parser.add_argument("--opening", type=float, required=True, metavar="V",
                        help=SPEC["params"]["properties"]["opening"]["description"])
    return _common.cli(SPEC, parser, lambda a: run(
        a.arm, opening=a.opening, robot=a.robot, duration_s=a.duration, dry_run=a.dry_run, wait=not a.no_wait,
        timeout_s=a.timeout), argv)


if __name__ == "__main__":
    sys.exit(main())
