"""Create and run COHERE experiments, manage shared libraries and inspect results."""
import argparse
import asyncio
import contextlib
from pathlib import Path
import sys

BACKENDS = ("claude", "codex")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m coevolve")
    sub = parser.add_subparsers(dest="cmd", required=True)
    new = sub.add_parser("new", help="create runs/run<N>-<YYYYMMDD>-<HHMM>[-<note>] from the seed (or another run)")
    new.add_argument("note", nargs="*", help="optional note (letters, digits, _ and -; spaces become -)")
    new.add_argument("--from", dest="src", help="copy this run's current skills/ tools/ (full name or runN)")
    run = sub.add_parser("run", help="run episodes of an experiment on a robot with a live session daemon")
    run.add_argument("--robot", required=True, help="robot ID with a live session")
    run.add_argument("--episodes", type=int, default=1, help="episodes to run (default 1, 0 for no limit)")
    run.add_argument("--yes", action="store_true", help="do not wait for Enter before each episode")
    stats = sub.add_parser("stats", help="per-episode phase statuses and library reverts")
    protect = sub.add_parser("protect", help="list, register or release operator deletions in an experiment")
    protect.add_argument("--exp", required=True, help="runN or fleetN")
    action = protect.add_mutually_exclusive_group()
    action.add_argument("--commit", help="operator commit on the shared branch to protect")
    action.add_argument("--release", help="release a protection by its original commit ID or unique prefix")
    protect.add_argument("--instruction", help="what future writers and reviewers must preserve")
    protect.add_argument("--pattern", action="append", default=[], help="also block this regex in added text (repeatable)")
    which = run.add_mutually_exclusive_group(required=True)
    which.add_argument("--exp", help="experiment name under runs/ or runN")
    which.add_argument("--root", help="robot worktree supplied by the Fleet launcher")
    stats.add_argument("--exp", required=True, help="experiment name under runs/ or runN")
    profile = sub.add_parser("profile", help="where S1's time went per episode: model time vs arm motion")
    profile.add_argument("--exp", required=True, help="experiment or fleet: its full name under runs/ or runN / fleetN")
    profile.add_argument("--robot", help="only this robot's episodes")
    profile.add_argument("--episode", help="only episodes whose name starts with this")
    profile.add_argument("--phase", default="build,solve,judge", help="comma-separated robot phases (default all)")
    fleet = sub.add_parser("fleet", help="fleet experiments: robots evolving in parallel, sharing skills and tools/")
    fleet_sub = fleet.add_subparsers(dest="fleet_cmd", required=True)
    fleet_new = fleet_sub.add_parser("new", help="create runs/fleet<N>-<YYYYMMDD>-<HHMM>[-<note>] + a worktree per robot")
    fleet_new.add_argument("note", nargs="*", help="optional note (as for new)")
    fleet_new.add_argument("--from", dest="src", help="copy the shared skills/ tools/ of this run or fleet")
    fleet_run = fleet_sub.add_parser("run", help="one detached orchestrator process per robot")
    fleet_stats = fleet_sub.add_parser("stats", help="per-robot episode stats")
    fleet_new.add_argument("--robots", required=True, help="comma-separated robot IDs")
    fleet_run.add_argument("--robots", help="comma-separated robot IDs (default: the whole fleet)")
    fleet_run.add_argument("--yes", action="store_true", help="do not ask before starting the processes")
    fleet_run.add_argument("--episodes", type=int, default=1, help="episodes per robot (default 1, 0 for no limit)")
    for p in (fleet_run, fleet_stats):
        p.add_argument("--exp", required=True, help="the fleet: its full name under runs/ or fleetN")
    for p in (run, fleet_run):
        p.add_argument("--tasks", required=True, help="JSON file mapping each robot ID to a list of task strings")
        p.add_argument("--system2", help="model of the A.s2 / B.s2 sessions (default from config)")
        p.add_argument("--system1", help="model of the S1 session (default from config)")
        p.add_argument("--config", help="config file (default coevolve/config.json)")
        p.add_argument("--backend", choices=BACKENDS, help="backend of A.s2, B.s2 and S1 only (default: config backends)")
        for flag, role in (("--a-backend", "A.s2"), ("--b-backend", "B.s2"), ("--s1-backend", "S1"),
                           ("--writer-backend", "writer"), ("--reviewer-backend", "reviewer")):
            side = role in ("writer", "reviewer")
            p.add_argument(flag, choices=BACKENDS + (("agy",) if side else ()),
                           help=f"{role}'s backend" + (" (agy too)" if side else " (overrides --backend)"))
        p.add_argument("--recommender-backend", choices=BACKENDS,
                       help="S1's skill recommender backend")
        p.add_argument("--codex-model", help="model of a Codex role whose own model (config models) Codex does not "
                                             "list (default: config codex.model; null = Codex's own default)")
    args = parser.parse_args(argv)
    if getattr(args, "episodes", 0) < 0:
        parser.error("--episodes must be nonnegative")
    if getattr(args, "tasks", None) and not Path(args.tasks).is_file():
        parser.error(f"no task list {args.tasks}")

    from . import library
    if args.cmd == "protect":
        if (args.commit is None) != (args.instruction is None) or (args.pattern and args.commit is None):
            parser.error("supply --commit and --instruction together, optionally with --pattern")
        try:
            asyncio.run(_protect(library.experiment(args.exp), args))
        except (OSError, RuntimeError, ValueError) as error:
            parser.error(str(error))
        return 0
    if args.cmd == "new":
        print(f"created {library.new_experiment(' '.join(args.note), args.src).name}")
        return 0
    if args.cmd == "fleet":
        from . import fleet
        if args.fleet_cmd == "new":
            print(f"created {fleet.new(' '.join(args.note), args.robots.split(','), args.src).name}")
            return 0
        root = library.experiment(args.exp)
        if not library.subdirs(root / "robots"):
            raise SystemExit(f"{root.name} is not a fleet")
        if args.fleet_cmd == "stats":
            print(fleet.stats(root))
            return 0
        available = fleet.robots(root)
        names = available if args.robots is None else args.robots.split(",")
        unknown = sorted(set(names) - set(available))
        if unknown:
            parser.error(f"not in {root.name}: {', '.join(map(repr, unknown))}")
        from . import orchestrator
        orchestrator.run_config(args)
        fleet.launch(root, names, tasks=Path(args.tasks).resolve(), yes=args.yes,
                     extra=fleet.forward(args))
        return 0
    if args.cmd == "profile":
        from . import profile as profile_module
        print(profile_module.report(args.exp, args.robot, args.episode, tuple(args.phase.split(","))))
        return 0
    if args.cmd == "run" and args.root:
        root = Path(args.root).resolve()
        if not library.fleet_of(root) or not (root / ".git").is_file():
            parser.error("--root must identify a Fleet worker's Git worktree")
    else:
        root = library.experiment(args.exp)
    if (root / "robots").is_dir():
        raise SystemExit(f"{root.name} is a fleet: python -m coevolve fleet run|stats --exp {root.name}")
    if args.cmd == "stats":
        print(library.stats(root))
        return 0
    from . import fleet, orchestrator
    config = orchestrator.run_config(args)
    robot = args.robot
    orch = orchestrator.Orchestrator(config, root, robot=robot, episodes=args.episodes, yes=args.yes,
                                     tasks=orchestrator.read_tasks(args.tasks, robot))
    try:
        asyncio.run(orch.run())
    except fleet.MergeError as error:
        raise SystemExit(f"Fleet synchronization failed in {root}. Local commits retained. {error}") from None
    except KeyboardInterrupt:
        orch.cancel_motion()
        print("\ninterrupted: queued motion cancelled; the session stays open (python3 -m robot finish)")
        return 130
    return 0


async def _protect(root, args):
    from . import decisions, fleet
    async with fleet.lock(root) if (root / "robots").is_dir() else contextlib.nullcontext():
        if args.commit is not None:
            decisions.register(root, args.commit, args.instruction, args.pattern)
        elif args.release is not None:
            decisions.release(root, args.release)
        rules = decisions.load(root)
    print("\n".join(f"{r['rev']}  {r['instruction']}" for r in rules) or "No protected deletions.")


if __name__ == "__main__":
    sys.exit(main())
