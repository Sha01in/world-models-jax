"""Parallel on-policy rollout collector delegating to ``test_agent.py``.

Delegating keeps sidecar-aware VAE/RNN loading, linear/MLP controller support,
memory state modes (``h`` vs ``hc``), canonical Doom actions, and 64x64
environment wrappers in one maintained code path.
"""

import argparse
from pathlib import Path
import subprocess
import sys

NUM_WORKERS = 12
NUM_EPISODES = 2000


def build_command(args):
    root = Path(__file__).resolve().parents[2]
    cmd = [
        sys.executable,
        str(root / "test_agent.py"),
        "--env",
        args.env,
        "--episodes",
        str(args.episodes),
        "--workers",
        str(args.workers),
        "--save_data",
        "--no_video",
    ]
    if args.checkpoint_dir:
        cmd.extend(["--checkpoint_dir", args.checkpoint_dir])
    if args.controller:
        cmd.extend(["--controller", args.controller])
    if args.data_dir:
        cmd.extend(["--data_dir", args.data_dir])
    if args.seed is not None:
        cmd.extend(["--seed", str(args.seed)])
    return cmd


def main():
    parser = argparse.ArgumentParser(description="Parallel Data Collection (On-Policy)")
    parser.add_argument(
        "--env", type=str, default="CarRacing-v3", help="Environment name"
    )
    parser.add_argument(
        "--episodes", type=int, default=NUM_EPISODES, help="Number of episodes"
    )
    parser.add_argument(
        "--workers", type=int, default=NUM_WORKERS, help="Number of workers"
    )
    parser.add_argument(
        "--checkpoint_dir", default=None, help="Experiment model directory"
    )
    parser.add_argument("--controller", default=None, help="Controller checkpoint path")
    parser.add_argument(
        "--data_dir", default=None, help="Output directory for on-policy rollouts"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Base seed for rollout collection"
    )
    args = parser.parse_args()

    cmd = build_command(args)
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
