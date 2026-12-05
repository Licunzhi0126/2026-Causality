"""Render published Full Optimal metrics without importing training dependencies."""

import argparse
from pathlib import Path

from .visualization.registry import renderers


def render(results_root, profile):
    registry = renderers()
    if profile not in registry:
        raise ValueError(f"Unknown visualization profile: {profile}")
    output = results_root / "figures" / profile
    return registry[profile](results_root / "results" / "metrics.csv", output)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--results-root", type=Path, required=True)
    parser.add_argument("--visualization", choices=tuple(renderers()), default="default")
    args = parser.parse_args(argv)
    try:
        for path in render(args.results_root, args.visualization):
            print(path)
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
