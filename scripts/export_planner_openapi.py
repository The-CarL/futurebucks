"""Export the planner's public API types for the TypeScript build."""

import argparse
import json
from pathlib import Path

from futurebucks.planner_api import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    schema = create_app().openapi()
    args.destination.write_text(json.dumps(schema, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
