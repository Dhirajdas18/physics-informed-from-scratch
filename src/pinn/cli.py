"""pinn report <topic>: rebuild a topic's numbers and charts."""

import argparse
import json

from pinn import report


def main() -> None:
    parser = argparse.ArgumentParser(prog="pinn")
    sub = parser.add_subparsers(dest="cmd", required=True)
    rep = sub.add_parser("report", help="rebuild a topic's numbers and charts")
    rep.add_argument("topic", type=int, choices=[1, 2, 3, 4, 5, 6, 7])
    args = parser.parse_args()
    out = getattr(report, f"t{args.topic}")()
    if "summary" in out:
        print(json.dumps(out["summary"], indent=2))
    print(f"wrote {report.DATA / f't{args.topic}.json'}")
