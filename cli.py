"""CLI: python cli.py "when do we escalate an SLA breach?" """
import json
import sys

from rag import OpsAssistant


def main(argv):
    if len(argv) < 2:
        print('Usage: python cli.py "your operations question"')
        return 2
    result = OpsAssistant().answer(" ".join(argv[1:]))
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "answered" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
