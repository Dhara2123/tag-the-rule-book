"""Local runner: tag provisions from a JSONL file or a single text, printing one JSON reply per line."""
from __future__ import annotations

import argparse
import json
import sys

from .config import Settings
from .service import Service
from .tagger.offline import HeuristicLLM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", help="JSONL of provision requests")
    ap.add_argument("--text", help="single provision text")
    ap.add_argument("--heading", default="", help="heading path separated by ' > '")
    ap.add_argument("--offline", action="store_true", help="use the heuristic stand-in instead of the LiteLLM proxy")
    a = ap.parse_args()
    s = Settings()
    if a.offline:
        s.embed_model = ""
    svc = Service(s, HeuristicLLM() if a.offline else None)
    if a.text:
        rows = [{"provision_id": "cli-1", "text": a.text, "heading_path": a.heading, "doc_id": "cli"}]
    else:
        src = open(a.file) if a.file else sys.stdin
        rows = [json.loads(l) for l in src if l.strip()]
    for r in rows:
        reply, usage = svc.handle_with_usage(r)
        print(json.dumps(reply))
        print(f"[usage] {reply['provision_id']}: {json.dumps(usage.to_dict())}", file=sys.stderr)


if __name__ == "__main__":
    main()
