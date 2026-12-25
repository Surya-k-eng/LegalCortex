"""verify.py -- check every AI-suggested label against its source text, one pair at a time.

  python -m src.rerank.verify            # goes through pairs that are not yet human_verified
  keys:  y = label is right   f = flip the label   d = drop this pair   q = save and quit

The assignment allows AI-suggested labels but every one must be verified against the source.  Each pair is
shown with its question and the passage text (the file is saved after every answer, so you can stop anytime).
"""
from __future__ import annotations

import json
import textwrap

from .train import PAIRS


def main(path=PAIRS) -> None:
    rows = [json.loads(l) for l in open(path, encoding="utf8") if l.strip()]
    todo = [r for r in rows if not r.get("human_verified")]
    print(f"{len(todo)} of {len(rows)} pairs still to verify")
    for n, r in enumerate(todo, 1):
        print("\n" + "=" * 100)
        print(f"[{n}/{len(todo)}] {r['question_id']} ({r['role']})  case: {r['title']}")
        print("QUESTION:", r["question"])
        print(f"AI label: {'RELEVANT' if r['label'] else 'NOT relevant'}   -- AI reason: {r['reason']}")
        print("-" * 100); print(textwrap.fill(r["text"], 110)); print("-" * 100)
        while True:
            k = input("y / f / d / q > ").strip().lower()
            if k in ("y", "f", "d", "q"):
                break
        if k == "q":
            break
        if k == "d":
            r["_drop"] = True
        else:
            if k == "f":
                r["label"] = 1 - r["label"]; r["label_changed_by_human"] = True
            r["human_verified"] = True
        with open(path, "w", encoding="utf8") as f:
            for x in rows:
                if not x.get("_drop"):
                    f.write(json.dumps(x, ensure_ascii=False) + "\n")
    rows = [x for x in rows if not x.get("_drop")]
    print(f"\nverified {sum(bool(x.get('human_verified')) for x in rows)} / {len(rows)}")


if __name__ == "__main__":
    main()
