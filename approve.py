"""Approve knowledge documents: the human sign-off step. Only approved documents are searchable.

The brain only uses a document whose exact content (sha256 fingerprint) is in approvals.json.
A new document, or any edit to an approved one, waits here until a human approves it.

  .venv/bin/python approve.py                                    # status of every document
  .venv/bin/python approve.py home-loans.md --by "Lending lead"  # review, then approve
  .venv/bin/python approve.py home-loans.md --revoke --by "Lending lead"

In production the register lives somewhere authors CAN'T write (an approval workflow, or a git
repo where changes need a reviewer's sign-off), and "--by" comes from the approver's login, not a
typed name. Separation of duties: whoever writes a document must not be able to approve it.
"""

import argparse
import json
import sys
import time

import brain
import loop


def _approved_current() -> dict[str, dict]:
    """Approved, unchanged, current documents: file name -> metadata."""
    out = {}
    for name, entry in brain.read_register().items():
        path = brain.KNOWLEDGE / name
        if path.exists() and brain.doc_hash(text := path.read_text()) == entry["sha256"]:
            meta, _ = brain._parse(text)
            if meta.get("status") == "current":
                out[name] = meta
    return out


def status() -> None:
    register = brain.read_register()
    for path in sorted(brain.KNOWLEDGE.glob("*.md")):
        text, entry = path.read_text(), register.get(path.name)
        try:
            meta, body = brain._parse(text)
            problems = brain._problems(meta, body)
        except ValueError as e:
            meta, problems = {}, [str(e)]
        if problems:
            mark = f"❌ fails checks: {'; '.join(problems)}"
        elif entry and entry["sha256"] == brain.doc_hash(text):
            mark = f"✅ approved by {entry['approved_by']} on {entry['approved_at']}"
        elif entry:
            mark = "⏳ EDITED since approval: needs re-approval"
        else:
            mark = "⏳ not approved yet"
        print(f"{path.name:24} {meta.get('title', '?')} v{meta.get('version', '?')} "
              f"({meta.get('status', '?')})\n{'':24} {mark}")
    for name in register.keys() - {p.name for p in brain.KNOWLEDGE.glob('*.md')}:
        print(f"{name:24} ⚠ approved but the file is missing")


def approve(name: str, by: str, yes: bool) -> int:
    path = brain.KNOWLEDGE / name
    if name != path.name or not path.exists():
        print(f"No document {name!r} in the knowledge folder.")
        return 1
    text = path.read_text()
    try:
        meta, body = brain._parse(text)
    except ValueError as e:
        print(f"Refused: {e}")
        return 1
    if problems := brain._problems(meta, body):  # a human can't wave through a failing document
        print("Refused, the document fails the ingestion checks:\n  - " + "\n  - ".join(problems))
        return 1
    if meta["status"] == "current":
        for other, other_meta in _approved_current().items():
            if other != name and brain._base_title(other_meta["title"]) == brain._base_title(meta["title"]):
                print(f"Refused: {other} is already the approved current {other_meta['title']!r} "
                      f"(v{other_meta['version']}). Two current versions can't both be right.\n"
                      f"Set its status to 'superseded' and re-approve it first, or revoke it.")
                return 1

    # Show the human exactly what they're approving.
    print(f"File:    {name}\nTitle:   {meta['title']}  v{meta['version']}  ({meta['status']})\n"
          f"Owner:   {meta['owner']}     Visible to: {meta['access']} and above\n" + "-" * 60)
    for heading, section in brain._sections(body):
        print(f"## {heading}\n{section}\n")
    print("-" * 60)
    if not yes and input(f"Approve this as {by!r}? Type 'yes': ").strip().lower() != "yes":
        print("Not approved.")
        return 1

    register = brain.read_register()
    register[name] = {"sha256": brain.doc_hash(text), "title": meta["title"], "version": meta["version"],
                      "approved_by": by, "approved_at": time.strftime("%Y-%m-%d %H:%M")}
    brain.REGISTER.write_text(json.dumps(register, indent=2, sort_keys=True) + "\n")
    loop.audit("human", "document_approved", file=name, sha256=register[name]["sha256"], by=by)
    print(f"✅ Approved {name}. Running agents pick it up on their next search.")
    return 0


def revoke(name: str, by: str) -> int:
    register = brain.read_register()
    if register.pop(name, None) is None:
        print(f"{name} isn't approved.")
        return 1
    brain.REGISTER.write_text(json.dumps(register, indent=2, sort_keys=True) + "\n")
    loop.audit("human", "document_revoked", file=name, by=by)
    print(f"Revoked {name}. It stops being searchable on the next search.")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("file", nargs="?", help="document in the knowledge folder")
    parser.add_argument("--by", help="who is approving (in production: from their login)")
    parser.add_argument("--revoke", action="store_true", help="remove the approval")
    parser.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    args = parser.parse_args()
    if not args.file:
        status()
        sys.exit(0)
    if not args.by:
        parser.error("--by is required: every approval must name who approved it")
    sys.exit(revoke(args.file, args.by) if args.revoke else approve(args.file, args.by, args.yes))
