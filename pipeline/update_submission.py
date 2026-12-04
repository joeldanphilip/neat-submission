#!/usr/bin/env python3
"""Copy the read-out constants of a session (affine.json, written by gen_rtl.py) into submission.json.

Usage: update_submission.py <submission.json> <session> <affine.json>
"""
import argparse
import json

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("submission", help="the submission.json to update")
ap.add_argument("session", help="the session whose read-out constants are copied")
ap.add_argument("affine", help="the affine.json of the session")
a = ap.parse_args()
submission_path, session, affine_path = a.submission, a.session, a.affine
with open(submission_path) as f:
    submission = json.load(f)
with open(affine_path) as f:
    affine = json.load(f)["affine"]
submission.setdefault("sessions", {}).setdefault(session, {})["affine"] = affine
with open(submission_path, "w") as f:
    json.dump(submission, f, indent=1, ensure_ascii=False)
    f.write("\n")
print(f"{submission_path}: sessions.{session}.affine = {affine}")
