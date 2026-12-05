#!/usr/bin/env python3
"""One command for the whole job. No options are needed:

    python run_everything.py            (Command Prompt, in this folder)
    %run run_everything.py              (a Jupyter cell, notebook saved in this folder)
    or double-click RUN_ME.bat          (Windows)

It does, in order, and stops with a plain message if a step fails:
  1. installs any missing Python package (numpy, scipy, pandas, matplotlib)
  2. checks the code (unit tests, then the 65 scenario checks; no data needed)
  3. downloads the Ninapro recordings into ./ninapro  (DB2, DB3 and DB6; anything already there is skipped)
  4. runs the analysis on them                         -> ./results
  5. fills the paper: Team9_Paper_Final.docx if it is in this folder (-> Team9_Paper_Final_updated.docx),
     otherwise the BMEN519...Draft....docx file (-> Team9_filled.docx)

Running it again is safe: finished downloads and decoded recordings are reused, so it continues where it
stopped. Register at https://ninapro.hevs.ch before the first run (the course brief asks every member to).

Options, all optional:
  --db DB2 DB3          download only some databases (default: all three, DB2 DB3 DB6)
  --zips FOLDER         use zip files you downloaded in the browser instead of downloading them here
  --skip-download       the recordings are already in ./ninapro
  --data FOLDER         keep the recordings somewhere else (for example on another drive)
"""
import argparse
import glob
import importlib.util
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable


def step(n, title):
    print(f"\n{'=' * 78}\nSTEP {n}: {title}\n{'=' * 78}", flush=True)


def _sha(path):
    import hashlib
    with open(path, "rb") as f:
        b = f.read()
    if not path.lower().endswith(".docx"):
        b = b.replace(b"\r\n", b"\n")              # the same file with Windows or Unix line ends is the same
    return hashlib.sha256(b).hexdigest()


def check_files(skip=False):
    """Is every code file the current version and in the right folder? A file uploaded through Jupyter lands in
    the folder that is open, so a new psa/report.py can end up beside run_all.py while the old one stays in psa/.
    A current copy found in the wrong place is moved to where it belongs; anything else stops the run."""
    import json
    import shutil
    mp = os.path.join(HERE, "MANIFEST.json")
    if skip or not os.path.exists(mp):
        print("file check skipped" + ("" if skip else " (MANIFEST.json not found)"))
        return
    with open(mp, encoding="utf-8") as f:
        man = json.load(f)
    fixed, bad = [], []
    for rel, h in man["files"].items():
        dst = os.path.join(HERE, *rel.split("/"))
        if os.path.exists(dst) and _sha(dst) == h:
            continue
        stray = os.path.join(HERE, os.path.basename(rel))
        if stray != dst and os.path.exists(stray) and _sha(stray) == h:
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(dst):
                old = os.path.join(HERE, "_old_files", *rel.split("/"))
                os.makedirs(os.path.dirname(old), exist_ok=True)
                shutil.move(dst, old)
            shutil.move(stray, dst)
            fixed.append(rel)
        else:
            bad.append(rel + ("  (missing)" if not os.path.exists(dst) else "  (not the current version)"))
    for rel in fixed:
        print(f"moved into place: {os.path.basename(rel)} -> {rel}")
    if bad:
        print(f"\nSTOPPED before running anything: these files do not match version {man.get('version')}:")
        for b in bad:
            print("   " + b)
        print("Upload install_update.py into this folder and run it (%run install_update.py): it puts every file "
              "in the right place. Files inside psa/ and tests/ must be uploaded INTO those folders, not beside "
              "run_all.py. If you changed a file on purpose, run with --skip-check.")
        sys.exit(1)
    print(f"all {len(man['files'])} code files are version {man.get('version')} and in the right place")


def run(args, check=True):
    """Run one of the project's scripts with the same Python; return its exit code."""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen([PY, "-X", "utf8"] + args, cwd=HERE, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1)
    tail = []
    for line in proc.stdout:                 # shown here, so it also appears inside a Jupyter notebook
        try:
            print(line, end="", flush=True)
        except UnicodeEncodeError:
            print(line.encode("ascii", "replace").decode(), end="", flush=True)
        tail.append(line)
        tail = tail[-60:]
    code = proc.wait()
    if check and code != 0:
        err = os.path.join(HERE, "last_error.txt")
        with open(err, "w", encoding="utf-8") as f:
            f.write("command: " + " ".join(args) + "\n\n" + "".join(tail))
        print(f"\nSTOPPED: the command above failed (exit code {code}). Its last lines are shown above and saved "
              f"in last_error.txt: send that file over. Nothing after this step was run.")
        sys.exit(code)
    return code


def count(data, db):
    return len(glob.glob(os.path.join(data, db, "**", "S*.mat"), recursive=True))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default=os.path.join(HERE, "ninapro"))
    ap.add_argument("--db", nargs="+", default=["DB2", "DB3", "DB6"], choices=["DB2", "DB3", "DB6"])
    ap.add_argument("--zips", default=None)
    ap.add_argument("--skip-download", action="store_true")
    ap.add_argument("--skip-check", action="store_true", help="do not compare the code files with MANIFEST.json")
    ap.add_argument("--base-url", default=None, help=argparse.SUPPRESS)
    args, _ = ap.parse_known_args()          # tolerate the extra arguments Jupyter passes
    if sys.version_info < (3, 10):
        sys.exit(f"Python 3.10 or newer is needed; this is {sys.version.split()[0]}. Install it from python.org.")

    step(1, "Python packages")
    missing = [p for p in ("numpy", "scipy", "pandas", "matplotlib", "pytest") if importlib.util.find_spec(p) is None]
    if missing:
        print("installing: " + ", ".join(missing))
        run(["-m", "pip", "install", "--quiet"] + missing)
    print("all packages are present")

    check_files(args.skip_check)

    step(2, "Checking the code (no data needed)")
    stray = [n for n in os.listdir(HERE) if n.startswith("test_") and n.endswith(".py")]
    if stray:
        print("note: ignoring test files that sit outside the tests folder (old copies): " + ", ".join(stray))
    run(["-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", HERE, os.path.join(HERE, "tests")])
    run(["-m", "psa.scenarios"])

    step(3, "Ninapro recordings")
    if args.skip_download:
        print("download skipped (--skip-download)")
    else:
        cmd = ["download_ninapro.py", "--data", args.data, "--db"] + args.db
        if args.zips:
            cmd += ["--zips", args.zips]
        if args.base_url:
            cmd += ["--base-url", args.base_url]
        if run(cmd, check=False) != 0:
            print("\nSome files could not be downloaded (see the list above).")
    n = {db: count(args.data, db) for db in ("DB2", "DB3", "DB6")}
    print(f"recordings found: DB2 {n['DB2']} of 40, DB3 {n['DB3']} of 11, DB6 {n['DB6']} of 100")
    if n["DB2"] < 8:
        sys.exit("STOPPED: fewer than 8 DB2 recordings, which is too few to split into development and held-out "
                 "participants. Run this again to continue the download, or download the DB2 zips in your "
                 "browser and run:  python run_everything.py --zips FOLDER_WITH_THE_ZIPS")
    if n["DB2"] < 40:
        print("NOTE: DB2 is incomplete. The run uses what is there and tells you which numbers in the paper to "
              "edit; run this again later to fetch the rest.")

    step(4, "Analysis on the recordings (tens of minutes the first time)")
    out = os.path.join(HERE, "results")
    run(["run_all.py", "--adapter", "ninapro", "--data", args.data, "--out", out])

    step(5, "Filling the paper")
    # the submitted paper, if it is here: the team's own file name first, then the name it was delivered under
    mine = [p for pat in ("Levels of Shared Autonomy*.docx", "Team9_Paper_Final.docx")
            for p in sorted(glob.glob(os.path.join(HERE, pat)))
            if not os.path.basename(p).startswith("~$") and "_updated" not in os.path.basename(p)]
    mine.sort(key=lambda p: "TEMPLATE" not in os.path.basename(p).upper())      # the template first, if present
    final = mine[0] if mine else None
    papers = [final] if final else [p for p in glob.glob(os.path.join(HERE, "BMEN519*Draft*.docx"))
              if "filled" not in os.path.basename(p).lower() and not os.path.basename(p).startswith("~$")]
    if not papers:
        print("No paper file found in this folder. Put BMEN519_Team9_Paper_Draft9.docx next to this script and "
              "run:\n  python fill_paper.py BMEN519_Team9_Paper_Draft9.docx results -o Team9_filled.docx")
    else:
        paper = max(papers, key=os.path.getmtime)
        filled = os.path.join(HERE, "Team9_Paper_Final_updated.docx" if paper == final else "Team9_filled.docx")
        print(f"paper: {os.path.basename(paper)}")
        if run(["fill_paper.py", paper, out, "-o", filled], check=False) != 0:
            print(f"The paper was not filled. If {os.path.basename(filled)} is open in Word, close it and run this again.")
        else:
            print(f"\nDONE. Open {os.path.basename(filled)} in Word, write any remaining yellow text, check that Section "
                  f"VII ends on page 8, and save as PDF.\nRead results{os.sep}results_text.md first: any line "
                  f"under CHECK BEFORE SUBMITTING needs your attention.")


if __name__ == "__main__":
    main()
