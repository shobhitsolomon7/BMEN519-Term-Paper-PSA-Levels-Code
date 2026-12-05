#!/usr/bin/env python3
"""Downloads the Ninapro recordings this project reads and keeps only the files it needs. Standard library only.

    python download_ninapro.py --data ninapro                 # DB2, DB3 and DB6 (large: leave it running)
    python download_ninapro.py --data ninapro --db DB2 DB3    # first run without the five-day DB6 recordings
    python download_ninapro.py --data ninapro --zips Downloads  # use zip files you fetched in the browser

Register at https://ninapro.hevs.ch first (the course brief asks every team member to) and cite the dataset
papers. The links are the ones listed on the Ninapro pages for DB2, DB3 and DB6 (read on 18 Nov 2026).

NOT TESTED AGAINST THE REAL SERVER: this script was written without internet access. The unzip-and-keep part is
tested; the download part is tested only against a local copy. If the server refuses a download, the script
names the file: fetch that zip in your browser, put it in a folder, and run again with --zips FOLDER.

Each zip is deleted once its files are extracted, so the disk never holds more than one zip. A second run
skips everything that is already there.
"""
import argparse
import os
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile

BASE = "https://ninapro.hevs.ch/files"
SETS = {   # database: (zip names with their URL folder, pattern of the .mat files to keep)
    "DB2": ([("DB2_Preproc", f"DB2_s{n}.zip") for n in range(1, 41)], r"^S\d+_E2_A1\.mat$"),
    "DB3": ([("db3_Preproc", f"s{n}_0.zip") for n in range(1, 12)], r"^S\d+_E2_A1\.mat$"),
    "DB6": ([("DB6_Preproc", f"DB6_s{n}_{part}.zip") for n in range(1, 11) for part in "ab"], r"^S\d+_D\d_T\d\.mat$"),
}


def fetch(url, dest, tries=3):
    """Stream one file to disk with a progress line. Returns None on success, else a reason."""
    for attempt in range(1, tries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (course project download)"})
            with urllib.request.urlopen(req, timeout=60) as r, open(dest + ".part", "wb") as f:
                total, got, t0 = int(r.headers.get("Content-Length") or 0), 0, time.time()
                while True:
                    chunk = r.read(1 << 20)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    rate = got / max(time.time() - t0, 1e-6) / 1e6
                    done = f"{100 * got / total:5.1f}%" if total else f"{got / 1e6:8.0f} MB"
                    print(f"\r    {done} of {total / 1e6:.0f} MB at {rate:.1f} MB/s   ", end="", flush=True)
            print()
            if not zipfile.is_zipfile(dest + ".part"):
                os.remove(dest + ".part")
                return "the server did not send a zip file (it may want you to log in)"
            os.replace(dest + ".part", dest)
            return None
        except urllib.error.HTTPError as e:
            if e.code in (401, 403, 404):
                return f"the server answered {e.code}"
            reason = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError, TimeoutError) as e:
            reason = str(e)
        print(f"\n    attempt {attempt} failed ({reason})" + ("; trying again" if attempt < tries else ""))
        time.sleep(5 * attempt)
    return reason


def extract(zip_path, pattern, out_dir):
    """Copy the wanted .mat files out of a zip (whatever folder they sit in). Returns their names."""
    names = []
    with zipfile.ZipFile(zip_path) as z:
        for m in z.infolist():
            base = os.path.basename(m.filename)
            if m.is_dir() or not re.match(pattern, base):
                continue
            with z.open(m) as src, open(os.path.join(out_dir, base + ".part"), "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(os.path.join(out_dir, base + ".part"), os.path.join(out_dir, base))
            names.append(base)
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="folder to fill; pass the same folder to run_all.py --data")
    ap.add_argument("--db", nargs="+", default=["DB2", "DB3", "DB6"], choices=sorted(SETS))
    ap.add_argument("--zips", default=None, help="folder with zip files you already downloaded in the browser")
    ap.add_argument("--base-url", default=BASE, help=argparse.SUPPRESS)
    args = ap.parse_args()
    failed = []
    for db in args.db:
        zips, pattern = SETS[db]
        out_dir = os.path.join(args.data, db)
        os.makedirs(out_dir, exist_ok=True)
        for i, (folder, name) in enumerate(zips, 1):
            done = os.path.join(out_dir, "." + name + ".done")
            if os.path.exists(done):
                continue
            print(f"[{db} {i}/{len(zips)}] {name}")
            local = os.path.join(args.zips, name) if args.zips else None
            mine = not (local and os.path.exists(local))
            if mine:
                local = os.path.join(out_dir, name)
                why = fetch(f"{args.base_url}/{folder}/{name}", local)
                if why:
                    print(f"    NOT downloaded: {why}.")
                    failed.append(f"{args.base_url}/{folder}/{name}")
                    continue
            try:
                kept = extract(local, pattern, out_dir)
            except zipfile.BadZipFile:
                print("    NOT a readable zip file; delete it and download it again.")
                failed.append(f"{args.base_url}/{folder}/{name}")
                continue
            if mine:
                os.remove(local)
            if not kept:
                print(f"    WARNING: no file matching {pattern} inside; nothing kept.")
            else:
                print(f"    kept {len(kept)} file(s): {', '.join(sorted(kept)[:4])}{' ...' if len(kept) > 4 else ''}")
                open(done, "w").close()
    n = {db: len([f for f in os.listdir(os.path.join(args.data, db)) if f.endswith(".mat")]) for db in args.db}
    print("recordings now in the data folder: " + ", ".join(f"{db} {n[db]}" for db in args.db)
          + "   (complete: DB2 40, DB3 11, DB6 100)")
    if failed:
        print(f"\n{len(failed)} zip file(s) could not be fetched. Log in at https://ninapro.hevs.ch, download these in "
              f"your browser into one folder, then run this script again with --zips THAT_FOLDER:")
        for u in failed:
            print("  " + u)
        sys.exit(1)
    print(f"next: python run_all.py --adapter ninapro --data {args.data}")


if __name__ == "__main__":
    main()
