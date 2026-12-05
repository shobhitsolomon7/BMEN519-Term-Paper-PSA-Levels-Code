#!/usr/bin/env python3
"""Puts the numbers and figures from a results folder into the paper. Standard library only.

    python fill_paper.py PAPER.docx results/ -o PAPER_filled.docx

What it does
  * every result placeholder in the paper, a yellow [–], is replaced by its value from
    results/paper_numbers.json and loses its highlight. Each placeholder sits inside a Word bookmark named
    t_<value name>_<n>, which is how the script knows which value goes where (older drafts that show «name»
    instead are filled as well). Run it on the paper as delivered, or on a copy edited in Word; bookmarks
    survive editing in Word but not a round trip through Google Docs
  * the grey placeholder pictures for Fig. 3 and Fig. 4 are replaced by results/fig3_levels_vs_baselines.png
    and results/fig4_stress_tests.png (same size, so the layout does not move)
  * the draft note at the start of Section V is removed
It then lists what it filled and anything it could not, so nothing is left unnoticed. Other yellow
highlights (text only the authors can supply) are left alone and listed at the end.

It refuses to use numbers that came from the mock decoder (run_all.py --adapter mock) unless you pass
--allow-mock, in which case the output file is marked MOCK. Never submit such a file.
"""
import argparse
import json
import os
import re
import sys
import zipfile
import html

TOKEN = re.compile(r"«([A-Za-z0-9_]+)»")


def unescape(t: str) -> str:
    return html.unescape(t)


def escape(t: str) -> str:
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

P_RE = re.compile(r"<w:p[ >].*?</w:p>", re.S)
R_RE = re.compile(r"<w:r[ >].*?</w:r>", re.S)
T_RE = re.compile(r"(<w:t(?: [^>]*)?>)(.*?)(</w:t>)", re.S)
HL_RE = re.compile(r"<w:highlight [^>]*/>")
FIG_RE = re.compile(r'descr="PSA-FIG:([A-Za-z0-9_.\-]+)"')
EMBED_RE = re.compile(r'r:embed="(rId\d+)"')
DRAW_RE = re.compile(r"<w:drawing>.*?</w:drawing>", re.S)
NOTE_MARK = "Draft note (removed by fill_paper.py)"
PLACEHOLDER = "[–]"
DB6_DONE = [("Ninapro DB2 and DB3 against", "Ninapro DB2, DB3 and DB6 against"),
            ("and DB6 will supply the day-to-day shift a worn decoder faces (not yet run)",
             "and DB6 supplied the day-to-day shift a worn decoder faces"),
            ("DB3 was test-only, as DB6 will be.", "DB3 and DB6 were test-only."),
            ("add the DB6 recordings to test H5, verify the grasp list", "verify the grasp list")]
BM_START = re.compile(r"<w:bookmarkStart\b[^>]*/>")
BM_NAME = re.compile(r'w:name="t_([A-Za-z0-9_]+)_(\d+)"')
BM_ID = re.compile(r'w:id="(\d+)"')


def fill_bookmarks(doc: str, values: dict, report: dict) -> str:
    """Replace the text inside every bookmark named t_<value name>_<n> by that value and drop its highlight.
    The bookmark itself is kept, so a filled paper can be filled again after a new run."""
    out, pos = [], 0
    for m in BM_START.finditer(doc):
        name, bid = BM_NAME.search(m.group(0)), BM_ID.search(m.group(0))
        if not (name and bid) or m.start() < pos:
            continue
        end = re.compile(r'<w:bookmarkEnd\b[^>]*w:id="%s"[^>]*/>' % bid.group(1)).search(doc, m.end())
        if not end or "</w:p>" in doc[m.end():end.start()]:
            continue
        key, inner = name.group(1), doc[m.end():end.start()]
        report["placeholders"] = report.get("placeholders", 0) + 1
        if key not in values:
            report["missing"].add(key)
            continue
        state = {"first": True}

        def put(t):
            v = escape(values[key]) if state["first"] else ""
            state["first"] = False
            return '<w:t xml:space="preserve">' + v + t.group(3)
        inner = T_RE.sub(put, inner)
        if state["first"]:                                 # the placeholder text was deleted by hand
            report["missing"].add(key)
            continue
        out += [doc[pos:m.end()], HL_RE.sub("", inner)]
        pos = end.start()
        report["filled"][key] = values[key]
    out.append(doc[pos:])
    return "".join(out)


def fill_paragraph(p_xml: str, values: dict, report: dict) -> str:
    """Replace tokens in one paragraph, even when Word has split a token across several runs."""
    runs = [(m.start(), m.end()) for m in R_RE.finditer(p_xml)]
    segs = []                                              # [text_start, text_end, run_index, text]
    for ri, (a, b) in enumerate(runs):
        for m in T_RE.finditer(p_xml, a, b):
            segs.append([m.start(2), m.end(2), ri, unescape(m.group(2))])
    if not segs:
        return p_xml
    full = "".join(s[3] for s in segs)
    found = list(TOKEN.finditer(full))
    if not found:
        return p_xml
    starts, pos = [], 0
    for s in segs:
        starts.append(pos)
        pos += len(s[3])
    orig = [s[3] for s in segs]
    touched = set()
    for m in reversed(found):
        key = m.group(1)
        if key not in values:
            report["missing"].add(key)
            continue
        report["filled"][key] = values[key]
        a, b = m.start(), m.end()
        covering = [i for i in range(len(segs)) if max(a, starts[i]) < min(b, starts[i] + len(orig[i]))]
        for i in reversed(covering):                       # tokens are handled last-first, so offsets stay valid
            lo, hi = max(a, starts[i]) - starts[i], min(b, starts[i] + len(orig[i])) - starts[i]
            cur = segs[i][3]
            segs[i][3] = cur[:lo] + (values[key] if i == covering[0] else "") + cur[hi:]
            touched.add(segs[i][2])
    out = p_xml
    for i in range(len(segs) - 1, -1, -1):                 # write texts back, last first
        if segs[i][3] != orig[i]:
            out = out[:segs[i][0]] + escape(segs[i][3]) + out[segs[i][1]:]
    # remove the highlight from every run that carried (part of) a filled token; run positions before the
    # first changed text are unchanged, so walk the runs again from the end
    new_runs = [(m.start(), m.end()) for m in R_RE.finditer(out)]
    if len(new_runs) == len(runs):
        for ri in sorted(touched, reverse=True):
            a, b = new_runs[ri]
            out = out[:a] + HL_RE.sub("", out[a:b]) + out[b:]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paper")
    ap.add_argument("results")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--allow-mock", action="store_true")
    args = ap.parse_args()
    with open(os.path.join(args.results, "paper_numbers.json"), encoding="utf-8") as f:
        N = json.load(f)
    mock = bool(N.get("mock"))
    if mock and not args.allow_mock:
        sys.exit("These numbers come from the MOCK decoder and are fake. Run run_all.py --adapter ninapro first.")
    values = {k: str(v) for k, v in N["tokens"].items()}
    out_path = args.out or re.sub(r"\.docx$", "", args.paper) + ("_MOCK_DO_NOT_SUBMIT" if mock else "_filled") + ".docx"
    report = dict(filled={}, missing=set())
    zin = zipfile.ZipFile(args.paper)
    doc = zin.read("word/document.xml").decode("utf-8")
    rels = zin.read("word/_rels/document.xml.rels").decode("utf-8")

    # 1) figures: placeholder pictures carry the file name of the real figure in their alt text
    swaps, fig_notes = {}, []
    for d in DRAW_RE.finditer(doc):
        m, e = FIG_RE.search(d.group(0)), EMBED_RE.search(d.group(0))
        if not (m and e):
            continue
        t = re.search(r'<Relationship [^>]*Id="%s"[^>]*/>' % e.group(1), rels)
        target = re.search(r'Target="([^"]+)"', t.group(0)).group(1) if t else None
        src = os.path.join(args.results, m.group(1))
        if target and os.path.exists(src):
            swaps["word/" + target.lstrip("/")] = src
            fig_notes.append(f"  {m.group(1)} -> inserted")
        else:
            fig_notes.append(f"  {m.group(1)} -> NOT inserted ({'file missing in results' if target else 'picture not found'})")
    if swaps:
        doc = doc.replace('descr="PSA-FIG:', 'descr="Figure generated by run_all.py: ')

    # 2) result placeholders (bookmarked [–]); older «name» tokens, paragraph by paragraph; 3) the draft note
    doc = fill_bookmarks(doc, values, report)
    # the interim paper said in four fixed places that DB6 had not been run; once it has, say so
    if "S_H5" in values and "had not been processed" not in values["S_H5"]:
        for old, new in DB6_DONE:
            if old in doc:
                doc = doc.replace(old, new)
                report["db6_text"] = report.get("db6_text", 0) + 1
    def per_paragraph(m):
        p = m.group(0)
        if NOTE_MARK in unescape(re.sub(r"<[^>]+>", "", p)):
            report["note_removed"] = True
            return ""
        return fill_paragraph(p, values, report)
    doc = P_RE.sub(per_paragraph, doc)

    left = sorted(set(TOKEN.findall(unescape(re.sub(r"<[^>]+>", "", doc)))) | report["missing"])
    other_hl = []
    for r in R_RE.finditer(doc):
        if HL_RE.search(r.group(0)):
            txt = unescape("".join(t.group(2) for t in T_RE.finditer(r.group(0)))).strip()
            if txt and not TOKEN.search(txt) and txt != PLACEHOLDER:
                other_hl.append(txt)

    zout = zipfile.ZipFile(out_path, "w", zipfile.ZIP_DEFLATED)
    for item in zin.infolist():
        if item.is_dir():
            continue
        if item.filename == "word/document.xml":
            zout.writestr(item, doc.encode("utf-8"))
        elif item.filename in swaps:
            with open(swaps[item.filename], "rb") as f:
                zout.writestr(item, f.read())
        else:
            zout.writestr(item, zin.read(item.filename))
    zout.close()

    print(f"{'*** MOCK NUMBERS: DO NOT SUBMIT ***  ' if mock else ''}wrote {out_path}")
    print(f"values filled: {len(report['filled'])} (placeholders found: {report.get('placeholders', 0)})")
    if not report["filled"]:
        print("NOTHING WAS FILLED. Use the paper file exactly as delivered (or a copy saved from Word): the "
              "placeholders are Word bookmarks, which Google Docs and some converters remove.")
    print("figures:\n" + ("\n".join(fig_notes) if fig_notes else "  none found"))
    if left:
        print(f"values NOT filled ({len(left)}), fill these by hand from results_text.md: " + ", ".join(left))
    if any(v == "n/a" for v in report["filled"].values()):
        na = sorted(k for k, v in report["filled"].items() if v == "n/a")
        print(f"values filled with 'n/a' because that part of the pipeline was not run ({len(na)}): " + ", ".join(na))
    if other_hl:
        print(f"highlighted text still to be written by the authors ({len(other_hl)} places):")
        for t in other_hl:
            print("  - " + (t if len(t) < 90 else t[:87] + "..."))
    if report.get("db6_text"):
        print(f"DB6 is now in the results: {report['db6_text']} sentence(s) that said it had not been run were updated.")
    for n in N.get("notes", []):
        print("CHECK BEFORE SUBMITTING: " + n)
    print("Open the file in Word and check the page count (limit: 8 pages before the references).")


if __name__ == "__main__":
    main()
