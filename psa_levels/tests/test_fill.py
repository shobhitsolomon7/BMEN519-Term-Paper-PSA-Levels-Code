"""Tests for fill_paper.py (token replacement inside Word XML). Run: python -m pytest -q"""
import json
import os
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fill_paper import fill_bookmarks, fill_paragraph  # noqa: E402

HL = '<w:rPr><w:highlight w:val="yellow"/></w:rPr>'


def _report():
    return dict(filled={}, missing=set())


def test_token_in_one_run_is_replaced_and_unhighlighted():
    p = f'<w:p><w:r><w:t xml:space="preserve">L2 was </w:t></w:r><w:r>{HL}<w:t>«d_L2_L0»</w:t></w:r><w:r><w:t>.</w:t></w:r></w:p>'
    out = fill_paragraph(p, {"d_L2_L0": "+0.031"}, _report())
    assert "+0.031" in out and "«" not in out and "highlight" not in out and "L2 was " in out


def test_token_split_across_runs_by_word():
    """Word can split a token into several runs when it marks spelling; the pieces must be rejoined."""
    p = (f'<w:p><w:r><w:t>p = </w:t></w:r><w:r>{HL}<w:t>«</w:t></w:r><w:proofErr w:type="spellStart"/>'
         f'<w:r>{HL}<w:t>p_H1</w:t></w:r><w:proofErr w:type="spellEnd"/><w:r>{HL}<w:t>»</w:t></w:r>'
         f'<w:r><w:t>)</w:t></w:r></w:p>')
    out = fill_paragraph(p, {"p_H1": "<0.001"}, _report())
    assert "&lt;0.001" in out and "«" not in out and "»" not in out and "p_H1" not in out and "highlight" not in out


def test_unknown_token_is_left_and_reported():
    rep = _report()
    p = f'<w:p><w:r>{HL}<w:t>«nope»</w:t></w:r></w:p>'
    assert fill_paragraph(p, {}, rep) == p and rep["missing"] == {"nope"}


def test_other_highlights_and_apostrophes_survive():
    p = (f'<w:p><w:r>{HL}<w:t>[Paste Dr. Park&apos;s comment]</w:t></w:r><w:r><w:t xml:space="preserve"> user&apos;s </w:t></w:r>'
         f'<w:r>{HL}<w:t>«n_obj»</w:t></w:r></w:p>')
    out = fill_paragraph(p, {"n_obj": "48"}, _report())
    assert out.count("highlight") == 1 and "Park&apos;s" in out and "user&apos;s" in out and ">48<" in out


def test_refuses_mock_numbers_without_flag(tmp_path):
    res = tmp_path / "results"
    res.mkdir()
    (res / "paper_numbers.json").write_text(json.dumps(dict(mock=True, tokens=dict(a="1"))), encoding="utf-8")
    doc = tmp_path / "p.docx"
    with zipfile.ZipFile(doc, "w") as z:
        z.writestr("word/document.xml", f'<w:document><w:body><w:p><w:r>{HL}<w:t>«a»</w:t></w:r></w:p></w:body></w:document>')
        z.writestr("word/_rels/document.xml.rels", "<Relationships/>")
    script = os.path.join(os.path.dirname(__file__), "..", "fill_paper.py")
    r = subprocess.run([sys.executable, script, str(doc), str(res)], capture_output=True, text=True)
    assert r.returncode != 0 and "MOCK" in (r.stderr + r.stdout)
    r = subprocess.run([sys.executable, script, str(doc), str(res), "--allow-mock"], capture_output=True, text=True)
    assert r.returncode == 0 and os.path.exists(str(doc).replace(".docx", "_MOCK_DO_NOT_SUBMIT.docx"))


def _bm(name, n, bid, text="[–]"):
    return (f'<w:bookmarkStart w:name="t_{name}_{n}" w:id="{bid}"/><w:r>{HL}<w:t xml:space="preserve">{text}</w:t></w:r>'
            f'<w:bookmarkEnd w:id="{bid}"/>')


def test_bookmarked_placeholder_is_filled_and_unhighlighted():
    doc = f'<w:p><w:r><w:t xml:space="preserve">L2 was </w:t></w:r>{_bm("d_L2_L0", 1, 7)}<w:r><w:t>.</w:t></w:r></w:p>'
    rep = _report()
    out = fill_bookmarks(doc, {"d_L2_L0": "+0.031"}, rep)
    assert ">+0.031<" in out and "[–]" not in out and "highlight" not in out and rep["filled"] == {"d_L2_L0": "+0.031"}
    assert 'w:name="t_d_L2_L0_1"' in out                    # the bookmark stays, so the paper can be refilled
    again = fill_bookmarks(out, {"d_L2_L0": "+0.040"}, _report())
    assert ">+0.040<" in again and "+0.031" not in again


def test_same_value_in_two_places_and_names_with_digits():
    doc = f'<w:p>{_bm("tu0", 1, 1)}{_bm("n_heldout", 1, 2)}</w:p><w:p>{_bm("n_heldout", 2, 3)}</w:p>'
    out = fill_bookmarks(doc, {"tu0": "0.41 [0.30, 0.52]", "n_heldout": "10"}, _report())
    assert out.count(">10<") == 2 and "0.41 [0.30, 0.52]" in out and "[–]" not in out


def test_placeholder_without_a_value_is_left_and_reported():
    doc = f'<w:p>{_bm("nope", 1, 4)}</w:p>'
    rep = _report()
    assert fill_bookmarks(doc, {}, rep) == doc and rep["missing"] == {"nope"}


def test_placeholder_split_by_word_and_special_characters():
    """Word may split the placeholder into runs; the value may contain <, & and spaces."""
    doc = (f'<w:p><w:bookmarkStart w:id="9" w:name="t_p_H1_1"/><w:r>{HL}<w:t>[</w:t></w:r><w:r>{HL}<w:t>–]</w:t></w:r>'
           f'<w:bookmarkEnd w:id="9"/></w:p>')
    out = fill_bookmarks(doc, {"p_H1": "< 0.001 & more"}, _report())
    assert "&lt; 0.001 &amp; more" in out and "–" not in out and "highlight" not in out and out.count("<w:r>") == 2
