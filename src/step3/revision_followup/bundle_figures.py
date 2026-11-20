"""Bundle only visually approved, unchanged PDFs into a research figure packet.

The packet PDF, its .json receipt and figure_packet_index.md go to --output
(default: IEEE_figure_review.pdf in a new outputs/runs/bundle_figures_<timestamp>/
folder); the archived campaign is only read.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import fitz

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from step3.revision_followup.common import CAMPAIGN_ROOT, file_hash, write_json
from core.paths import default_out_dir, out_path  # audit 2026-09-24, Phase 1.3


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, default=None,
                        help="packet PDF path (default: new outputs/runs/bundle_figures_<ts>/IEEE_figure_review.pdf)")
    args = parser.parse_args()
    output = args.output if args.output is not None else default_out_dir("bundle_figures") / "IEEE_figure_review.pdf"
    output = out_path(output.parent, output.name)
    merged = fitz.open()
    entries = []
    bookmarks = []
    seen = set()
    for qa_path in args.qa:
        raw = json.loads(qa_path.read_text(encoding="utf-8"))
        pdfs = raw if isinstance(raw, list) else raw["pdfs"]
        section = qa_path.parent.parent
        try:
            section_label = section.resolve().relative_to(CAMPAIGN_ROOT.resolve()).as_posix()
        except ValueError:
            section_label = "External model / " + section.name
        bookmarks.append([1, section_label, merged.page_count + 1])
        for item in pdfs:
            path = qa_path.parent / item["file"]
            if path.resolve() in seen:
                raise ValueError(f"Duplicate PDF: {path}")
            seen.add(path.resolve())
            if item.get("visual_review") != "passed":
                raise ValueError(f"PDF has not passed visual review: {path}")
            if item.get("reviewed_pdf_sha256") != file_hash(path):
                raise ValueError(f"PDF changed after visual review: {path}")
            source = fitz.open(path)
            start = merged.page_count + 1
            merged.insert_pdf(source)
            entries.append({"file": str(path.resolve()), "pages": [start, merged.page_count],
                "sha256": file_hash(path), "qa": str(qa_path.resolve())})
            bookmarks.append([2, path.stem, start])
            source.close()
    if not entries:
        raise ValueError("No approved PDF inputs")
    merged.set_metadata({"title": "Fidelity Knobs supplementary figures and tables",
        "subject": "Fixed IEEE double-column width; review with figure_packet_index.md and original captions",
        "author": "Fidelity Knobs revision campaign"})
    merged.set_toc(bookmarks)
    merged.save(output, garbage=4, deflate=True)
    merged.close()
    with fitz.open(output) as packet:
        assert all(abs(page.rect.width / 72 - 7.16) < .002 for page in packet)
        expected = sum(b-a+1 for a, b in [e["pages"] for e in entries])
        assert len(packet) == expected
    write_json(output.with_suffix(".json"), {"status": "pass", "pages": expected,
        "output_sha256": file_hash(output), "inputs": entries,
        "note": "Components were individually rendered and visually reviewed. Concatenation preserves their dimensions and content; captions remain with source artifacts."})
    text = ["# IEEE 图表审阅包索引", "", "各页保留 7.16 英寸实际宽度。该图包用于检查与选稿，正文不应把这些页面缩成单栏。完整 caption 和解释边界见每个来源目录。", "",
            "| 图包页码 | 来源 |", "|---|---|"]
    for entry in entries:
        first, last = entry["pages"]
        page_label = str(first) if first == last else f"{first}–{last}"
        text.append(f"| {page_label} | [{Path(entry['file']).name}](<{entry['file'].replace(chr(92), '/')}>) |")
    out_path(output.parent, "figure_packet_index.md").write_text("\n".join(text)+"\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "pages": expected, "source_pdfs": len(entries)}))


if __name__ == "__main__":
    main()
