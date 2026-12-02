"""Build the Objective-4 manuscript: number citations by first appearance, write the Vancouver reference list, and
convert to Word (pandoc). References come only from docs/literature/o4_references.json (Europe PMC records) and from
the verified Objective-3 reference file; nothing is typed by hand.

Usage: python scripts/build_manuscript.py  ->  docs/manuscript/O4_MANUSCRIPT.md and O4_Manuscript.docx
"""

import json
import re
import subprocess
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
MS = ROOT / "docs" / "manuscript"
O3_REFS = Path(yaml.safe_load((ROOT / "config/o4_protocol.yaml").read_text())["inputs"]["objective3"]["root"]) / (
    "docs/manuscript/references_o3.json"
)


def vancouver(r: dict) -> str:
    authors = [a.strip() for a in (r.get("authors") or "").rstrip(".").split(",") if a.strip()]
    au = ", ".join(authors[:6]) + (", et al" if len(authors) > 6 else "")
    vol = f"{r['year']};{r['volume']}" if r.get("volume") else f"{r['year']}"
    vol += f"({r['issue']})" if r.get("issue") and r.get("volume") else ""
    pages = f":{r['pages']}" if r.get("pages") else ""
    doi = f" https://doi.org/{r['doi']}" if r.get("doi") else ""
    return f"{au}. {r['title'].rstrip('.')}. {r['journal']}. {vol}{pages}.{doi}"


def reference_db() -> dict[str, str]:
    db = {k: vancouver(v) for k, v in json.loads((ROOT / "docs/literature/o4_references.json").read_text()).items()}
    for k, v in json.loads(O3_REFS.read_text()).items():
        db.setdefault(k, v["vancouver"])
    return db


def number_citations(text: str, db: dict[str, str]) -> tuple[str, list[str]]:
    order: list[str] = []

    def repl(m: re.Match) -> str:
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in db:
                raise KeyError(f"unknown reference key {k}")
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        return "[" + ", ".join(str(n) for n in sorted(nums)) + "]"

    return re.sub(r"\[(@[^\]]+)\]", repl, text), order


def main() -> None:
    src = (MS / "O4_MANUSCRIPT_SOURCE.md").read_text()
    for part in ("ABSTRACT", "RESULTS", "DISCUSSION", "CONCLUSIONS", "DECLARATIONS"):
        f = MS / "parts" / f"{part.lower()}.md"
        src = src.replace("{{" + part + "}}", f.read_text().strip() if f.exists() else f"[{part} missing]")
    db = reference_db()
    body, order = number_citations(src, db)
    dois = [re.search(r"doi\.org/(\S+)", db[k]).group(1).lower() for k in order if "doi.org/" in db[k]]
    if len(dois) != len(set(dois)):
        raise ValueError("the same paper is cited under two keys")
    refs = "\n".join(f"{i}. {db[k]}" for i, k in enumerate(order, 1))
    body = body.replace("{{REFERENCES}}", refs)
    (MS / "O4_MANUSCRIPT.md").write_text(body)
    (MS / "citation_order_o4.json").write_text(json.dumps(order, indent=1))
    subprocess.run(["pandoc", str(MS / "O4_MANUSCRIPT.md"), "-o", str(MS / "O4_Manuscript.docx")], check=True)
    print(f"{len(order)} references; wrote O4_MANUSCRIPT.md and O4_Manuscript.docx")


def section(text: str, start: str, end: str) -> str:
    i, j = text.index(start), text.index(end)
    return text[i:j].strip()


def thesis() -> None:
    """Thesis chapter: thesis-specific text plus the manuscript Methods, Results and Discussion (renumbered 7.3-7.5)."""
    ms = (MS / "O4_MANUSCRIPT_SOURCE.md").read_text()
    parts = {p: (MS / "parts" / f"{p}.md").read_text().strip() for p in ("results", "discussion")}
    methods = section(ms, "# 2 Methods", "# 3 Results").replace("# 2 Methods", "# 7.3 Methods")
    methods = re.sub(r"^## 2\.(\d)", r"## 7.3.\1", methods, flags=re.M)
    results = "# 7.4 Results\n\n" + re.sub(r"^## 3\.(\d)", r"## 7.4.\1", parts["results"], flags=re.M)
    discussion = "# 7.5 Discussion\n\n" + parts["discussion"]
    src = (ROOT / "docs/thesis/CHAPTER_O4_SOURCE.md").read_text()
    src = src.replace("{{MS_METHODS}}", methods).replace("{{MS_RESULTS}}", results).replace("{{MS_DISCUSSION}}", discussion)
    db = reference_db()
    body, order = number_citations(src, db)
    body = body.replace("{{REFERENCES}}", "\n".join(f"{i}. {db[k]}" for i, k in enumerate(order, 1)))
    out = ROOT / "docs/thesis/CHAPTER_O4.md"
    out.write_text(body)
    subprocess.run(["pandoc", str(out), "-o", str(out.with_suffix(".docx"))], check=True)
    print(f"thesis chapter: {len(order)} references")


if __name__ == "__main__":
    main()
    thesis()
