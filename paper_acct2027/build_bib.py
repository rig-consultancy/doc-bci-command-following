"""Build references.bib from DOIs (BibTeX via doi.org content negotiation), so every entry matches the
publisher record. Run: python3 build_bib.py   (needs internet). Writes references.bib and REFERENCE_CHECK.md."""
import re
import time
import urllib.request
from pathlib import Path

REFS = {  # key: DOI (all checked against PubMed/Crossref when added, 2026-12-01)
    "giacino2002mcs": "10.1212/wnl.58.3.349",
    "schnakers2009": "10.1186/1471-2377-9-35",
    "giacino2018guideline": "10.1212/wnl.0000000000005926",
    "kondziella2020ean": "10.1111/ene.14151",
    "owen2006": "10.1126/science.1130197",
    "monti2010": "10.1056/nejmoa0905370",
    "cruse2011": "10.1016/s0140-6736(11)61224-5",
    "goldfine2013": "10.1016/s0140-6736(13)60125-7",
    "claassen2019": "10.1056/nejmoa1812757",
    "bodien2024": "10.1056/nejmoa2400645",
    "claassen2024gap": "10.1007/s12028-023-01769-3",
    "kazazian2025": "10.1093/brain/awaf075",
    "he2023bci": "10.1007/s12264-022-00920-y",
    "flo2025": "10.1186/s12916-025-03846-0",
    "li2026cmd": "10.1186/s12883-026-05352-z",
    "egawa2026": "10.1097/WNP.0000000000001280",
    "rosenfelder2023": "10.3389/fncom.2023.1142948",
    "combrisson2015": "10.1016/j.jneumeth.2015.01.010",
    "vidaurre2010": "10.1007/s10548-009-0121-6",
    "lee2019openbmi": "10.1093/gigascience/giz002",
    "tangermann2012": "10.3389/fnins.2012.00055",
    "ramoser2000": "10.1109/86.895946",
    "lotte2018": "10.1088/1741-2552/aab2f2",
    "lawhern2018": "10.1088/1741-2552/aace8c",
    "noirhomme2014": "10.1016/j.nicl.2014.04.004",
    "ledoit2004": "10.1016/S0047-259X(03)00096-4",
    "nekrasova2020sleep": "10.1016/j.sleepx.2020.100024",
    "wilson1927": "10.1080/01621459.1927.10502953",
}

# DataCite lists only the first contributor; the Mendeley record lists five, so this entry is written by hand.
# Crossref author metadata is malformed for these two; written by hand from PubMed (PMID 21040571, 25721549).
MANUAL = {
"laureys2010uws": """@article{laureys2010uws,
  author = {Laureys, Steven and Celesia, Gastone G. and Cohadon, Francois and Lavrijsen, Jan and Le{\\'o}n-Carri{\\'o}n, Jos{\\'e} and Sannita, Walter G. and Sazbon, Leon and Schmutzhard, Erich and von Wild, Klaus R. and Zeman, Adam and Dolce, Giuliano},
  title = {{Unresponsive wakefulness syndrome: a new name for the vegetative state or apallic syndrome}},
  journal = {BMC Medicine}, volume = {8}, note = {Art. no. 68}, year = {2010}, doi = {10.1186/1741-7015-8-68}
}""",
"coyle2015": """@article{coyle2015,
  author = {Coyle, Damien and Stow, Jacqueline and McCreadie, Karl and McElligott, Jacinta and Carroll, {\\'A}ine},
  title = {{Sensorimotor modulation assessment and brain-computer interface training in disorders of consciousness}},
  journal = {Archives of Physical Medicine and Rehabilitation}, volume = {96}, number = {3 Suppl}, pages = {S62--S70},
  year = {2015}, doi = {10.1016/j.apmr.2014.08.024}
}""",
"nekrasova2020data": """@misc{nekrasova2020data,
  author = {Nekrasova, Julia and Kanarskii, Mikhail and Yankevich, Dmitriy and Borisov, Ilya and Pradhan, Pranil},
  title = {{Polysomnographic records of patients with disorders of consciousness}},
  howpublished = {Mendeley Data, V1},
  doi = {10.17632/6wx4n25h4v.1},
  year = {2020}
}"""}

# Crossref gives the online-first year for these; IEEE style cites the journal-issue year
# (checked against volume/issue: Neurocrit Care 40(1) 2024, Neurosci Bull 39(2) 2023,
# Brain Topogr 23(2) 2010). Review 1, point 10a.
YEAR_FIX = {"claassen2024gap": "2024", "he2023bci": "2023", "vidaurre2010": "2010"}
# Article numbers / status not in the doi.org BibTeX (checked on api.crossref.org, 2026-12-07; review 4, point 10).
NOTE_FIX = {"flo2025": "Art. no. 68", "li2026cmd": "Art. no. 795", "egawa2026": "early access"}

HERE = Path(__file__).resolve().parent
out, log = [], ["# Reference check", "", "Every entry below was downloaded from doi.org (publisher metadata) by build_bib.py.", "",
                "| Key | DOI | Year | Title (first 80 chars) |", "|---|---|---|---|"]
for key, doi in REFS.items():
    req = urllib.request.Request(f"https://doi.org/{doi}", headers={"Accept": "application/x-bibtex; charset=utf-8"})
    for attempt in range(4):  # doi.org / publisher redirects sometimes time out
        try:
            bib = urllib.request.urlopen(req, timeout=60).read().decode("utf-8").strip()
            break
        except OSError:
            if attempt == 3:
                raise
            time.sleep(5)
    bib = re.sub(r"^@(\w+)\{[^,]*,", lambda m: f"@{m.group(1).lower()}{{{key},", bib, count=1)
    bib = re.sub(r",\s*url\s*=\s*\{[^}]*\}", "", bib)  # DOI is enough; long URLs break IEEE columns
    title = re.search(r"title\s*=\s*\{(.*?)\},", bib, re.S)
    bib = bib.replace("\u2013", "--")
    bib = bib.replace("\u201c", "`").replace("\u201d", "'")  # nested title: single quotes (IEEE); not in Times T1
    bib = re.sub(r"title\s*=\s*\{(.*?)\},", lambda m: "title={{" + m.group(1) + "}},", bib, count=1, flags=re.S)  # keep case
    bib = re.sub(r",\s*month\s*=\s*\w+", "", bib)  # IEEEtran lacks some month macros; the year is enough
    bib = re.sub(r"\s+and\s*\}", "}", bib)  # Crossref drops group authors but leaves a trailing "and" (prints "a.")
    if key in YEAR_FIX:
        bib = re.sub(r"year\s*=\s*\{?\d{4}\}?", f"year={{{YEAR_FIX[key]}}}", bib)
    if key in NOTE_FIX:
        bib = re.sub(r"\}\s*$", f", note={{{NOTE_FIX[key]}}} }}", bib)
    year = re.search(r"year\s*=\s*\{?(\d{4})", bib)
    log.append(f"| {key} | {doi} | {year.group(1) if year else '?'} | {(title.group(1) if title else '?')[:80]} |")
    out.append(bib)
    time.sleep(0.3)
for key, bib in MANUAL.items():
    out.append(bib)
    log.append(f"| {key} | (manual entry, see build_bib.py) | | written by hand from PubMed / Mendeley record |")
(HERE / "references.bib").write_text("\n\n".join(out) + "\n")
(HERE / "REFERENCE_CHECK.md").write_text("\n".join(log) + "\n")
print(f"{len(out)} references written")
