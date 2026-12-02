"""Fetch reference metadata from Europe PMC (PubMed records) for the Objective-4 manuscript; nothing is typed by hand.

Each query must return exactly the intended record; the script prints the match so it can be checked, and writes
docs/literature/o4_references.json. Usage: python scripts/fetch_references.py
"""

import json
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
QUERIES = {
    "lee2019_openbmi": 'TITLE:"EEG dataset and OpenBMI toolbox for three BCI paradigms" AND PUB_YEAR:2019',
    "tangermann2012_bciiv": 'TITLE:"Review of the BCI Competition IV" AND PUB_YEAR:2012',
    "vasey2022_decideai": "EXT_ID:35584845",
    "shrout1979_icc": 'TITLE:"Intraclass correlations: uses in assessing rater reliability"',
    "weir2005_icc_sem": 'TITLE:"Quantifying test-retest reliability using the intraclass correlation coefficient and the SEM"',
    "bland1986": 'TITLE:"Statistical methods for assessing agreement between two methods of clinical measurement" AND PUB_YEAR:1986',
    "cruse2011_bedside": 'TITLE:"Bedside detection of awareness in the vegetative state" AND PUB_YEAR:2011',
    "goldfine2013_reanalysis": 'TITLE:"Reanalysis of" AND TITLE:"bedside detection of awareness in the vegetative state" AND PUB_YEAR:2013',
    "owen2006_science": 'TITLE:"Detecting awareness in the vegetative state" AND PUB_YEAR:2006',
    "monti2010_nejm": 'TITLE:"Willful modulation of brain activity in disorders of consciousness" AND AUTH:"Monti MM" AND PUB_TYPE:"Journal Article"',
    "claassen2019_nejm": 'TITLE:"Detection of brain activation in unresponsive patients with acute brain injury"',
    "bodien2024_nejm": 'TITLE:"Cognitive motor dissociation in disorders of consciousness" AND PUB_YEAR:2024',
    "giacino2018_guideline": 'TITLE:"Practice guideline update recommendations summary: Disorders of consciousness" AND PUB_YEAR:2018',
    "kondziella2020_ean": 'TITLE:"European Academy of Neurology guideline on the diagnosis of coma and other disorders of consciousness"',
    "ramoser2000_csp": 'TITLE:"Optimal spatial filtering of single trial EEG during imagined hand movement"',
    "combrisson2015_chance": 'TITLE:"Exceeding chance level by chance"',
    "coyle2015_doc_bci": 'TITLE:"Sensorimotor modulation assessment and brain-computer interface training in disorders of consciousness"',
    "vidaurre2010_illiteracy": 'TITLE:"Towards a cure for BCI illiteracy"',
    "edlow2021_natrev": 'TITLE:"Recovery from disorders of consciousness: mechanisms, prognosis and emerging therapies"',
    "collins2024_tripodai": 'TITLE:"TRIPOD+AI statement" AND PUB_YEAR:2024',
}


def search(q: str) -> list[dict]:
    url = "https://www.ebi.ac.uk/europepmc/webservices/rest/search?" + urllib.parse.urlencode(
        dict(query=q, format="json", resultType="core", pageSize=5)
    )
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)["resultList"]["result"]


def record(r: dict) -> dict:
    j = r.get("journalInfo", {})
    return dict(pmid=r.get("pmid"), doi=r.get("doi"), title=r.get("title"), authors=r.get("authorString"),
                journal=j.get("journal", {}).get("isoabbreviation") or j.get("journal", {}).get("title"),
                year=r.get("pubYear"), volume=j.get("volume"), issue=j.get("issue"), pages=r.get("pageInfo"),
                source="Europe PMC REST (PubMed record)")  # fmt: skip


if __name__ == "__main__":
    out = {}
    for key, q in QUERIES.items():
        res = [r for r in search(q) if r.get("source") == "MED"]
        out[key] = dict(query=q, n_hits=len(res), **(record(res[0]) if res else {}))
        print(f"{key}: {len(res)} | {out[key].get('year')} {out[key].get('journal')} | {(out[key].get('title') or '')[:90]}")
    (ROOT / "docs/literature/o4_references.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
