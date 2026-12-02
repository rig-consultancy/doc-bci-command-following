"""Write Figure 1 (study design) as an editable draw.io diagram and export it to PDF.

Output: figures/fig1_design.drawio (edit in draw.io) and figures/fig1_design.pdf (used by main.tex).
Run: python3 make_fig1_drawio.py   (needs draw.io desktop: /opt/homebrew/bin/drawio)
If you edit the .drawio file by hand, export it again with the command printed at the end and do not re-run
this script (it would overwrite your edits).
"""
import subprocess
from pathlib import Path
from xml.sax.saxutils import escape

HERE = Path(__file__).resolve().parent
SRC, PDF = HERE / "figures" / "fig1_design.drawio", HERE / "figures" / "fig1_design.pdf"
FONT = "fontFamily=Times New Roman;"
BOX = "rounded=1;arcSize=10;whiteSpace=wrap;html=1;fontSize=15;spacing=4;" + FONT
STYLE = {
    "healthy": BOX + "fillColor=#DAE8FC;strokeColor=#6C8EBF;",
    "doc": BOX + "fillColor=#F8CECC;strokeColor=#B85450;",
    "proc": BOX + "fillColor=#F5F5F5;strokeColor=#666666;",
    "out_h": BOX + "fillColor=#E2F0D9;strokeColor=#548235;fontStyle=1;",
    "out_d": BOX + "fillColor=#FCE4D6;strokeColor=#C55A11;fontStyle=1;",
    "title": "text;html=1;align=center;verticalAlign=middle;fontSize=16;fontStyle=1;" + FONT,
    "edge": "edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;strokeColor=#404040;"
            "strokeWidth=1.3;" + FONT,
}
cells, n = [], [1]


def vertex(text, kind, x, y, w, h):
    n[0] += 1
    cid = f"v{n[0]}"
    cells.append(f'<mxCell id="{cid}" value="{escape(text, {chr(34): "&quot;"})}" style="{STYLE[kind]}" vertex="1" '
                 f'parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')
    return cid


def edge(src, dst, extra=""):
    n[0] += 1
    cells.append(f'<mxCell id="e{n[0]}" style="{STYLE["edge"]}{extra}" edge="1" parent="1" source="{src}" '
                 f'target="{dst}"><mxGeometry relative="1" as="geometry"/></mxCell>')


W = 250
vertex("Sensitivity (healthy, real motor imagery)", "title", 0, 0, W, 30)
vertex("Safety (DoC, no task)", "title", 540, 0, W, 30)
h1 = vertex("<b>OpenBMI</b>: 54 participants<br>train: offline phase, test: online phase<br>(100 trials each)<br><br>"
            "<b>BCI Competition IV-2a</b>: 9 participants<br>train: session 1, test: session 2<br>(different days)",
            "healthy", 0, 40, W, 175)
d1 = vertex("Overnight EEG, 41 DoC recordings<br>(37 evaluable: clean C3 and C4)", "doc", 540, 40, W, 70)
d2 = vertex("200 random clean 4-s segments<br>first 100 = train, last 100 = test<br>"
            "random balanced 'left/right' labels", "doc", 540, 125, W, 90)
edge(d1, d2)
p1 = vertex("Same processing for every person:<br>250 Hz, 8-30 Hz band-pass, 0.5-2.5 s epochs,<br>"
            "reject &gt; 150 µV; montage C3/C4 (primary)", "proc", 235, 240, 320, 90)
p2 = vertex("Per-person detector, fitted on train only<br>CSP + shrinkage LDA", "proc", 235, 350, 320, 60)
p3 = vertex("Test AUC vs 1000 label permutations:<br>'command-following detected' if p &lt; 0.05",
            "proc", 235, 430, 320, 70)
edge(h1, p1, "exitX=0.5;exitY=1;entryX=0;entryY=0.5;")
edge(d2, p1, "exitX=0.5;exitY=1;entryX=1;entryY=0.5;")
edge(p1, p2)
edge(p2, p3)
o1 = vertex("Healthy: detected = sensitivity", "out_h", 0, 520, W, 50)
o2 = vertex("DoC: detected = FALSE ALARM<br>(primary safety endpoint)", "out_d", 540, 520, W, 50)
edge(p3, o1, "exitX=0;exitY=0.5;entryX=0.5;entryY=0;")
edge(p3, o2, "exitX=1;exitY=0.5;entryX=0.5;entryY=0;")

xml = ('<mxfile host="drawio"><diagram name="design"><mxGraphModel dx="800" dy="600" grid="0" gridSize="10" '
       'page="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
       "</root></mxGraphModel></diagram></mxfile>")
SRC.parent.mkdir(exist_ok=True)
SRC.write_text(xml)
cmd = ["/opt/homebrew/bin/drawio", "-x", "-f", "pdf", "--crop", "-o", str(PDF), str(SRC)]
subprocess.run(cmd, check=True, capture_output=True)
print("wrote", SRC.name, "and", PDF.name, "| re-export:", " ".join(cmd))
