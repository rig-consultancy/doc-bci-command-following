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


W = 330
vertex("Sensitivity (healthy, real motor imagery)", "title", 0, 0, W, 30)
vertex("False alarms (DoC EEG, no task)", "title", 670, 0, W, 30)
h1 = vertex("<b>OpenBMI</b>: 54 participants; train: offline phase,<br>test: online phase (100 trials each)<br><br>"
            "<b>BCI Competition IV-2a</b>: 9 participants;<br>train: day 1, test: day 2 (144 trials each)",
            "healthy", 0, 40, W, 130)
d1 = vertex("Overnight EEG, 37 evaluable DoC recordings (26 UWS, 11 MCS); 200 random clean 4-s segments: "
            "first 100 = train, last 100 = test; balanced 'left/right' pseudo-commands, random (primary) "
            "or in blocks of 5, 10, 50 (post hoc)", "doc", 670, 40, W, 130)
SW, G, Y = 235, 20, 215
s1 = vertex("<b>1. Preprocessing</b> (label-blind)<br>resample to 250 Hz; 8-30 Hz zero-phase FIR (251 taps); "
            "epoch 0.5-2.5 s; detrend; reject &gt; 150 µV; C3/C4", "proc", 0, Y, SW, 115)
s2 = vertex("<b>2. Feature extraction</b><br>CSP fitted on training trials only (trace-normalised covariances; "
            "1 filter per class) -&gt; log-variance", "proc", SW + G, Y, SW, 115)
s3 = vertex("<b>3. Classification</b><br>shrinkage LDA (Ledoit-Wolf),<br>fitted on training trials only;<br>"
            "AUC of test-trial scores", "proc", 2 * (SW + G), Y, SW, 115)
s4 = vertex("<b>4. Statistical decision</b><br>trial-wise: AUC vs 1000 sampled label permutations; blocked commands "
            "(post hoc): exact block-wise test over all block assignments; detected if p &lt; 0.05", "proc", 3 * (SW + G), Y, SW, 115)
edge(h1, s1, "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")
edge(d1, s1, "exitX=0.5;exitY=1;entryX=0.85;entryY=0;")
edge(s1, s2)
edge(s2, s3)
edge(s3, s4)
o1 = vertex("Healthy: detected = sensitivity", "out_h", 0, 375, W, 45)
o2 = vertex("DoC: detected = false alarm (primary endpoint)", "out_d", 670, 375, W, 45)
edge(s4, o1, "exitX=0.25;exitY=1;entryX=0.5;entryY=0;")
edge(s4, o2, "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")

xml = ('<mxfile host="drawio"><diagram name="design"><mxGraphModel dx="800" dy="600" grid="0" gridSize="10" '
       'page="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>' + "".join(cells) +
       "</root></mxGraphModel></diagram></mxfile>")
SRC.parent.mkdir(exist_ok=True)
SRC.write_text(xml)
cmd = ["/opt/homebrew/bin/drawio", "-x", "-f", "pdf", "--crop", "-o", str(PDF), str(SRC)]
subprocess.run(cmd, check=True, capture_output=True)
print("wrote", SRC.name, "and", PDF.name, "| re-export:", " ".join(cmd))
