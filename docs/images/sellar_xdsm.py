"""
Draw the XDSMs of the Sellar example: one station, and the chain of them.

The pixi environment has what this needs: pyXDSM, tectonic for LaTeX, and poppler for SVG.

    pixi run python docs/images/sellar_xdsm.py
"""

import subprocess
import tempfile
from pathlib import Path

from pyxdsm.XDSM import XDSM

HERE = Path(__file__).parent


def station():
    """The coupled solve at station k."""
    x = XDSM()
    x.add_system("newton", "MDA", r"\text{Newton (optimistix)}")
    x.add_system(
        "d1", "Function", (r"\text{Discipline 1}", r"R_1 = y_1 - (z_1^2 + z_2 + x - 0.2\,y_2)")
    )
    x.add_system(
        "d2", "Function", (r"\text{Discipline 2}", r"R_2 = y_2 - (\sqrt{y_1} + z_1 + z_2)")
    )
    x.add_system("f", "Function", (r"\text{Objective}", r"f = x^2 + z_2 + y_1 + e^{-y_2}"))

    x.add_input("d1", "z_1, z_2, x")
    x.add_input("d2", "z_1, z_2")
    x.add_input("f", "z_2, x")
    x.connect("newton", "d1", "y_1, y_2")
    x.connect("newton", "d2", "y_1, y_2")
    x.connect("newton", "f", r"\text{converged } y_1, y_2")
    x.connect("d1", "newton", "R_1")
    x.connect("d2", "newton", "R_2")
    x.add_output("newton", "y_1, y_2", side="left")
    x.add_output("f", "f", side="left")
    return x


def chain():
    """The optimization over N stations, which depend on each other only through the link."""
    x = XDSM()
    stations = {"s1": "1", "s2": "2", "dots": None, "sn": "N"}
    x.add_system("opt", "Optimization", r"\text{Uno}")
    for name, k in stations.items():
        if k is None:
            x.add_system(name, "ImplicitGroup", r"\cdots")
        else:
            x.add_system(
                name, "ImplicitGroup", (rf"\text{{Station }} {k}", r"\text{(own Newton solve)}")
            )
    x.add_system("sum", "Function", (r"\text{Total}", r"\textstyle\sum_k f^{(k)}"))
    x.add_system("link", "Function", (r"\text{Link}", r"z_1^{(k+1)} - z_1^{(k)}"))

    for name, k in stations.items():
        if k is None:
            into = out = objective = r"\cdots"
        else:
            into = rf"z_1^{{({k})}}, z_2^{{({k})}}, x^{{({k})}}"
            out = rf"y_1^{{({k})}}, y_2^{{({k})}}"
            objective = rf"f^{{({k})}}"
        x.connect("opt", name, into)
        x.connect(name, "opt", out)
        x.connect(name, "sum", objective)
    x.connect("opt", "link", r"z_1^{(1)}, \ldots, z_1^{(N)}")
    x.connect("sum", "opt", r"\text{objective}")
    x.connect("link", "opt", r"\text{constraints}")
    return x


def save(diagram, name):
    """Write the diagram as an SVG with a white page, so it also reads on a dark background."""
    with tempfile.TemporaryDirectory() as folder:
        diagram.write(name, outdir=folder, build=False)
        pdf, svg = Path(folder) / f"{name}.pdf", Path(folder) / f"{name}.svg"
        subprocess.run(["tectonic", f"{name}.tex"], cwd=folder, check=True)
        subprocess.run(["pdftocairo", "-svg", str(pdf), str(svg)], check=True)
        text = svg.read_text(encoding="utf-8")
    start = text.index(">", text.index("<svg")) + 1
    page = '\n<rect width="100%" height="100%" fill="white"/>'
    (HERE / f"{name}.svg").write_text(
        text[:start] + page + text[start:], encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    save(station(), "sellar_station")
    save(chain(), "sellar_chain")
