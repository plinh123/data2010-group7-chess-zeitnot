#!/usr/bin/env python3
r"""
One-command reproducible PDF report builder for DATA2010 Group 7.

Usage (from repository root):
    python generate_report.py
    python generate_report.py --input docs/data2010_group_7_final_report.md --output docs/DATA2010_Group7_Report.pdf
    python generate_report.py --engine pandoc-latex --emit-tex --strict
    python generate_report.py --engine pandoc-weasyprint --emit-html
    python generate_report.py --check-only

Features:
- Resolves image paths relative to the Markdown file's directory (e.g., docs/ -> ../reports/figures/).
- Parses single and nested Pandoc/HTML <figure> / <figcaption> / <span class="math inline"> blocks
  cleanly with Python's stdlib html.parser (preserving 2-column subfigure grids and captions).
- Fixes common Pandoc-from-LaTeX export pitfalls:
    * Unwraps $$ around \begin{align} / \begin{equation} blocks (prevents amsmath nesting errors)
    * Converts raw HTML <figure> blocks into native LaTeX figure/subfigure environments for TeX
    * Converts <span class="math inline"> spans inside <figcaption> to clean LaTeX math
    * Deduplicates repeated figure IDs so LaTeX never hits multiply-defined \label warnings
    * Escapes special LaTeX characters in captions and uses os.pathsep for --resource-path on Windows
    * Fixes spacing in `python run_repro.py --from-phase 2 && python generate_report.py`
- Auto-selects the best available build engine:
    1. pandoc + LaTeX engine (xelatex / lualatex / pdflatex / tectonic)  [best math & layout]
    2. pandoc + weasyprint (HTML5 + CSS print layout + MathML)           [no TeX install needed]
    3. pandoc + typst                                                    [if installed]
    4. Python markdown + weasyprint fallback                             [no pandoc needed]
    5. Standalone print-ready HTML fallback                              [zero external deps]
- Validates referenced figures and reports missing files (--strict fails non-zero; default inserts
  a clear placeholder PNG/box so the PDF still builds cleanly).
- Audits reports/tables/ CSV count, config/config.yaml random_seed, unused PNGs, and broken #anchors.
"""

from __future__ import annotations

import argparse
import html as html_lib
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import List, Optional, Tuple


# ---------------------------------------------------------------------------
# Defaults anchored to repository root (location of this script)
# ---------------------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_INPUT = REPO_ROOT / "docs" / "data2010_group_7_final_report.md"
DEFAULT_OUTPUT = REPO_ROOT / "docs" / "DATA2010_Group7__Final_Report.pdf"
DEFAULT_CONFIG = REPO_ROOT / "config" / "config.yaml"
DEFAULT_TABLES_DIR = REPO_ROOT / "reports" / "tables"
DEFAULT_FIGURES_DIR = REPO_ROOT / "reports" / "figures"

LATEX_HEADER = r"""
\usepackage{graphicx}
\usepackage{subcaption}
\usepackage{float}
\usepackage{booktabs}
\usepackage{longtable}
\usepackage{array}
\usepackage{amsmath}
\usepackage{amssymb}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{enumitem}
\usepackage[margin=0.78in]{geometry}
\definecolor{linknavy}{HTML}{1B4F72}
\usepackage{hyperref}
\usepackage{etoolbox}
\AtBeginEnvironment{longtable}{\footnotesize\setlength{\tabcolsep}{3.5pt}}
\hypersetup{
  colorlinks=true,
  linkcolor=linknavy,
  urlcolor=linknavy,
  citecolor=linknavy
}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt plus 2pt minus 1pt}
\captionsetup{font=small,labelfont=bf}
\captionsetup[sub]{font=footnotesize,labelfont=bf}
\newenvironment{hanglist}{%
  \par\medskip
  \setlength{\parindent}{-1.5em}%
  \setlength{\leftskip}{1.5em}%
  \setlength{\parskip}{4pt}%
}{\par\medskip}
"""

HTML_PRINT_CSS = r"""
@page {
  size: letter;
  margin: 0.68in 0.72in 0.75in 0.72in;
  @bottom-center {
    content: counter(page) " / " counter(pages);
    font-family: "Georgia", "Times New Roman", serif;
    font-size: 9pt;
    color: #555;
  }
}
body {
  font-family: "Georgia", "Cambria", "Times New Roman", serif;
  font-size: 9.8pt;
  line-height: 1.44;
  color: #1f2933;
  max-width: 7.4in;
  margin: 0 auto;
}
h1, h2, h3, h4 {
  font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif;
  color: #143652;
  break-after: avoid;
  page-break-after: avoid;
}
h1 {
  font-size: 13.5pt;
  border-bottom: 1.2pt solid #cbd5e1;
  padding-bottom: 3pt;
  margin-top: 18pt;
  margin-bottom: 8pt;
}
h2 {
  font-size: 11pt;
  margin-top: 12pt;
  margin-bottom: 5pt;
}
p { margin: 5pt 0; text-align: justify; }
div.center, div.center p { text-align: center; }
code, pre {
  font-family: "Consolas", "SFMono-Regular", Menlo, monospace;
  font-size: 8.6pt;
  background: #f4f6f8;
  padding: 1pt 3pt;
  border-radius: 2pt;
}
hr { border: none; border-top: 0.8pt solid #cbd5e1; margin: 10pt 0; }
a { color: #1b4f72; text-decoration: none; }
figure {
  margin: 12pt auto;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure img {
  max-width: 100%;
  height: auto;
  display: inline-block;
}
figcaption {
  font-size: 8.4pt;
  color: #374151;
  margin-top: 4pt;
  line-height: 1.32;
  text-align: center;
}
.subfigure-grid {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 8pt 12pt;
  align-items: flex-end;
}
.subfigure-grid > figure {
  flex: 0 1 47%;
  margin: 0;
}
.subfigure-grid > figure img {
  max-width: 100%;
  max-height: 6.4cm;
  width: auto;
  height: auto;
}
.missing-figure {
  border: 1.2pt dashed #b45309;
  background: #fffbeb;
  color: #92400e;
  padding: 18pt 12pt;
  font-family: "Segoe UI", Arial, sans-serif;
  font-size: 8.5pt;
  text-align: center;
  border-radius: 3pt;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 10pt 0;
  font-size: 8.4pt;
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border-top: 0.5pt solid #cbd5e1;
  border-bottom: 0.5pt solid #cbd5e1;
  padding: 4pt 6pt;
  text-align: left;
  vertical-align: top;
}
thead th {
  background: #eef2f6;
  border-top: 1.2pt solid #143652;
  border-bottom: 1pt solid #143652;
  color: #143652;
  font-family: "Segoe UI", Arial, sans-serif;
}
caption {
  font-size: 8.5pt;
  color: #374151;
  margin-top: 4pt;
  caption-side: bottom;
}
div.list p {
  padding-left: 1.5em;
  text-indent: -1.5em;
  text-align: left;
  margin: 3.5pt 0;
  font-size: 8.8pt;
}
"""


# ---------------------------------------------------------------------------
# Minimal DOM node + HTMLParser for <figure> blocks
# ---------------------------------------------------------------------------
@dataclass
class Node:
    tag: str  # "#text" for text nodes
    attrs: dict = field(default_factory=dict)
    text: str = ""
    children: List["Node"] = field(default_factory=list)


VOID_TAGS = {"img", "br", "hr", "meta", "link", "input", "source", "wbr"}


class MiniDOMParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack: List[Node] = [self.root]

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        node = Node(tag.lower(), {k.lower(): (v or "") for k, v in attrs})
        self.stack[-1].children.append(node)
        if tag.lower() not in VOID_TAGS:
            self.stack.append(node)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        node = Node(tag.lower(), {k.lower(): (v or "") for k, v in attrs})
        self.stack[-1].children.append(node)

    def handle_endtag(self, tag: str) -> None:
        target = tag.lower()
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == target:
                del self.stack[i:]
                break

    def handle_data(self, data: str) -> None:
        if data:
            self.stack[-1].children.append(Node("#text", text=data))


def parse_fragment(fragment: str) -> Node:
    parser = MiniDOMParser()
    parser.feed(fragment)
    parser.close()
    return parser.root


# ---------------------------------------------------------------------------
# Inline HTML -> LaTeX and CSS helpers
# ---------------------------------------------------------------------------
UNICODE_MATH_MAP = {
    "\u2004": " ",          # three-per-em space
    "\u2005": " ",
    "\u2006": " ",          # six-per-em space
    "\u2009": r"\,",        # thin space
    "\u00a0": " ",          # nbsp
    "\u2212": "-",          # minus sign
    "\u00d7": r"\times ",
    "\u2264": r"\le ",
    "\u2265": r"\ge ",
    "\u2013": r"\text{--}",
    "\u2014": r"\text{---}",
    "\u03b1": r"\alpha ",
    "\u03b2": r"\beta ",
    "\u03b4": r"\delta ",
    "\u0394": r"\Delta ",
    "\u03c3": r"\sigma ",
    "\u03c4": r"\tau ",
    "\u03bc": r"\mu ",
    "\u03bb": r"\lambda ",
    "\u2248": r"\approx ",
    "\u00b1": r"\pm ",
}


def escape_latex_text(text: str) -> str:
    """Escape plain text for LaTeX while preserving inline math substitutions."""
    text = text.replace("\u00a0", "~")
    text = text.replace("\u2004", " ").replace("\u2005", " ").replace("\u2006", " ")
    text = text.replace("\u2009", r"\,")
    text = text.replace("\u2212", "$-$")
    text = text.replace("\u00d7", r"$\times$")
    text = text.replace("\u2264", r"$\le$")
    text = text.replace("\u2265", r"$\ge$")
    text = text.replace("\u00b1", r"$\pm$")
    text = text.replace("\u0394", r"$\Delta$")
    text = text.replace("\u2013", "--").replace("\u2014", "---")

    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "^": r"\textasciicircum{}",
    }
    out: List[str] = []
    i = 0
    while i < len(text):
        ch = text[i]
        if ch == "$" and i + 1 < len(text):
            j = text.find("$", i + 1)
            if j != -1:
                out.append(text[i : j + 1])
                i = j + 1
                continue
        if ch == "\\" and text[i : i + 2] == r"\,":
            out.append(r"\,")
            i += 2
            continue
        out.append(replacements.get(ch, ch))
        i += 1
    return "".join(out)


def math_node_to_latex(node: Node) -> str:
    """Convert Pandoc HTML-style <span class='math inline'>...</span> to LaTeX math."""
    if node.tag == "#text":
        t = node.text
        for u, rep in UNICODE_MATH_MAP.items():
            t = t.replace(u, rep)
        return re.sub(r"\s+", " ", t)
    inner = "".join(math_node_to_latex(c) for c in node.children)
    if node.tag in ("em", "i"):
        return inner
    if node.tag in ("strong", "b"):
        return rf"\mathbf{{{inner.strip()}}}"
    if node.tag == "sup":
        return f"^{{{inner.strip()}}}"
    if node.tag == "sub":
        return f"_{{{inner.strip()}}}"
    return inner


def node_to_latex_caption(node: Node) -> str:
    """Serialize a <figcaption> DOM node into safe inline LaTeX."""
    if node.tag == "#text":
        txt = re.sub(r"\s+", " ", node.text)
        return escape_latex_text(txt)
    if node.tag == "span" and "math" in node.attrs.get("class", "").split():
        inner = "".join(math_node_to_latex(c) for c in node.children).strip()
        inner = re.sub(r"(?<!\\)(?<=\d)s\b", r"\\text{s}", inner)
        return f"${inner}$"
    inner = "".join(node_to_latex_caption(c) for c in node.children)
    if node.tag in ("em", "i"):
        return rf"\textit{{{inner}}}"
    if node.tag in ("strong", "b"):
        return rf"\textbf{{{inner}}}"
    if node.tag == "code":
        return rf"\texttt{{{inner}}}"
    if node.tag == "sup":
        return rf"\textsuperscript{{{inner}}}"
    if node.tag == "sub":
        return rf"\textsubscript{{{inner}}}"
    if node.tag == "br":
        return r" \\ "
    return inner


def serialize_html_node(node: Node) -> str:
    """Serialize a DOM node back to clean HTML."""
    if node.tag == "#text":
        return html_lib.escape(node.text, quote=False)
    attr_str = "".join(
        f' {k}="{html_lib.escape(v, quote=True)}"' for k, v in node.attrs.items()
    )
    if node.tag in VOID_TAGS:
        return f"<{node.tag}{attr_str} />"
    inner = "".join(serialize_html_node(c) for c in node.children)
    return f"<{node.tag}{attr_str}>{inner}</{node.tag}>"


def parse_img_style(style: str) -> Tuple[Optional[str], Optional[str]]:
    width = height = None
    for part in style.split(";"):
        if ":" not in part:
            continue
        key, val = part.split(":", 1)
        k, v = key.strip().lower(), val.strip()
        if k == "width":
            width = v
        elif k == "height":
            height = v
    return width, height


def latex_includegraphics_opts(style: str, is_subfigure: bool = False) -> str:
    width, height = parse_img_style(style)
    opts: List[str] = []
    if width and width.endswith("%"):
        try:
            frac = max(0.05, min(1.0, float(width[:-1]) / 100.0))
            opts.append(f"width={frac:.2f}\\textwidth")
        except ValueError:
            pass
    elif is_subfigure:
        opts.append(r"width=\textwidth")
    if height and re.match(r"^\d+(\.\d+)?(cm|mm|in|pt|em)$", height):
        opts.append(f"height={height}")
    opts.append("keepaspectratio")
    return ",".join(opts)


# ---------------------------------------------------------------------------
# Extract balanced top-level <figure>...</figure> blocks from Markdown text
# ---------------------------------------------------------------------------
def extract_top_level_figures(text: str) -> List[Tuple[int, int, str]]:
    pattern = re.compile(r"<figure\b[^>]*>|</figure\s*>", re.IGNORECASE)
    blocks: List[Tuple[int, int, str]] = []
    depth = 0
    start_idx = -1
    for m in pattern.finditer(text):
        token = m.group(0).lower()
        if token.startswith("</figure"):
            if depth > 0:
                depth -= 1
                if depth == 0 and start_idx != -1:
                    blocks.append((start_idx, m.end(), text[start_idx : m.end()]))
                    start_idx = -1
        else:
            if depth == 0:
                start_idx = m.start()
            depth += 1
    return blocks


# ---------------------------------------------------------------------------
# Placeholder image creation for missing figures (non-strict mode)
# ---------------------------------------------------------------------------
def make_placeholder_png(dest: Path, filename: str) -> bool:
    """Create a warning placeholder PNG using Pillow or Matplotlib if available."""
    try:
        from PIL import Image, ImageDraw

        img = Image.new("RGB", (900, 420), (255, 251, 235))
        draw = ImageDraw.Draw(img)
        draw.rectangle([12, 12, 888, 408], outline=(180, 83, 9), width=4)
        draw.text((40, 175), f"MISSING FIGURE: {filename}", fill=(146, 64, 14))
        draw.text(
            (40, 215),
            "Place this PNG in reports/figures/ and re-run: python generate_report.py",
            fill=(120, 53, 15),
        )
        img.save(dest, "PNG")
        return True
    except Exception:
        pass
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7.5, 3.5), dpi=120)
        fig.patch.set_facecolor("#fffbeb")
        ax.set_facecolor("#fffbeb")
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#b45309")
            spine.set_linestyle("--")
            spine.set_linewidth(1.8)
        ax.text(
            0.5,
            0.56,
            f"MISSING FIGURE: {filename}",
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#92400e",
            transform=ax.transAxes,
        )
        ax.text(
            0.5,
            0.40,
            "Place file in reports/figures/ and re-run: python generate_report.py",
            ha="center",
            va="center",
            fontsize=8.5,
            color="#78350f",
            transform=ax.transAxes,
        )
        fig.savefig(dest, bbox_inches="tight", pad_inches=0.15)
        plt.close(fig)
        return True
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Figure resolution & conversion
# ---------------------------------------------------------------------------
@dataclass
class AssetAudit:
    referenced_images: List[str] = field(default_factory=list)
    found_images: List[Path] = field(default_factory=list)
    missing_images: List[Tuple[str, Path]] = field(default_factory=list)
    broken_internal_refs: List[str] = field(default_factory=list)
    table_csvs: List[Path] = field(default_factory=list)
    unused_figures: List[Path] = field(default_factory=list)
    seed: Optional[str] = None


def resolve_image_path(src: str, doc_dir: Path, figures_dir: Path) -> Tuple[Path, bool]:
    raw = src.strip()
    if re.match(r"^https?://", raw, re.IGNORECASE):
        return Path(raw), True
    candidate = (doc_dir / raw).resolve()
    if candidate.is_file():
        return candidate, True
    alt = (figures_dir / Path(raw).name).resolve()
    if alt.is_file():
        return alt, True
    return candidate, False


def render_figure_latex(
    fig_node: Node,
    doc_dir: Path,
    figures_dir: Path,
    placeholder_dir: Path,
    seen_labels: set,
    audit: AssetAudit,
) -> str:
    placement = fig_node.attrs.get("data-latex-placement", "htbp")
    if not re.fullmatch(r"[htbpH!]+", placement):
        placement = "htbp"
    outer_id = fig_node.attrs.get("id", "").strip()

    subfigs = [c for c in fig_node.children if c.tag == "figure"]
    outer_imgs = [c for c in fig_node.children if c.tag == "img"]
    outer_caps = [c for c in fig_node.children if c.tag == "figcaption"]
    outer_caption_tex = (
        node_to_latex_caption(outer_caps[0]).strip() if outer_caps else ""
    )

    def _img_path_or_placeholder(src: str) -> str:
        audit.referenced_images.append(src)
        resolved, exists = resolve_image_path(src, doc_dir, figures_dir)
        if exists:
            audit.found_images.append(resolved)
            return resolved.as_posix()
        audit.missing_images.append((src, resolved))
        ph_path = placeholder_dir / f"placeholder_{Path(src).name}"
        if make_placeholder_png(ph_path, Path(src).name):
            return ph_path.as_posix()
        return ""

    def _emit_label(label_id: str) -> str:
        if label_id and label_id not in seen_labels:
            seen_labels.add(label_id)
            return f"\\label{{{label_id}}}"
        return ""

    lines = [f"\\begin{{figure}}[{placement}]", r"\centering"]

    if subfigs:
        row_items: List[Node] = []
        rows: List[List[Node]] = []
        for child in fig_node.children:
            if child.tag == "figure":
                row_items.append(child)
                if len(row_items) == 2:
                    rows.append(row_items)
                    row_items = []
            elif child.tag == "br" or (
                child.tag == "p" and any(gc.tag == "br" for gc in child.children)
            ):
                if row_items:
                    rows.append(row_items)
                    row_items = []
        if row_items:
            rows.append(row_items)

        # Claim outer ID first if duplicated on an inner subfigure
        outer_label_tex = _emit_label(outer_id)

        for r_idx, row in enumerate(rows):
            if r_idx > 0:
                lines.append(r"\par\medskip")
            col_w = "0.48" if len(row) == 2 else "0.85"
            for c_idx, sf in enumerate(row):
                if c_idx > 0:
                    lines.append(r"\hfill")
                sf_id = sf.attrs.get("id", "").strip()
                sf_img = next((x for x in sf.children if x.tag == "img"), None)
                sf_cap = next((x for x in sf.children if x.tag == "figcaption"), None)
                lines.append(f"\\begin{{subfigure}}[b]{{{col_w}\\textwidth}}")
                lines.append(r"\centering")
                if sf_img:
                    src = sf_img.attrs.get("src", "")
                    opts = latex_includegraphics_opts(
                        sf_img.attrs.get("style", ""), is_subfigure=True
                    )
                    img_path = _img_path_or_placeholder(src)
                    if img_path:
                        lines.append(f"\\includegraphics[{opts}]{{{img_path}}}")
                    else:
                        lines.append(
                            rf"\fbox{{\parbox{{0.9\textwidth}}{{\centering\small Missing figure:\\ \texttt{{{escape_latex_text(Path(src).name)}}}}}}}"
                        )
                if sf_cap:
                    lines.append(
                        f"\\caption{{{node_to_latex_caption(sf_cap).strip()}}}"
                    )
                lbl = _emit_label(sf_id)
                if lbl:
                    lines.append(lbl)
                lines.append(r"\end{subfigure}")

        if outer_caption_tex:
            lines.append(f"\\caption{{{outer_caption_tex}}}")
        if outer_label_tex:
            lines.append(outer_label_tex)
    else:
        for img in outer_imgs:
            src = img.attrs.get("src", "")
            opts = latex_includegraphics_opts(
                img.attrs.get("style", ""), is_subfigure=False
            )
            img_path = _img_path_or_placeholder(src)
            if img_path:
                lines.append(f"\\includegraphics[{opts}]{{{img_path}}}")
            else:
                lines.append(
                    rf"\fbox{{\parbox{{0.9\textwidth}}{{\centering\small Missing figure:\\ \texttt{{{escape_latex_text(Path(src).name)}}}}}}}"
                )
        if outer_caption_tex:
            lines.append(f"\\caption{{{outer_caption_tex}}}")
        lbl = _emit_label(outer_id)
        if lbl:
            lines.append(lbl)

    lines.append(r"\end{figure}")
    return "\n\n" + "\n".join(lines) + "\n\n"


def render_figure_html(
    fig_node: Node,
    doc_dir: Path,
    figures_dir: Path,
    output_dir: Path,
    audit: AssetAudit,
) -> str:
    outer_id = fig_node.attrs.get("id", "").strip()
    subfigs = [c for c in fig_node.children if c.tag == "figure"]
    outer_imgs = [c for c in fig_node.children if c.tag == "img"]
    outer_caps = [c for c in fig_node.children if c.tag == "figcaption"]

    def _render_img_html(img_node: Node) -> str:
        src = img_node.attrs.get("src", "")
        audit.referenced_images.append(src)
        resolved, exists = resolve_image_path(src, doc_dir, figures_dir)
        if exists:
            audit.found_images.append(resolved)
            try:
                rel = Path(os.path.relpath(resolved, output_dir)).as_posix()
            except ValueError:
                rel = resolved.as_uri()
            style = img_node.attrs.get("style", "")
            style_attr = (
                f' style="{html_lib.escape(style, quote=True)}"' if style else ""
            )
            return (
                f'<img src="{html_lib.escape(rel, quote=True)}" '
                f'alt="{html_lib.escape(Path(src).name, quote=True)}"{style_attr} />'
            )
        audit.missing_images.append((src, resolved))
        return (
            f'<div class="missing-figure"><strong>Missing figure:</strong> '
            f"{html_lib.escape(Path(src).name)}<br/>"
            f"<span>Expected at {html_lib.escape(src)}</span></div>"
        )

    id_attr = f' id="{html_lib.escape(outer_id, quote=True)}"' if outer_id else ""
    parts = [f"<figure{id_attr}>"]
    if subfigs:
        parts.append('<div class="subfigure-grid">')
        for sf in subfigs:
            sf_img = next((x for x in sf.children if x.tag == "img"), None)
            sf_cap = next((x for x in sf.children if x.tag == "figcaption"), None)
            sf_id = sf.attrs.get("id", "").strip()
            sf_id_attr = (
                f' id="{html_lib.escape(sf_id, quote=True)}"'
                if sf_id and sf_id != outer_id
                else ""
            )
            parts.append(f"<figure{sf_id_attr}>")
            if sf_img:
                parts.append(_render_img_html(sf_img))
            if sf_cap:
                parts.append(serialize_html_node(sf_cap))
            parts.append("</figure>")
        parts.append("</div>")
    else:
        for img in outer_imgs:
            parts.append(_render_img_html(img))
    for cap in outer_caps:
        parts.append(serialize_html_node(cap))
    parts.append("</figure>")
    return "\n\n" + "\n".join(parts) + "\n\n"


# ---------------------------------------------------------------------------
# Full Markdown preprocessing for each target format
# ---------------------------------------------------------------------------
ENV_UNWRAP_RE = re.compile(
    r"\$\$\s*(\\begin\{(align\*?|equation\*?|gather\*?|multline\*?)\}.*?\\end\{\2\})\s*\$\$",
    re.DOTALL,
)
MD_IMG_RE = re.compile(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
INTERNAL_REF_RE = re.compile(r"\(#([A-Za-z0-9_.:-]+)\)")
LABEL_DEF_RE = re.compile(r'(?:id=["\']|\{#)([A-Za-z0-9_.:-]+)')


def audit_internal_refs(raw_md: str, audit: AssetAudit) -> None:
    defined = set(LABEL_DEF_RE.findall(raw_md))
    for m in re.finditer(r"^#{1,6}\s+(.+?)(?:\s+\{.*\})?\s*$", raw_md, re.MULTILINE):
        slug = re.sub(r"[^a-z0-9\s-]", "", m.group(1).lower()).strip()
        slug = re.sub(r"\s+", "-", slug)
        if slug:
            defined.add(slug)
    refs = sorted(set(INTERNAL_REF_RE.findall(raw_md)))
    audit.broken_internal_refs = [r for r in refs if r not in defined]


def preprocess_markdown(
    raw_md: str,
    target: str,          # "latex", "pandoc-html", or "raw-html"
    doc_dir: Path,
    figures_dir: Path,
    output_dir: Path,
    placeholder_dir: Path,
    audit: AssetAudit,
) -> str:
    text = raw_md.replace("\r\n", "\n")

    # 1. Replace raw HTML <figure> blocks (nested-safe)
    seen_labels: set = set()
    blocks = extract_top_level_figures(text)
    if blocks:
        rebuilt: List[str] = []
        cursor = 0
        for start, end, block_html in blocks:
            rebuilt.append(text[cursor:start])
            dom = parse_fragment(block_html)
            fig_node = next((c for c in dom.children if c.tag == "figure"), None)
            if fig_node is not None:
                if target == "latex":
                    rebuilt.append(
                        "\n```{=latex}\n"
                        + render_figure_latex(
                            fig_node, doc_dir, figures_dir, placeholder_dir, seen_labels, audit
                        ).strip()
                        + "\n```\n"
                    )
                elif target == "pandoc-html":
                    rebuilt.append(
                        "\n```{=html}\n"
                        + render_figure_html(
                            fig_node, doc_dir, figures_dir, output_dir, audit
                        ).strip()
                        + "\n```\n"
                    )
                else:
                    # Pure Python markdown fallback accepts raw HTML directly
                    rebuilt.append(
                        render_figure_html(
                            fig_node, doc_dir, figures_dir, output_dir, audit
                        )
                    )
            else:
                rebuilt.append(block_html)
            cursor = end
        rebuilt.append(text[cursor:])
        text = "".join(rebuilt)

    # 2. Audit & resolve standard Markdown image links ![alt](path)
    def _replace_md_img(match: re.Match) -> str:
        alt, src = match.group(1), match.group(2)
        audit.referenced_images.append(src)
        resolved, exists = resolve_image_path(src, doc_dir, figures_dir)
        if exists:
            audit.found_images.append(resolved)
            return f"![{alt}]({resolved.as_posix()})"
        audit.missing_images.append((src, resolved))
        ph_path = placeholder_dir / f"placeholder_{Path(src).name}"
        if make_placeholder_png(ph_path, Path(src).name):
            return f"![MISSING: {alt}]({ph_path.as_posix()})"
        return f"**[Missing figure: `{Path(src).name}`]**"

    text = MD_IMG_RE.sub(_replace_md_img, text)

    # 3. Clean reproduction command formatting across all targets
    text = re.sub(
        r"python\s+run_repro\.py\s+--from-phase\s+2\s*&&\s*python\s+generate_report\.py",
        r"`python run_repro.py --from-phase 2 && python generate_report.py`",
        text,
    )

    # 4. Target-specific div & amsmath environment fixes
    if target == "latex":
        # Unwrap $$ around amsmath display environments (prevents nesting error)
        text = ENV_UNWRAP_RE.sub(r"\n\1\n", text)

        def _conv_center(m: re.Match) -> str:
            body = m.group(1).strip()
            return (
                "\n```{=latex}\n\\begin{center}\n```\n\n"
                + body
                + "\n\n```{=latex}\n\\end{center}\n```\n"
            )

        text = re.sub(
            r"^:::\s*center\s*\n(.*?)^:::\s*$",
            _conv_center,
            text,
            flags=re.MULTILINE | re.DOTALL,
        )

        def _conv_list(m: re.Match) -> str:
            body = m.group(1).strip()
            return (
                "\n```{=latex}\n\\begin{hanglist}\n```\n\n"
                + body
                + "\n\n```{=latex}\n\\end{hanglist}\n```\n"
            )

        text = re.sub(
            r"^:::\s*list\s*\n(.*?)^:::\s*$",
            _conv_list,
            text,
            flags=re.MULTILINE | re.DOTALL,
        )
    else:
        def _html_math(m: re.Match) -> str:
            env = m.group(2)
            body = m.group(1)
            if env.startswith("align"):
                body = re.sub(r"\\begin\{align\*?\}", r"\\begin{aligned}", body)
                body = re.sub(r"\\end\{align\*?\}", r"\\end{aligned}", body)
            elif env.startswith("equation"):
                body = re.sub(r"\\begin\{equation\*?\}", "", body)
                body = re.sub(r"\\end\{equation\*?\}", "", body)
            return f"\n$$\n{body.strip()}\n$$\n"

        text = ENV_UNWRAP_RE.sub(_html_math, text)

        if target == "raw-html":
            text = re.sub(
                r"^:::\s*center\s*\n(.*?)^:::\s*$",
                lambda m: f"\n<div class=\"center\">\n\n{m.group(1).strip()}\n\n</div>\n",
                text,
                flags=re.MULTILINE | re.DOTALL,
            )
            text = re.sub(
                r"^:::\s*list\s*\n(.*?)^:::\s*$",
                lambda m: f"\n<div class=\"list\">\n\n{m.group(1).strip()}\n\n</div>\n",
                text,
                flags=re.MULTILINE | re.DOTALL,
            )

    return text


# ---------------------------------------------------------------------------
# Engine detection & PDF compilation
# ---------------------------------------------------------------------------
def detect_latex_engines() -> List[str]:
    return [eng for eng in ("xelatex", "pdflatex", "lualatex", "tectonic") if shutil.which(eng)]


def detect_latex_engine() -> Optional[str]:
    engines = detect_latex_engines()
    return engines[0] if engines else None


def has_weasyprint() -> bool:
    if shutil.which("weasyprint"):
        return True
    try:
        import weasyprint  # noqa: F401

        return True
    except Exception:
        return False


def pick_engine(requested: str) -> str:
    has_pandoc = shutil.which("pandoc") is not None
    latex_eng = detect_latex_engine()
    wp = has_weasyprint()
    has_typst = shutil.which("typst") is not None

    if requested != "auto":
        return requested
    if has_pandoc and latex_eng:
        return "pandoc-latex"
    if has_pandoc and wp:
        return "pandoc-weasyprint"
    if has_pandoc and has_typst:
        return "pandoc-typst"
    if wp:
        return "python-weasyprint"
    return "html-only"


def run_cmd(cmd: List[str], label: str) -> subprocess.CompletedProcess:
    proc = subprocess.run(
        cmd, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        print(f"[ERROR] {label} failed (exit {proc.returncode}):", file=sys.stderr)
        print("  CMD:", " ".join(cmd), file=sys.stderr)
        if proc.stderr.strip():
            print(proc.stderr[-3000:], file=sys.stderr)
        elif proc.stdout.strip():
            print(proc.stdout[-3000:], file=sys.stderr)
    return proc


def read_config_seed(config_path: Path) -> Optional[str]:
    if not config_path.is_file():
        return None
    try:
        import yaml

        data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if isinstance(data, dict) and "random_seed" in data:
            return str(data["random_seed"])
    except Exception:
        m = re.search(
            r"^\s*random_seed\s*:\s*([^\s#]+)",
            config_path.read_text(encoding="utf-8", errors="replace"),
            re.MULTILINE,
        )
        if m:
            return m.group(1)
    return None


def print_audit_summary(
    input_path: Path,
    output_path: Path,
    engine: str,
    audit: AssetAudit,
    figures_dir: Path,
    tables_dir: Path,
) -> None:
    print("\n" + "=" * 68)
    print("DATA2010 Group 7 — Report Build Summary")
    print("=" * 68)
    print(f"Input Markdown : {input_path}")
    print(f"Output Artifact: {output_path}")
    print(f"Engine         : {engine}")
    if audit.seed is not None:
        print(f"Config seed    : {audit.seed}")
    print(f"CSV tables     : {len(audit.table_csvs)} found in {tables_dir}")
    unique_refs = len(set(audit.referenced_images))
    unique_found = len(set(audit.found_images))
    unique_missing = []
    seen_m = set()
    for src, res in audit.missing_images:
        if src not in seen_m:
            seen_m.add(src)
            unique_missing.append((src, res))
    print(f"Figures linked : {unique_found}/{unique_refs} resolved")
    if unique_missing:
        print("Missing figures (placeholder inserted unless --strict):")
        for src, res in unique_missing:
            print(f"  - {src}  (looked in {res})")
    if audit.unused_figures:
        print(f"Unreferenced PNGs in {figures_dir}:")
        for uf in audit.unused_figures:
            print(f"  - {uf.name}")
    if audit.broken_internal_refs:
        print(
            "Note — unresolved internal #anchors (check table/figure labels): "
            + ", ".join(audit.broken_internal_refs)
        )
    if output_path.is_file():
        size_kb = output_path.stat().st_size / 1024
        print(f"Artifact size  : {size_kb:,.1f} KB")
    print("=" * 68 + "\n")


# ---------------------------------------------------------------------------
# Main CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Regenerate the DATA2010 Group 7 PDF report from docs/data2010_group_7_final_report.md."
    )
    p.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="Source Markdown report (default: docs/data2010_group_7_final_report.md)",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Destination PDF path (default: docs/DATA2010_Group7__Final_Report.pdf)",
    )
    p.add_argument(
        "--figures-dir",
        type=Path,
        default=DEFAULT_FIGURES_DIR,
        help="Fallback directory containing PNG figures (default: reports/figures)",
    )
    p.add_argument(
        "--tables-dir",
        type=Path,
        default=DEFAULT_TABLES_DIR,
        help="Directory audited for live CSV tables (default: reports/tables)",
    )
    p.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG,
        help="Pipeline YAML config file (default: config/config.yaml)",
    )
    p.add_argument(
        "--engine",
        choices=[
            "auto",
            "pandoc-latex",
            "pandoc-weasyprint",
            "pandoc-typst",
            "python-weasyprint",
            "html-only",
        ],
        default="auto",
        help="PDF compilation engine (default: auto-detect best available)",
    )
    p.add_argument(
        "--emit-tex",
        action="store_true",
        help="Also save the preprocessed .tex source next to the output PDF (pandoc-latex).",
    )
    p.add_argument(
        "--emit-html",
        action="store_true",
        help="Also save the compiled standalone HTML next to the output PDF.",
    )
    p.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero if any referenced figure file is missing.",
    )
    p.add_argument(
        "--check-only",
        action="store_true",
        help="Audit paths, figures, tables, and anchors without generating the PDF.",
    )
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    input_path = args.input.resolve()
    output_path = args.output.resolve()
    figures_dir = args.figures_dir.resolve()
    tables_dir = args.tables_dir.resolve()
    doc_dir = input_path.parent
    output_dir = output_path.parent

    if not input_path.is_file():
        print(f"[ERROR] Source Markdown not found: {input_path}", file=sys.stderr)
        return 1

    raw_md = input_path.read_text(encoding="utf-8")
    engine = pick_engine(args.engine)
    audit = AssetAudit()
    audit.seed = read_config_seed(args.config.resolve())
    if tables_dir.is_dir():
        audit.table_csvs = sorted(tables_dir.glob("*.csv"))
    audit_internal_refs(raw_md, audit)

    output_dir.mkdir(parents=True, exist_ok=True)
    resource_path = os.pathsep.join([str(doc_dir), str(figures_dir), str(REPO_ROOT)])

    with tempfile.TemporaryDirectory(prefix="data2010_report_") as tmp:
        tmp_dir = Path(tmp)
        placeholder_dir = tmp_dir / "placeholders"
        placeholder_dir.mkdir()

        if engine == "pandoc-latex":
            target = "latex"
        elif engine in ("pandoc-weasyprint", "pandoc-typst"):
            target = "pandoc-html"
        else:
            target = "raw-html"

        processed_md = preprocess_markdown(
            raw_md=raw_md,
            target=target,
            doc_dir=doc_dir,
            figures_dir=figures_dir,
            output_dir=output_dir,
            placeholder_dir=placeholder_dir,
            audit=audit,
        )

        if figures_dir.is_dir():
            used_names = {p.name for p in audit.found_images}
            audit.unused_figures = sorted(
                p for p in figures_dir.glob("*.png") if p.name not in used_names
            )

        if args.strict and audit.missing_images:
            print_audit_summary(input_path, output_path, engine, audit, figures_dir, tables_dir)
            print("[ERROR] --strict enabled and referenced figure(s) are missing.", file=sys.stderr)
            return 2

        if args.check_only:
            print_audit_summary(input_path, output_path, engine, audit, figures_dir, tables_dir)
            return 0

        md_path = tmp_dir / "preprocessed.md"
        md_path.write_text(processed_md, encoding="utf-8")

        latex_succeeded = False
        if engine == "pandoc-latex":
            latex_engines = detect_latex_engines()
            if not shutil.which("pandoc") or not latex_engines:
                print(
                    "[ERROR] pandoc-latex requires both 'pandoc' and a LaTeX engine "
                    "(xelatex, pdflatex, lualatex, or tectonic).",
                    file=sys.stderr,
                )
                return 1
            header_path = tmp_dir / "header.tex"
            header_path.write_text(LATEX_HEADER, encoding="utf-8")
            base_cmd = [
                "pandoc",
                str(md_path),
                "--from=markdown+tex_math_dollars+raw_tex+raw_attribute+fenced_divs+bracketed_spans+simple_tables+pipe_tables+table_captions",
                f"--resource-path={resource_path}",
                "--standalone",
                "--number-sections",
                f"--include-in-header={header_path}",
            ]
            if args.emit_tex:
                tex_out = output_path.with_suffix(".tex")
                tex_res = run_cmd(base_cmd + ["-t", "latex", "-o", str(tex_out)], "pandoc -> LaTeX")
                if tex_res.returncode == 0:
                    print(f"[OK] Saved LaTeX source: {tex_out}")

            last_rc = 1
            for latex_eng in latex_engines:
                pdf_cmd = base_cmd + [f"--pdf-engine={latex_eng}", "-o", str(output_path)]
                res = run_cmd(pdf_cmd, f"pandoc + {latex_eng}")
                if res.returncode == 0:
                    engine = f"pandoc-{latex_eng}"
                    latex_succeeded = True
                    break
                last_rc = res.returncode
                print(f"[WARN] Engine '{latex_eng}' failed; trying next available engine...", file=sys.stderr)

            if not latex_succeeded:
                if args.engine == "auto" and has_weasyprint():
                    print("[WARN] All LaTeX engines failed; falling back to pandoc-weasyprint.", file=sys.stderr)
                    # Re-preprocess for HTML target before running WeasyPrint
                    audit = AssetAudit(
                        seed=audit.seed,
                        table_csvs=audit.table_csvs,
                        broken_internal_refs=audit.broken_internal_refs,
                    )
                    processed_md = preprocess_markdown(
                        raw_md=raw_md,
                        target="pandoc-html",
                        doc_dir=doc_dir,
                        figures_dir=figures_dir,
                        output_dir=output_dir,
                        placeholder_dir=placeholder_dir,
                        audit=audit,
                    )
                    if figures_dir.is_dir():
                        used_names = {p.name for p in audit.found_images}
                        audit.unused_figures = sorted(
                            p for p in figures_dir.glob("*.png") if p.name not in used_names
                        )
                    md_path.write_text(processed_md, encoding="utf-8")
                    engine = "pandoc-weasyprint"
                else:
                    return last_rc

        if engine == "pandoc-weasyprint":
            if not shutil.which("pandoc"):
                print("[ERROR] 'pandoc' is not installed on PATH.", file=sys.stderr)
                return 1
            css_path = tmp_dir / "report.css"
            css_path.write_text(HTML_PRINT_CSS, encoding="utf-8")
            html_out = (
                output_path.with_suffix(".html")
                if args.emit_html
                else tmp_dir / "report.html"
            )
            html_cmd = [
                "pandoc",
                str(md_path),
                "--from=markdown+tex_math_dollars+raw_html+raw_attribute+fenced_divs+bracketed_spans+simple_tables+pipe_tables+table_captions",
                "--to=html5",
                "--standalone",
                "--number-sections",
                "--mathml",
                f"--css={css_path}",
                "--metadata",
                "title=DATA2010 Group 7 — Final Project Report",
                "-o",
                str(html_out),
            ]
            res = run_cmd(html_cmd, "pandoc -> HTML5")
            if res.returncode != 0:
                return res.returncode
            if args.emit_html:
                print(f"[OK] Saved HTML source: {html_out}")

            if shutil.which("weasyprint"):
                wp_res = run_cmd(["weasyprint", str(html_out), str(output_path)], "weasyprint")
                if wp_res.returncode != 0:
                    return wp_res.returncode
            else:
                from weasyprint import HTML

                HTML(filename=str(html_out), base_url=str(output_dir)).write_pdf(str(output_path))

        elif engine == "pandoc-typst":
            if not shutil.which("pandoc") or not shutil.which("typst"):
                print("[ERROR] pandoc-typst requires both 'pandoc' and 'typst'.", file=sys.stderr)
                return 1
            cmd = [
                "pandoc",
                str(md_path),
                f"--resource-path={resource_path}",
                "--pdf-engine=typst",
                "--number-sections",
                "-o",
                str(output_path),
            ]
            res = run_cmd(cmd, "pandoc + typst")
            if res.returncode != 0:
                return res.returncode

        elif engine in ("python-weasyprint", "html-only"):
            try:
                import markdown as md_lib

                body_html = md_lib.markdown(
                    processed_md,
                    extensions=["tables", "fenced_code", "attr_list", "sane_lists"],
                )
            except ImportError:
                body_html = f"<pre>{html_lib.escape(processed_md)}</pre>"
            full_html = (
                "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
                "<title>DATA2010 Group 7 — Final Project Report</title>"
                f"<style>{HTML_PRINT_CSS}</style></head><body>{body_html}</body></html>"
            )
            html_out = (
                output_path.with_suffix(".html")
                if (args.emit_html or engine == "html-only")
                else tmp_dir / "report.html"
            )
            html_out.write_text(full_html, encoding="utf-8")
            if engine == "html-only":
                print(
                    "[WARN] Neither pandoc nor weasyprint was found. "
                    f"Saved print-ready HTML to {html_out}. "
                    "Install pandoc + MiKTeX/TeX Live (or weasyprint) to export PDF directly."
                )
                print_audit_summary(input_path, html_out, engine, audit, figures_dir, tables_dir)
                return 0
            if shutil.which("weasyprint"):
                wp_res = run_cmd(["weasyprint", str(html_out), str(output_path)], "weasyprint")
                if wp_res.returncode != 0:
                    return wp_res.returncode
            else:
                from weasyprint import HTML

                HTML(filename=str(html_out), base_url=str(output_dir)).write_pdf(str(output_path))
            if args.emit_html:
                print(f"[OK] Saved HTML source: {html_out}")

    print_audit_summary(input_path, output_path, engine, audit, figures_dir, tables_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
