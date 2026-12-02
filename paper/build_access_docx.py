"""Builds paper/aev_mars_access.docx from paper/aev_mars_ieee.tex inside the official IEEE Access Word template.

Usage (from the project root):  python paper/build_access_docx.py
Inputs : paper/aev_mars_ieee.tex, paper/references.bib, paper/Access_Word_Template.docx, paper_numbers.json
Outputs: paper/aev_mars_access.docx, paper/access_fig1_pipeline.png, paper/access_fig2_risk_coverage.png

Every sentence and number comes from the .tex, so edit the .tex and rerun this script rather than editing numbers in Word.
IEEE Access conventions applied: "Fig." everywhere, Roman section and table numbers, citations numbered by first use,
equations as native Word equations, references in IEEE style.
"""
import copy
import json
import re
import sys
from pathlib import Path

import docx
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor

ROOT = Path(__file__).resolve().parent.parent
PAPER = ROOT / "paper"
TEX = PAPER / "aev_mars_ieee.tex"
BIB = PAPER / "references.bib"
TPL = PAPER / "Access_Word_Template.docx"
OUT = PAPER / "aev_mars_access.docx"
FIG1 = PAPER / "access_fig1_pipeline.png"
FIG2 = PAPER / "access_fig2_risk_coverage.png"
FIG3 = PAPER / "access_fig3_auroc.png"
FIG3_PDF = PAPER / "fig_auroc.pdf"  # the same figure for the LaTeX version
FIGS = {"fig:pipeline": FIG1, "fig:rc": FIG2, "fig:auroc": FIG3}
SHORT_TITLE = "Prune Explanations, Do Not Block Verdicts"
YEAR = "2026"
RED = RGBColor(0xC0, 0x00, 0x00)
COL_W = 3.45  # inches, one IEEE Access column
WARN = []


# ----------------------------------------------------------------------------------------------- figures
def draw_figures():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    plt.rcParams.update({"font.family": "Arial", "font.size": 8})

    # Fig. 1: pipeline, one column wide, line art at 600 dpi
    fig, ax = plt.subplots(figsize=(COL_W, 2.55))
    ax.set_xlim(0, 10.2)
    ax.set_ylim(-5.0, 0.75)
    ax.axis("off")
    W, H = 2.0, 0.95

    def box(x, y, text, w=W, style="-", lw=0.8, color="black"):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - H / 2), w, H, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fill=False, linestyle=style, linewidth=lw, edgecolor=color))
        ax.text(x, y, text, ha="center", va="center", fontsize=7.5, color="black", linespacing=1.1)

    def arrow(p, q, style="-", color="black", lw=0.8, label=None, lx=0.0, ly=0.0, ha="left"):
        ax.annotate("", xy=q, xytext=p, arrowprops=dict(arrowstyle="-|>", mutation_scale=7, linestyle=style,
                                                        color=color, lw=lw, shrinkA=0, shrinkB=0))
        if label:
            ax.text((p[0] + q[0]) / 2 + lx, (p[1] + q[1]) / 2 + ly, label, fontsize=7, ha=ha, va="center", color=color)

    xs = [1.05, 3.75, 6.45, 9.15]
    box(xs[0], 0, "Claim")
    box(xs[1], 0, "Decomposer\n(LLM)")
    box(xs[2], 0, "Hybrid\nretrieval (1)")
    box(xs[3], 0, "Utility filter\n(2)")
    box(xs[3], -2.1, "Verifier\n(LLM)")
    box(xs[2], -2.1, "Critic (LLM)\nc\u00d71.2 or \u00d70.8")
    box(xs[1], -2.1, "NLI gate\n(3)")
    red, blue = "#a00000", "#1f4e79"
    box(1.75, -4.35, "Block: answer NEI\nif g < 0.5 or c < 0.5", w=3.4, style="--", color=red)
    box(7.05, -4.35, "Prune: keep the verdict,\ndrop unsupported sentences", w=5.0, lw=1.6, color=blue)
    for a, b in ((0, 1), (1, 2), (2, 3)):
        arrow((xs[a] + W / 2, 0), (xs[b] - W / 2, 0))
    arrow((xs[3], -H / 2), (xs[3], -2.1 + H / 2), label="\u22645 passages", lx=0.12)
    arrow((xs[3] - W / 2, -2.1), (xs[2] + W / 2, -2.1))
    arrow((xs[2] - W / 2, -2.1), (xs[1] + W / 2, -2.1))
    arrow((xs[2], -2.1 + H / 2), (xs[2], -H / 2), style="--", label="disagree:\ntop 15", lx=0.12)
    arrow((xs[1] - 0.25, -2.1 - H / 2), (1.75, -4.35 + H / 2), style="--", color=red, label="original", lx=-0.15, ha="right")
    arrow((xs[1] + 0.25, -2.1 - H / 2), (7.05, -4.35 + H / 2), color=blue, lw=1.6, label="proposed", lx=0.2)
    fig.tight_layout(pad=0.05)
    fig.savefig(FIG1, dpi=600)
    plt.close(fig)

    # Fig. 2: risk-coverage, one column wide, panels stacked, 300 dpi
    rc = json.loads((ROOT / "paper_numbers.json").read_text(encoding="utf-8"))["risk_coverage"]
    fig, axes = plt.subplots(2, 1, figsize=(COL_W, 4.3), sharex=True)
    for ax, (name, v) in zip(axes, rc.items()):
        for key, style, color, label in (("conf", "-", "#1f4e79", "ranked by the method's own confidence"),
                                         ("g", "--", "#c55a11", "ranked by explanation grounding")):
            xs_, ys_ = zip(*v[key])
            ax.plot(xs_, ys_, style, color=color, linewidth=1.2, label=label)
        ax.set_title(f"{name} (unseen PubHealth claims)", fontsize=8)
        ax.set_ylabel("Accuracy of kept answers", fontsize=8)
        ax.grid(alpha=0.3)
        ax.tick_params(labelsize=8)
    axes[1].set_xlabel("Share of SUPPORT/REFUTE answers kept", fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=7.5, loc="upper center", ncol=1, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.savefig(FIG2, dpi=300)
    plt.close(fig)

    # Fig. 3: grounding AUROC with 95% intervals, by run and checker (journal_numbers.json)
    jn = json.loads((ROOT / "journal_numbers.json").read_text(encoding="utf-8"))
    st = jn["stronger"]

    def three(key):
        return {"Small gate": st[key]["auroc_gate"], "Large NLI": st[key]["auroc_s1_mean"], "MiniCheck": st[key]["auroc_s2_mean"]}

    def gate_only(tag):
        h = jn[tag]["H3"]
        return {"Small gate": {"pooled": h["pooled_auroc_g_mean"], "ci": h["pooled_auroc_ci"]}}

    rows = [("PubHealth, Qwen-7B*", three("confirm")), ("Climate-FEVER, Qwen-7B*", gate_only("climate")),
            ("PubHealth, Mistral-7B*", three("model2")), ("PubHealth, Qwen-14B*", gate_only("model3")),
            ("PubHealth, Qwen-32B*", gate_only("model4")), ("PubHealth, Gemini-H*", gate_only("model7")),
            ("PubHealth, v3", three("pubhealth")), ("Climate-FEVER, v3", three("climate_fever")), ("SciFact, v3", three("scifact"))]
    styles = {"Small gate": ("o", "black", -0.22), "Large NLI": ("s", "#1f4e79", 0.0), "MiniCheck": ("^", "#c55a11", 0.22)}
    fig, ax = plt.subplots(figsize=(COL_W, 3.9))
    for k, (name, vals) in enumerate(rows):
        y = len(rows) - 1 - k
        for checker, v in vals.items():
            mk, col, off = styles[checker]
            ax.errorbar(v["pooled"], y + off, xerr=[[v["pooled"] - v["ci"][0]], [v["ci"][1] - v["pooled"]]], fmt=mk, color=col,
                        markersize=3.5, elinewidth=0.9, capsize=1.5, label=checker if k == 0 else None)
    ax.axvline(0.5, linestyle="--", color="grey", linewidth=0.8)
    ax.axvline(0.65, linestyle=":", color="grey", linewidth=1.0)
    ax.axhline(len(rows) - 6.5, color="lightgrey", linewidth=0.6)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7.5)
    ax.set_xlim(0.28, 0.72)
    ax.set_xlabel("AUROC of grounding for a correct verdict", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.45, 1.13), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(FIG3, dpi=300)
    fig.savefig(FIG3_PDF)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- tex helpers
def strip_comments(text):
    out = []
    for line in text.splitlines():
        if line.lstrip().startswith("%"):
            continue
        out.append(re.split(r"(?<!\\)%", line)[0])
    return "\n".join(out)


def group(s, i):
    """s[i:] starts (after optional spaces) with '{'; returns (content, index after the closing brace)."""
    while s[i] in " \n":
        i += 1
    assert s[i] == "{", s[i:i + 40]
    depth, j = 0, i
    while True:
        if s[j] == "\\":
            j += 2
            continue
        if s[j] == "{":
            depth += 1
        elif s[j] == "}":
            depth -= 1
            if depth == 0:
                return s[i + 1:j], j + 1
        j += 1


def opt(s, i):
    """Skips an optional [..] argument."""
    while i < len(s) and s[i] == " ":
        i += 1
    if i < len(s) and s[i] == "[":
        return s.index("]", i) + 1
    return i


def roman(n):
    vals = [(10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")]
    out = ""
    for v, r in vals:
        while n >= v:
            out += r
            n -= v
    return out


# ----------------------------------------------------------------------------------------------- inline conversion
GREEK = {"Delta": ("\u0394", False), "kappa": ("\u03ba", True), "tau": ("\u03c4", True), "S": ("\u00a7", False),
         "dagger": ("\u2020", False), "ddagger": ("\u2021", False), "le": ("\u2264", False), "ge": ("\u2265", False),
         "times": ("\u00d7", False), "neq": ("\u2260", False), "in": ("\u2208", False), "Rightarrow": ("\u21d2", False)}
BINARY = {"=": "=", "<": "<", ">": ">", "\u2264": "\u2264", "\u2265": "\u2265", "\u2260": "\u2260", "\u00d7": "\u00d7"}


def run(text, **kw):
    r = {"t": text, "b": False, "i": False, "mono": False, "red": False, "va": None}
    r.update(kw)
    return r


def math_runs(s, base):
    runs = []
    i = 0
    prev_operand = False

    def add(text, **kw):
        st = dict(base)
        st.update(kw)
        runs.append(run(text, **{k: st[k] for k in ("b", "i", "mono", "red", "va")}))

    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)|\\(.)", s[i:])
            name = m.group(1) or m.group(2)
            i += m.end()
            if name in GREEK:
                ch, ital = GREEK[name]
                if ch in BINARY:
                    add(f" {ch} ", i=False)
                    prev_operand = False
                else:
                    add(ch, i=ital)
                    prev_operand = True
            elif name in ("mathbf", "mathrm", "text"):
                arg, i = group(s, i)
                add(arg, b=(name == "mathbf"), i=False)
                prev_operand = True
            elif name == "hat":
                arg, i = group(s, i)
                add(arg + "\u0302", i=True)
                prev_operand = True
            elif name == ",":
                add("\u2009", i=False)
            else:
                WARN.append(f"math command \\{name}")
                add(name, i=False)
        elif c in "^_":
            i += 1
            if s[i] == "{":
                arg, i = group(s, i)
            else:
                arg, i = s[i], i + 1
            sub = math_runs(arg, dict(base, va="superscript" if c == "^" else "subscript"))
            runs.extend(sub)
        elif c.isalpha():
            add(c, i=True)
            prev_operand = True
            i += 1
        elif c in "-+":
            if prev_operand:
                add(f" {'\u2212' if c == '-' else '+'} ", i=False)
            else:
                add("\u2212" if c == "-" else "+", i=False)
            prev_operand = False
            i += 1
        elif c in BINARY:
            add(f" {c} ", i=False)
            prev_operand = False
            i += 1
        elif c in " {}":
            i += 1
        else:
            add(c, i=False)
            prev_operand = c not in "([,"
            i += 1
    return runs


class Ctx:
    refs = {}
    cite_num = {}


def cite_text(keys):
    nums = sorted(Ctx.cite_num[k.strip()] for k in keys.split(","))
    parts, i = [], 0
    while i < len(nums):
        j = i
        while j + 1 < len(nums) and nums[j + 1] == nums[j] + 1:
            j += 1
        if j - i >= 2:
            parts.append(f"[{nums[i]}]\u2013[{nums[j]}]")
        else:
            parts.extend(f"[{n}]" for n in nums[i:j + 1])
        i = j + 1
    return ", ".join(parts)


def inline(s, st=None):
    st = st or {"b": False, "i": False, "mono": False, "red": False, "va": None}
    runs, buf = [], []

    def flush():
        if buf:
            runs.append(run("".join(buf), **st))
            buf.clear()

    i = 0
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+)\*?|\\(.)", s[i:])
            name = m.group(1) or m.group(2)
            i += m.end()
            if name in ("textbf", "emph", "texttt", "textit", "todo"):
                arg, i = group(s, i)
                flush()
                st2 = dict(st)
                st2.update({"textbf": {"b": True}, "emph": {"i": not st["i"]}, "textit": {"i": True},
                            "texttt": {"mono": True}, "todo": {"red": True}}[name])
                inner = inline(arg, st2)
                if name == "todo":
                    inner = [run("[", **st2)] + inner + [run("]", **st2)]
                runs.extend(inner)
            elif name == "IEEEPARstart":
                a, i = group(s, i)
                b, i = group(s, i)
                buf.append(a + b)
            elif name == "cite":
                arg, i = group(s, i)
                buf.append(cite_text(arg))
            elif name in ("ref", "eqref"):
                arg, i = group(s, i)
                if arg not in Ctx.refs:
                    WARN.append(f"undefined ref {arg}")
                val = Ctx.refs.get(arg, "??")
                buf.append(f"({val})" if name == "eqref" else val)
            elif name == "ldots":
                buf.append("\u2026")
            elif name in ("%", "&", "#", "_", "$"):
                buf.append(name)
            elif name == ",":
                buf.append("\u2009")
            elif name in (" ", "\\"):
                buf.append(" ")
            elif name in ("centering", "footnotesize", "small", "noindent"):
                pass
            else:
                WARN.append(f"text command \\{name}")
        elif c == "$":
            j = s.index("$", i + 1)
            flush()
            runs.extend(math_runs(s[i + 1:j], st))
            i = j + 1
        elif s.startswith("``", i):
            buf.append("\u201c")
            i += 2
        elif s.startswith("''", i):
            buf.append("\u201d")
            i += 2
        elif c == "`":
            buf.append("\u2018")
            i += 1
        elif c == "'":
            buf.append("\u2019")
            i += 1
        elif c == "~":
            buf.append("\u00a0")
            i += 1
        elif c in "{}":
            i += 1
        elif c == "\n":
            buf.append(" ")
            i += 1
        else:
            buf.append(c)
            i += 1
    flush()
    # collapse whitespace across runs
    out, prev_space = [], True
    for r in runs:
        t = re.sub(r"[ \t]+", " ", r["t"])
        if prev_space and t.startswith(" "):
            t = t[1:]
        if t:
            prev_space = t.endswith(" ")
            out.append(dict(r, t=t))
    if out:
        out[-1]["t"] = out[-1]["t"].rstrip()
    return out


# ----------------------------------------------------------------------------------------------- block parsing
def parse_blocks(body):
    blocks, i, para = [], 0, []
    after_eq = False

    def end_para():
        nonlocal after_eq
        text = " ".join(x.strip() for x in para).strip()
        if text:
            blocks.append({"kind": "p", "text": text, "cont": after_eq})
        para.clear()
        after_eq = False

    lines = body.split("\n")
    k = 0
    while k < len(lines):
        line = lines[k]
        st = line.strip()
        if not st:
            end_para()
            k += 1
            continue
        m = re.match(r"\\(section|subsection)(\*?)\{(.*)\}\s*$", st)
        if m:
            end_para()
            blocks.append({"kind": m.group(1), "star": bool(m.group(2)), "text": m.group(3)})
            k += 1
            continue
        if st.startswith("\\label{"):
            k += 1
            continue
        m = re.match(r"\\begin\{(itemize|enumerate|table\*?|figure\*?|equation|IEEEbiographynophoto)\}", st)
        if m:
            env = m.group(1)
            if env != "equation":
                end_para()
            depth, chunk = 0, []
            while True:
                chunk.append(lines[k])
                depth += lines[k].count("\\begin{" + env + "}") - lines[k].count("\\end{" + env + "}")
                k += 1
                if depth == 0:
                    break
            text = "\n".join(chunk)
            if env == "equation":
                end_para()
                lab = re.search(r"\\label\{([^}]+)\}", text).group(1)
                blocks.append({"kind": "eq", "label": lab})
                after_eq = True
            else:
                blocks.append({"kind": env.rstrip("*"), "raw": text})
            continue
        para.append(line)
        k += 1
    end_para()
    return blocks


def number_objects(body):
    refs, sec, sub, tab, fig, eq = {}, 0, 0, 0, 0, 0
    current = None
    for m in re.finditer(r"\\(section|subsection)(\*?)\{|\\begin\{(table|figure|equation)\*?\}|\\label\{([^}]+)\}", body):
        if m.group(1) == "section":
            if not m.group(2):
                sec += 1
                sub = 0
                current = roman(sec)
            else:
                current = None
        elif m.group(1) == "subsection":
            sub += 1
            current = f"{roman(sec)}-{chr(64 + sub)}"
        elif m.group(3) == "table":
            tab += 1
            current = roman(tab)
        elif m.group(3) == "figure":
            fig += 1
            current = str(fig)
        elif m.group(3) == "equation":
            eq += 1
            current = str(eq)
        elif m.group(4):
            refs[m.group(4)] = current
    return refs


# ----------------------------------------------------------------------------------------------- bibliography
ACCENTS = {r'{\"u}': "\u00fc", r'{\"a}': "\u00e4", r'{\"o}': "\u00f6", r"\&": "&"}


def clean_bib(s):
    for k, v in ACCENTS.items():
        s = s.replace(k, v)
    s = s.replace("{", "").replace("}", "").replace("--", "\u2013")
    s = re.sub(r"\\url", "", s)
    return re.sub(r"\s+", " ", s).strip()


def parse_bib(text):
    entries = {}
    for m in re.finditer(r"@(\w+)\{([^,]+),(.*?)\n\}", text, re.S):
        fields = {}
        for f in re.finditer(r"(\w+)\s*=\s*\{(.*?)\}\s*,?\s*$", m.group(3), re.M | re.S):
            fields[f.group(1).lower()] = f.group(2)
        entries[m.group(2).strip()] = {"type": m.group(1).lower(), **fields}
    return entries


def initials(name):
    name = clean_bib(name)
    if name.startswith("Qwen"):
        return name
    parts = name.split()
    particles = []
    while len(parts) > 2 and parts[-2][0].islower():
        particles.insert(0, parts.pop(-2))
    last = parts[-1]
    firsts = parts[:-1]

    def ini(p):
        return "-".join(x[0].upper() + "." for x in p.split("-")) if not p.endswith(".") else p

    return " ".join([ini(p) for p in firsts] + particles + [last])


def authors(raw):
    names = [a.strip() for a in raw.replace("\n", " ").split(" and ")]
    etal = names[-1] == "others"
    names = [n for n in names if n != "others"]
    if etal or len(names) > 6:
        return initials(names[0]) + " et al."
    names = [initials(n) for n in names]
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return ", ".join(names[:-1]) + ", and " + names[-1]


def ref_runs(e):
    a = authors(e["author"])
    title = clean_bib(e["title"])
    t, R = e["type"], []
    R.append(run(f"{a}, \u201c{title},\u201d "))
    if t == "article":
        R.append(run(clean_bib(e["journal"]), i=True))
        tail = []
        for key, lab in (("volume", "vol."), ("number", "no."), ("pages", "pp.")):
            if key in e:
                tail.append(f"{lab} {clean_bib(e[key])}")
        tail.append(e["year"])
        R.append(run(", " + ", ".join(tail)))
    elif t == "inproceedings":
        R.append(run("in "))
        R.append(run(clean_bib(e["booktitle"]), i=True))
        tail = []
        if "volume" in e:
            tail.append(f"vol. {e['volume']}")
        tail.append(e["year"])
        if "pages" in e:
            tail.append(f"pp. {clean_bib(e['pages'])}")
        R.append(run(", " + ", ".join(tail)))
    elif t == "book":
        R = [run(f"{a}, "), run(title, i=True),
             run(f". {clean_bib(e.get('address', ''))}: {clean_bib(e['publisher'])}, {e['year']}")]
    elif t == "misc":
        how = clean_bib(e.get("howpublished", ""))
        if "url" in e:
            R.append(run(f"{how}. {clean_bib(e.get('note', ''))}. [Online]. Available: {e['url'].strip()}"))
            return R
        R.append(run(f"{e.get('year', '')}, {how}" if e.get("year") else how))
    if "doi" in e:
        R.append(run(f", doi: {e['doi'].strip()}"))
    R.append(run("."))
    return R


# ----------------------------------------------------------------------------------------------- docx writing
def add_runs(p, runs, size=None):
    for r in runs:
        rr = p.add_run(r["t"])
        rr.bold = r["b"] or None
        rr.italic = r["i"] or None
        if r["mono"]:
            rr.font.name = "Courier New"
        if r["red"]:
            rr.font.color.rgb = RED
        if r["va"] == "superscript":
            rr.font.superscript = True
        elif r["va"] == "subscript":
            rr.font.subscript = True
        if size:
            rr.font.size = Pt(size)


def set_no_numbering(p):
    pPr = p._p.get_or_add_pPr()
    numPr = OxmlElement("w:numPr")
    ilvl = OxmlElement("w:ilvl")
    ilvl.set(qn("w:val"), "0")
    numId = OxmlElement("w:numId")
    numId.set(qn("w:val"), "0")
    numPr.append(ilvl)
    numPr.append(numId)
    pPr.append(numPr)


M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"


def m_r(text, upright=False, bold=False):
    sty = '<m:rPr><m:sty m:val="{}"/></m:rPr>'.format("b" if bold else "p") if (upright or bold) else ""
    text = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    return f'{sty_wrap(sty)}<m:t xml:space="preserve">{text}</m:t></m:r>'


def sty_wrap(sty):
    return f'<m:r>{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr>'


def m_f(num, den):
    return f"<m:f><m:num>{num}</m:num><m:den>{den}</m:den></m:f>"


def m_sub(base, sub):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{sub}</m:sub></m:sSub>"


def m_d(inner, beg="(", end=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{inner}</m:e></m:d>'


def m_func(name_xml, arg):
    return f"<m:func><m:fName>{name_xml}</m:fName><m:e>{arg}</m:e></m:func>"


def m_limlow(base, lim):
    return f"<m:limLow><m:e>{base}</m:e><m:lim>{lim}</m:lim></m:limLow>"


def equation_xml(label):
    up = lambda t: m_r(t, upright=True)
    if label == "eq:hybrid":
        bm = up("BM25")
        qd = m_d(m_r("q") + up(",") + m_r("d"))
        qd2 = m_d(m_r("q") + up(",") + m_r("d") + up("\u2032"))
        num = bm + qd
        den = m_func(m_limlow(up("max"), m_r("d") + up("\u2032")), bm + qd2)
        cos = m_func(up("cos"), m_d(m_sub(m_r("e", bold=True), m_r("q")) + up(",") + m_sub(m_r("e", bold=True), m_r("d"))))
        body = m_r("s") + m_d(m_r("q") + up(",") + m_r("d")) + up("=0.4") + m_f(num, den) + up("+0.6") + cos
    elif label == "eq:tau":
        body = m_r("\u03c4") + up("=0.5+0.1") + m_r("k") + up("/3")
    elif label == "eq:support":
        lim = m_r("w") + up("\u2208") + m_r("W") + m_d(m_r("E"))
        p = m_sub(m_r("P"), up("ent"))
        body = m_func(m_limlow(up("max"), lim), p + m_d(m_r("w") + up("\u21d2") + m_r("r"))) + up("\u22650.5")
    elif label == "eq:block":
        yhat = f'<m:acc><m:accPr><m:chr m:val="\u0302"/></m:accPr><m:e>{m_r("y")}</m:e></m:acc>'
        # Same rule as the .tex, NEI if (g < 0.5) or (y != NEI and c < 0.5), split into rows to fit one column
        rows = [(up("NEI,"), up("\u2003if ") + m_r("g") + up("<0.5,")),
                (up("NEI,"), up("\u2003if ") + m_r("y") + up("\u2260NEI and ") + m_r("c") + up("<0.5,")),
                (m_r("y") + up(","), up("\u2003otherwise."))]
        mrs = "".join(f"<m:mr><m:e>{a}</m:e><m:e>{b}</m:e></m:mr>" for a, b in rows)
        matrix = ('<m:m><m:mPr><m:mcs><m:mc><m:mcPr><m:count m:val="2"/><m:mcJc m:val="left"/></m:mcPr></m:mc>'
                  f'</m:mcs></m:mPr>{mrs}</m:m>')
        body = yhat + up("=") + m_d(matrix, beg="{", end="")
    else:
        raise ValueError(label)
    return parse_xml(f'<m:oMathPara xmlns:m="{M_NS}" xmlns:w="{W_NS}"><m:oMath>{body}</m:oMath></m:oMathPara>')


def cell_border(cell, edge, val="single", sz=6):
    tcPr = cell._tc.get_or_add_tcPr()
    borders = tcPr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tcPr.append(borders)
    el = OxmlElement(f"w:{edge}")
    el.set(qn("w:val"), val)
    el.set(qn("w:sz"), str(sz))
    el.set(qn("w:space"), "0")
    el.set(qn("w:color"), "000000")
    borders.append(el)


def text_len(cell_tex):
    return len("".join(r["t"] for r in inline(cell_tex)))


def column_widths(rows, aligns, size):
    """Natural width of each column (inches) from its longest single-span cell, shrunk to fit one column.
    When shrinking, every column keeps at least the width of its longest word, and the slack above that is cut
    in proportion, so no column is squeezed into broken words."""
    per_char = 0.0072 * size  # average Times New Roman glyph width at this size, in inches
    pad = 0.09
    nat, low = [0.0] * len(aligns), [0.0] * len(aligns)
    for cells in rows:
        ci = 0
        for text, span in cells:
            if span == 1:
                t = "".join(r["t"] for r in inline(text))
                nat[ci] = max(nat[ci], len(t) * per_char + pad)
                low[ci] = max(low[ci], max((len(w) for w in t.split()), default=0) * per_char + pad)
            ci += span
    if "p" in aligns:  # a paragraph column takes whatever the others leave
        k = aligns.index("p")
        rest = sum(w for i, w in enumerate(nat) if i != k)
        nat[k] = max(1.0, COL_W - rest)
        low[k] = min(low[k], nat[k])
    total = sum(nat)
    if total > COL_W:
        slack = sum(n - l for n, l in zip(nat, low))
        excess = total - COL_W
        if slack >= excess:
            nat = [n - (n - l) * excess / slack for n, l in zip(nat, low)]
        else:  # even the longest words do not fit: scale everything
            nat = [l * COL_W / sum(low) for l in low]
    return nat


def fix_table_layout(table, widths):
    tbl = table._tbl
    tblPr = tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tblPr.append(layout)
    tblW = tblPr.find(qn("w:tblW"))
    if tblW is None:
        tblW = OxmlElement("w:tblW")
        tblPr.append(tblW)
    tblW.set(qn("w:type"), "dxa")
    tblW.set(qn("w:w"), str(int(sum(widths) * 1440)))
    mar = OxmlElement("w:tblCellMar")
    for side in ("left", "right"):
        e = OxmlElement(f"w:{side}")
        e.set(qn("w:w"), "43")
        e.set(qn("w:type"), "dxa")
        mar.append(e)
    tblPr.append(mar)
    for gc, w in zip(tbl.tblGrid.findall(qn("w:gridCol")), widths):
        gc.set(qn("w:w"), str(int(w * 1440)))
    for row in table.rows:
        trPr = row._tr.get_or_add_trPr()
        cs = OxmlElement("w:cantSplit")
        trPr.append(cs)
        for cell, w in zip(row.cells, widths):
            cell.width = Inches(w)


def parse_tabular(raw):
    m = re.search(r"\\begin\{tabular\}\{(.*?)\}\n(.*?)\\end\{tabular\}", raw, re.S)
    spec = re.sub(r"p\{[^}]*\}", "p", m.group(1))
    aligns = [c for c in spec if c in "lcrp"]
    rows, rules = [], {}
    for chunk in re.split(r"\\\\", m.group(2)):
        chunk = chunk.strip()
        while True:
            r = re.match(r"\\(toprule|midrule|bottomrule|cmidrule)(\([a-z]+\))?(\{(\d+)-(\d+)\})?\s*", chunk)
            if not r:
                break
            rules.setdefault(len(rows), []).append((r.group(1), r.group(4), r.group(5)))
            chunk = chunk[r.end():]
        if not chunk:
            continue
        cells = []
        for cell in re.split(r"(?<!\\)&", chunk):
            cell = cell.strip()
            span = 1
            mc = re.match(r"\\multicolumn\{(\d+)\}\{[^}]*\}", cell)
            if mc:
                span = int(mc.group(1))
                cell, _ = group(cell, mc.end())
            mr = re.match(r"\\multirow\{\d+\}\{\*\}", cell)
            if mr:
                cell, _ = group(cell, mr.end())
            cells.append((cell, span))
        rows.append(cells)
    return aligns, rows, rules


def build():
    draw_figures()
    tex = strip_comments(TEX.read_text(encoding="utf-8"))
    title = group(tex, tex.index("\\title") + len("\\title"))[0]
    abstract = tex[tex.index("\\begin{abstract}") + 16:tex.index("\\end{abstract}")].strip()
    keywords = tex[tex.index("\\begin{IEEEkeywords}") + 20:tex.index("\\end{IEEEkeywords}")].strip()
    body = tex[tex.index("\\end{IEEEkeywords}") + 18:tex.index("\\bibliographystyle")]
    body = body.replace("Figure~\\ref{fig:", "Fig.~\\ref{fig:")  # IEEE Access: "Fig." even at the start of a sentence
    bios = re.findall(r"\\begin\{IEEEbiographynophoto\}\{(.*?)\}\n(.*?)\\end\{IEEEbiographynophoto\}", tex, re.S)

    Ctx.refs = number_objects(body)
    order = []
    for g in re.findall(r"\\cite\{([^}]+)\}", body):
        for k in g.split(","):
            if k.strip() not in order:
                order.append(k.strip())
    Ctx.cite_num = {k: n + 1 for n, k in enumerate(order)}
    bib = parse_bib(BIB.read_text(encoding="utf-8"))
    missing = [k for k in order if k not in bib]
    assert not missing, missing

    d = docx.Document(str(TPL))
    els = list(d.element.body.iterchildren())
    title_p, au_p, pi1, pi2, pi3, ca_p, fn_p, abs_p, it_p = els[2:11]
    bios_anchor = els[227]

    def P(el):
        return docx.text.paragraph.Paragraph(el, d._body)

    def reset(par, keep=0):
        for r in list(par._p.xpath("./w:r|./w:hyperlink|./w:proofErr|./w:bookmarkStart|./w:bookmarkEnd"))[keep:]:
            par._p.remove(r)

    # front matter
    tp = P(title_p)
    reset(tp)
    add_runs(tp, inline(title))
    ap = P(au_p)
    reset(ap)
    add_runs(ap, [run("[Author 1 name]", red=True), run("1", va="superscript"), run(", "),
                  run("[Author 2 name]", red=True), run("1", va="superscript"), run(", and "),
                  run("[Guide name]", red=True), run("1", va="superscript")])
    p1 = P(pi1)
    reset(p1)
    add_runs(p1, [run("1", va="superscript"), run("[Department, University, City PIN, India]", red=True)])
    for el in (pi2, pi3):
        el.getparent().remove(el)
    cp = P(ca_p)
    reset(cp)
    add_runs(cp, [run("Corresponding author: "), run("[Name]", red=True), run(" (e-mail: "), run("[e-mail]", red=True), run(").")])
    fp = P(fn_p)
    reset(fp)
    add_runs(fp, [run("This work received no external funding. "), run("[Confirm, or name the funder and grant number.]", red=True)])
    abp = P(abs_p)
    reset(abp, keep=2)
    add_runs(abp, inline(abstract))
    itp = P(it_p)
    reset(itp, keep=2)
    kw = keywords.strip().rstrip(".")
    add_runs(itp, [run(kw[0].upper() + kw[1:] + ".")])

    # remove the template body (elements 12..226)
    for el in els[12:227]:
        el.getparent().remove(el)

    def new_par(style):
        p = d.add_paragraph(style=style)
        bios_anchor.addprevious(p._p)
        return p

    first_h1, after_heading, sub_count = True, False, 0
    for blk in parse_blocks(body):
        kind = blk["kind"]
        if kind == "section":
            text = re.sub(r"\s+", " ", blk["text"]).upper()
            if blk["star"]:
                p = new_par("H1")
                add_runs(p, [run(text)])
            else:
                p = new_par("H1_List (No Space)" if first_h1 else "H1_List (Space)")
                add_runs(p, [run(text)])
                first_h1 = False
            sub_count, after_heading = 0, True
        elif kind == "subsection":
            sub_count += 1
            p = new_par("H2_First" if sub_count == 1 else "H2_Cont")
            set_no_numbering(p)
            add_runs(p, [run(f"{chr(64 + sub_count)}. " + blk["text"].upper())])
            after_heading = True
        elif kind == "p":
            style = "PARA" if (after_heading or blk["cont"]) else "PARA_Indent"
            p = new_par(style)
            add_runs(p, inline(blk["text"]))
            after_heading = False
        elif kind in ("itemize", "enumerate"):
            items = re.split(r"\\item\s+", blk["raw"].split("\n", 1)[1].rsplit("\\end", 1)[0])[1:]
            for n, item in enumerate(items, 1):
                p = new_par("PARA_Indent")
                lead = [run("\u2022\u2002")] if kind == "itemize" else [run(f"{n}) ")]
                add_runs(p, lead + inline(item.strip()))
            after_heading = False
        elif kind == "eq":
            # borderless two-cell row: display equation (centred) and its number (right-aligned)
            t = d.add_table(rows=1, cols=2)
            bios_anchor.addprevious(t._tbl)
            fix_table_layout(t, [COL_W - 0.32, 0.32])
            eq_p, num_p = t.cell(0, 0).paragraphs[0], t.cell(0, 1).paragraphs[0]
            for q in (eq_p, num_p):
                q.style = d.styles["Normal"]
                q.paragraph_format.space_before = Pt(3)
                q.paragraph_format.space_after = Pt(3)
                q.paragraph_format.left_indent = Pt(0)
                q.paragraph_format.first_line_indent = Pt(0)
            eq_p._p.append(equation_xml(blk["label"]))
            num_p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
            add_runs(num_p, [run(f"({Ctx.refs[blk['label']]})")], size=10)
            t.cell(0, 1).vertical_alignment = 1  # centre
        elif kind == "figure":
            raw = blk["raw"]
            lab = re.search(r"\\label\{([^}]+)\}", raw).group(1)
            cap = group(raw, raw.index("\\caption") + 8)[0]
            p = new_par("Figure Caption")
            p.add_run().add_picture(str(FIGS[lab]), width=Inches(COL_W))
            c = new_par("Fig Caption")
            add_runs(c, inline(cap))
        elif kind == "table":
            raw = blk["raw"]
            lab = re.search(r"\\label\{([^}]+)\}", raw).group(1)
            cap = group(raw, raw.index("\\caption") + 8)[0]
            tt = new_par("Table Title")
            add_runs(tt, [run(f"TABLE {Ctx.refs[lab]}")])
            tc = new_par("Table Title")
            add_runs(tc, inline(cap))
            for q in (tt, tc):
                q.paragraph_format.keep_with_next = True
            aligns, rows, rules = parse_tabular(raw)
            ncol = len(aligns)
            size = 7 if (ncol >= 6 or "\\footnotesize" in raw.split("\\begin{tabular}")[0]) else 8
            widths = column_widths(rows, aligns, size)
            table = d.add_table(rows=len(rows), cols=ncol)
            bios_anchor.addprevious(table._tbl)
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            fix_table_layout(table, widths)
            for ri, cells in enumerate(rows):
                ci = 0
                for text, span in cells:
                    cell = table.cell(ri, ci)
                    if span > 1:
                        cell = cell.merge(table.cell(ri, ci + span - 1))
                    par = cell.paragraphs[0]
                    par.style = d.styles["Normal"]
                    par.alignment = WD_ALIGN_PARAGRAPH.LEFT if aligns[ci] in "lp" else WD_ALIGN_PARAGRAPH.CENTER
                    pf = par.paragraph_format
                    pf.space_before = Pt(1)
                    pf.space_after = Pt(1)
                    pf.keep_with_next = ri < len(rows) - 1
                    add_runs(par, inline(text), size=size)
                    ci += span
            for at, lst in rules.items():
                for name, a, b in lst:
                    if name == "toprule":
                        for c in table.rows[0].cells:
                            cell_border(c, "top", sz=8)
                    elif name == "bottomrule":
                        for c in table.rows[-1].cells:
                            cell_border(c, "bottom", sz=8)
                    elif name == "midrule" and at > 0:
                        for c in table.rows[at - 1].cells:
                            cell_border(c, "bottom", sz=4)
                    elif name == "cmidrule" and at > 0:
                        for col in range(int(a) - 1, int(b)):
                            cell_border(table.cell(at - 1, col), "bottom", sz=4)
            pb = re.search(r"\\parbox\{[^}]*\}", raw)
            if pb:
                note = group(raw, pb.end())[0].replace("\\footnotesize", "")
                fn = new_par("footnote text")
                add_runs(fn, inline(note.strip()))
        elif kind == "IEEEbiographynophoto":
            pass
        else:
            WARN.append(f"unhandled block {kind}")

    # references
    h = new_par("H1")
    add_runs(h, [run("REFERENCES")])
    for key in order:
        p = new_par("References")
        add_runs(p, ref_runs(bib[key]))

    # biographies: keep the first two template bios (photo placeholders), drop the third
    bio_els = list(d.element.body.iterchildren())
    start = bio_els.index(bios_anchor)
    tail = bio_els[start:]
    bios_pars = [el for el in tail if el.tag == qn("w:p")]
    # template order: [section-break AUBios, bio1 (photo), 2 no-space, bio2 (photo), 2 no-space, bio3, 2 no-space, empty]
    b1, b1a, b1b, b2, b2a, b2b, b3, b3a, b3b = bios_pars[1:10]
    for el in (b1a, b1b, b2a, b2b, b3, b3a, b3b):
        el.getparent().remove(el)
    for el, (name, text) in zip((b1, b2), bios):
        par = P(el)
        for r in par._p.xpath("./w:r"):  # drops the template's stock photos too
            par._p.remove(r)
        nm = re.sub(r"\\todo\{(.*)\}", r"\1", name).upper()
        add_runs(par, [run("[Insert this author's photo here: 1 in \u00d7 1.25 in, 300 dpi, wrapped square on the left.] ", red=True),
                       run(f"[{nm}] ", b=True, red=True)] + inline(text.strip()))
    for el in d.element.body.iterchildren():  # no stray template photos anywhere
        assert not el.xpath(".//w:drawing") or el.xpath("./w:pPr/w:pStyle[@w:val='FigureCaption']"), "stray drawing"

    # footers: the template types page numbers as plain text; replace them with PAGE fields
    for s in d.sections:
        for part in (s.footer, s.first_page_footer, s.even_page_footer):
            for t in part._element.xpath(".//w:t"):
                if t.text and t.text.strip().isdigit():
                    r = t.getparent()
                    fld = parse_xml(f'<w:fldSimple xmlns:w="{W_NS}" w:instr=" PAGE "><w:r>{r.find(qn("w:rPr")).xml if r.find(qn("w:rPr")) is not None else ""}'
                                    f'<w:t>1</w:t></w:r></w:fldSimple>')
                    r.addprevious(fld)
                    r.getparent().remove(r)

    for s in d.sections:  # "VOLUME XX, 2017" placeholder: keep XX for IEEE to fill, update the year
        for part in (s.footer, s.first_page_footer, s.even_page_footer):
            for t in part._element.xpath(".//w:t"):
                if t.text and "2017" in t.text:
                    t.text = t.text.replace("2017", YEAR)
    for par in d.paragraphs[:3]:  # DOI placeholder: the year may sit in its own run
        if "ACCESS." in par.text:
            for t in par._p.xpath(".//w:t"):
                if t.text and "2024" in t.text:
                    t.text = t.text.replace("2024", YEAR)

    # running header: replace the template title
    for s in d.sections:
        for part in (s.header, s.first_page_header, s.even_page_header):
            for par in part.paragraphs:
                if "Preparation of Papers" in par.text or "Author" in par.text:
                    reset(par)
                    add_runs(par, [run("[Author 1] et al.", red=True), run(": " + SHORT_TITLE)])

    d.save(str(OUT))
    print("saved", OUT)
    print("citations numbered:", len(order), "| refs:", {k: v for k, v in Ctx.refs.items() if k.startswith(("sec:h3", "tab:", "fig:", "eq:"))})
    print("warnings:", sorted(set(WARN)) or "none")


if __name__ == "__main__":
    build()
