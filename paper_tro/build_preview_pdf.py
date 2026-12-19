#!/usr/bin/env python3
"""Single-source HTML/PDF preview renderer driven directly from paper_tro/main.tex + refs.bib."""

from __future__ import annotations

import base64
import html
import re
import subprocess
from pathlib import Path

PAPER_DIR = Path(__file__).resolve().parent
MAIN_TEX = PAPER_DIR / "main.tex"
REFS_BIB = PAPER_DIR / "refs.bib"
OUT_HTML = PAPER_DIR / "main_preview.html"
OUT_PDF = PAPER_DIR / "main_preview.pdf"
CHROME = "/usr/bin/google-chrome"


def img_uri(rel_pdf: str) -> str:
    p = (PAPER_DIR / rel_pdf).with_suffix(".png")
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode("ascii")


def clean_bib_val(v: str) -> str:
    v = (
        v.replace("{\\'c}", "ć")
        .replace("{\\'e}", "é")
        .replace('{\\"o}', "ö")
        .replace("{\\~u}", "ũ")
        .replace("{\\^a}", "â")
        .replace("{\\~n}", "ñ")
        .replace("---", "—")
        .replace("--", "–")
    )
    v = v.replace("{", "").replace("}", "")
    return html.escape(v)


def parse_bib() -> dict[str, dict[str, str]]:
    txt = REFS_BIB.read_text()
    entries: dict[str, dict[str, str]] = {}
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", txt, re.S):
        key = m.group(1).strip()
        fields = dict(re.findall(r"(\w+)\s*=\s*\{([^\n]+?)\},?\s*(?:\n|$)", m.group(2)))
        entries[key] = fields
    return entries


def strip_texorpdfstring(s: str) -> str:
    while "\\texorpdfstring{" in s:
        idx = s.find("\\texorpdfstring{")
        i = idx + len("\\texorpdfstring")
        groups = []
        ok = True
        for _ in range(2):
            while i < len(s) and s[i].isspace():
                i += 1
            if i >= len(s) or s[i] != "{":
                ok = False
                break
            depth = 0
            start = i + 1
            while i < len(s):
                if s[i] == "{":
                    depth += 1
                elif s[i] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                i += 1
            if depth != 0:
                ok = False
                break
            groups.append(s[start:i])
            i += 1
        if not ok:
            break
        s = s[:idx] + groups[0] + s[i:]
    return s


def render_math(expr: str) -> str:
    s = expr
    def _replace_frac(text: str) -> str:
        out = text
        for cmd in ("\\frac", "\\tfrac"):
            while cmd + "{" in out:
                idx = out.find(cmd + "{")
                i = idx + len(cmd)
                depth = 0
                start1 = i + 1
                while i < len(out):
                    if out[i] == "{":
                        depth += 1
                    elif out[i] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    i += 1
                if depth != 0:
                    break
                num = out[start1:i]
                j = i + 1
                while j < len(out) and out[j].isspace():
                    j += 1
                if j >= len(out) or out[j] != "{":
                    out = out[:idx] + "(" + num + ")" + out[i + 1:]
                    continue
                start2 = j + 1
                depth = 0
                while j < len(out):
                    if out[j] == "{":
                        depth += 1
                    elif out[j] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    j += 1
                if depth != 0:
                    break
                den = out[start2:j]
                out = out[:idx] + f"({num})/({den})" + out[j + 1:]
        return out

    s = _replace_frac(s)
    # Handle nested braces inside \sqrt{...}
    while "\\sqrt{" in s:
        idx = s.find("\\sqrt{")
        i = idx + len("\\sqrt")
        depth = 0
        start = i + 1
        while i < len(s):
            if s[i] == "{":
                depth += 1
            elif s[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if depth != 0:
            break
        s = s[:idx] + f"√({s[start:i]})" + s[i + 1:]
    s = re.sub(r"\\hat\{\\mathbf\{([^}]+)\}\}", r"<strong>\1</strong>&#770;", s)
    s = re.sub(r"\\hat\{([^}]+)\}", r"\1&#770;", s)
    s = re.sub(r"\\tilde\{\\mathbf\{([^}]+)\}\}", r"<strong>\1</strong>&#771;", s)
    s = re.sub(r"\\dot\{\\mathbf\{([^}]+)\}\}", r"<strong>\1</strong>&#775;", s)
    s = re.sub(r"\\dot\{([^}]+)\}", r"\1&#775;", s)
    s = re.sub(r"\\mathbf\{([^}]+)\}", r"<strong>\1</strong>", s)
    s = s.replace("\\boldsymbol{\\omega}", "<strong>ω</strong>")
    s = s.replace("\\boldsymbol{\\lambda}", "<strong>λ</strong>")
    s = s.replace("\\mathbb{R}", "ℝ").replace("\\mathbb{C}", "ℂ").replace("\\mathbb{S}", "𝕊")
    s = s.replace("\\mathcal{K}", "𝒦").replace("\\mathcal{V}", "𝒱")
    s = s.replace("\\left(", "(").replace("\\right)", ")").replace("\\left[", "[").replace("\\right]", "]")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\|", "‖").replace("\\{", "&#123;").replace("\\}", "&#125;")
    s = s.replace("\\in", "∈").replace("\\to", "→").replace("\\ge", "≥").replace("\\le", "≤")
    s = s.replace("\\pm", "±").replace("\\neq", "≠").replace("\\ne", "≠").replace("\\approx", "≈")
    s = s.replace("\\times", "×").replace("\\cdot", "·").replace("\\odot", "⊙").replace("\\sum", "∑")
    s = s.replace("\\Delta", "Δ").replace("\\delta", "δ").replace("\\sigma", "σ").replace("\\Phi", "Φ")
    s = s.replace("\\lambda", "λ").replace("\\kappa", "κ").replace("\\eta", "η").replace("\\tau", "τ")
    s = s.replace("\\alpha", "α").replace("\\rho", "ρ").replace("\\omega", "ω").replace("\\psi", "ψ").replace("\\dot{h}", "ḣ")
    s = s.replace("\\dot{\\mathbf{v}}", "<strong>v</strong>&#775;").replace("\\dot{\\psi}", "ψ&#775;")
    s = s.replace("^\\circ", "°").replace("^\\dagger", "†").replace("^\\ddagger", "‡").replace("^\\star", "★").replace("^\\S", "§")
    s = s.replace("\\max", "max").replace("\\min", "min").replace("\\mathrm{diag}", "diag")
    s = re.sub(r"\\(?:text|mathrm)\{([^}]+)\}", r"\1", s)
    s = s.replace("\\!", "").replace("\\;", " ").replace("\\,", " ").replace("\\quad", " &emsp; ")
    s = re.sub(r"_\{([^}]+)\}", r"<sub>\1</sub>", s)
    s = re.sub(r"_([A-Za-z0-9]+)", r"<sub>\1</sub>", s)
    s = re.sub(r"\^\{([^}]+)\}", r"<sup>\1</sup>", s)
    s = re.sub(r"\^([A-Za-z0-9\-†ᵀ*])", r"<sup>\1</sup>", s)
    s = s.replace("{", "").replace("}", "")
    return f"<em>{s}</em>"


def clean_inline(text: str, cite_order: list[str], label_nums: dict[str, str]) -> str:
    def repl_cite(m: re.Match) -> str:
        nums = []
        for k in m.group(1).split(","):
            k = k.strip()
            if k not in cite_order:
                cite_order.append(k)
            nums.append(str(cite_order.index(k) + 1))
        return "[" + ", ".join(nums) + "]"

    s = strip_texorpdfstring(text)
    s = re.sub(r"~?\\cite\{([^}]+)\}", repl_cite, s)
    s = re.sub(r"\\ref\{([^}]+)\}", lambda m: label_nums.get(m.group(1), "?"), s)
    s = re.sub(r"\\eqref\{([^}]+)\}", lambda m: f"({label_nums.get(m.group(1), '?')})", s)
    s = re.sub(r"\$([^$]+)\$", lambda m: render_math(m.group(1)), s)
    s = s.replace("---", "&mdash;").replace("--", "&ndash;").replace("~", "&nbsp;")
    s = s.replace('\\"{o}', "ö").replace('\\"{u}', "ü").replace('\\"{a}', "ä").replace("\\'c", "ć").replace("\\'e", "é")
    s = re.sub(r"\\textbf\{([^}]+)\}", r"<strong>\1</strong>", s)
    s = re.sub(r"\\emph\{([^}]+)\}", r"<em>\1</em>", s)
    s = re.sub(r"\\texttt\{([^}]+)\}", r"<code>\1</code>", s)
    s = s.replace("\\_", "_").replace("\\%", "%").replace("\\&", "&amp;").replace("\\#", "#").replace("\\ ", " ")
    s = s.replace("\\.", ".").replace("{,}", ",")
    s = s.replace("{", "").replace("}", "")
    return s


def main() -> None:
    tex = MAIN_TEX.read_text()
    bib = parse_bib()
    cite_order: list[str] = []

    title = re.search(r"\\title\{([^}]+)\}", tex).group(1)
    abstract = re.search(r"\\begin\{abstract\}(.*?)\\end\{abstract\}", tex, re.S).group(1).strip()
    keywords = re.search(r"\\begin\{IEEEkeywords\}(.*?)\\end\{IEEEkeywords\}", tex, re.S).group(1).strip()

    label_nums = {
        "sec:intro": "I",
        "sec:plant": "II",
        "sec:control": "III",
        "sec:beamforming": "IV",
        "sec:results": "V",
        "sec:discussion": "VI",
        "sec:conclusion": "VII",
        "eq:trans_dyn": "1",
        "eq:rsafe": "2",
        "eq:hocbf_b": "3",
        "eq:woodbury_obj": "4",
        "thm:issf": "1",
        "tab:params": "I",
        "tab:regimes": "II",
        "tab:main_results": "III",
        "tab:abl_a": "IV",
        "tab:abl_b": "V",
        "fig:spotcheck": "1",
        "fig:verdict": "2",
        "fig:abl_a": "3",
        "fig:abl_b": "4",
        "fig:patterns": "5",
    }

    body = tex.split("\\end{IEEEkeywords}", 1)[1].split("\\bibliographystyle", 1)[0]
    blocks: list[str] = []
    sec_n = fig_n = tab_n = thm_n = 0
    romans = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"]

    def flush_paras(chunk: str) -> None:
        for para in [p.strip() for p in re.split(r"\n\s*\n", chunk) if p.strip()]:
            lines = [ln for ln in para.splitlines() if not ln.strip().startswith("%")]
            cleaned = re.sub(r"\\label\{[^}]+\}", "", "\n".join(lines)).strip()
            if cleaned:
                blocks.append(f"<p>{clean_inline(cleaned, cite_order, label_nums)}</p>")

    def render_table(tbl_tex: str, idx: int) -> str:
        cap = re.search(r"\\caption\{(.*?)\}\s*\\label", tbl_tex, re.S)
        cap_s = clean_inline(cap.group(1), cite_order, label_nums) if cap else ""
        tb = re.search(r"\\begin\{tabular\}\{[^}]+\}(.*?)\\end\{tabular\}", tbl_tex, re.S).group(1)
        rows = [r.strip() for r in tb.split("\\\\") if r.strip()]
        out_r = []
        notes = []
        in_head = True
        for r in rows:
            if "\\midrule" in r:
                if in_head:
                    in_head = False
                r = r.replace("\\midrule", "").strip()
            r = r.replace("\\toprule", "").replace("\\bottomrule", "").replace("\\addlinespace", "").strip()
            if not r:
                continue
            if "\\multicolumn" in r:
                m_note = re.search(r"\\scriptsize\s*(.*)\}", r, re.S)
                if m_note:
                    notes.append(clean_inline(m_note.group(1), cite_order, label_nums))
                continue
            cells = [clean_inline(c.strip(), cite_order, label_nums) for c in re.split(r"(?<!\\)&", r)]
            tag = "th" if in_head else "td"
            out_r.append("<tr>" + "".join(f"<{tag}>{c}</{tag}>" for c in cells) + "</tr>")
        cls = "full-span" if "\\begin{table*}" in tbl_tex else "single-tbl"
        note_html = f"<div class='tnote'>{' '.join(notes)}</div>" if notes else ""
        return f"<div class='{cls}'><div class='tcap'>TABLE {romans[idx-1]}. {cap_s}</div><table>{''.join(out_r)}</table>{note_html}</div>"

    token_re = re.compile(
        r"(\\section\*?\{(?:[^{}]|\{[^{}]*\})*\}|\\subsection\{(?:[^{}]|\{[^{}]*\})*\}|\\begin\{theorem\}.*?\\end\{theorem\}|\\begin\{proof\}.*?\\end\{proof\}|\\begin\{equation\}.*?\\end\{equation\}|\\begin\{table\*?\}.*?\\end\{table\*?\}|\\begin\{figure\*?\}.*?\\end\{figure\*?\}|\\begin\{enumerate\}.*?\\end\{enumerate\}|\\begin\{itemize\}.*?\\end\{itemize\})",
        re.S,
    )
    pos = 0
    for m in token_re.finditer(body):
        flush_paras(body[pos:m.start()].strip())
        tok = m.group(0)
        if tok.startswith("\\section*{"):
            t = re.match(r"\\section\*\{(.*)\}$", tok, re.S).group(1)
            blocks.append(f"<h2>{clean_inline(t, cite_order, label_nums)}</h2>")
        elif tok.startswith("\\section{"):
            sec_n += 1
            t = re.match(r"\\section\{(.*)\}$", tok, re.S).group(1)
            blocks.append(f"<h2>{romans[sec_n-1]}. {clean_inline(t, cite_order, label_nums)}</h2>")
        elif tok.startswith("\\subsection{"):
            t = re.match(r"\\subsection\{(.*)\}$", tok, re.S).group(1)
            blocks.append(f"<h3>{clean_inline(t, cite_order, label_nums)}</h3>")
        elif tok.startswith("\\begin{theorem}"):
            thm_n += 1
            opt = re.search(r"\\begin\{theorem\}\[([^\]]+)\]", tok)
            inner = re.sub(r"\\begin\{theorem\}(?:\[[^\]]+\])?|\\end\{theorem\}|\\label\{[^}]+\}", "", tok).strip()
            head = f"<strong>Theorem {thm_n} ({opt.group(1)}):</strong> " if opt else f"<strong>Theorem {thm_n}:</strong> "
            blocks.append(f"<div class='prop'>{head}{clean_inline(inner, cite_order, label_nums)}</div>")
        elif tok.startswith("\\begin{proof}"):
            inner = re.sub(r"\\begin\{proof\}|\\end\{proof\}", "", tok).strip()
            blocks.append(f"<div class='proof'><em>Proof:</em> {clean_inline(inner, cite_order, label_nums)} &#9633;</div>")
        elif tok.startswith("\\begin{equation}"):
            inner = re.sub(r"\\begin\{equation\}|\\end\{equation\}|\\label\{[^}]+\}", "", tok).strip()
            blocks.append(f"<div class='eq'>{render_math(inner)}</div>")
        elif tok.startswith("\\begin{table"):
            tab_n += 1
            blocks.append(render_table(tok, tab_n))
        elif tok.startswith("\\begin{figure"):
            fig_n += 1
            g = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", tok).group(1)
            cap = re.search(r"\\caption\{(.*?)\}\s*\\label", tok, re.S).group(1)
            cls = "full-span" if "\\begin{figure*}" in tok else ""
            blocks.append(f"<figure class='{cls}'><img src='{img_uri(g)}'><figcaption><strong>Fig. {fig_n}.</strong> {clean_inline(cap, cite_order, label_nums)}</figcaption></figure>")
        elif tok.startswith("\\begin{enumerate}") or tok.startswith("\\begin{itemize}"):
            tag = "ol" if "enumerate" in tok else "ul"
            items = [
                clean_inline(re.sub(r"\\end\{(?:enumerate|itemize)\}", "", it).strip(), cite_order, label_nums)
                for it in re.split(r"\\item\s+", tok)[1:]
            ]
            blocks.append(f"<{tag}>" + "".join(f"<li>{it}</li>" for it in items) + f"</{tag}>")
        pos = m.end()
    flush_paras(body[pos:].strip())

    ref_items = []
    for idx, k in enumerate(cite_order, start=1):
        f = bib.get(k, {})
        venue = f.get("journal", f.get("booktitle", f.get("publisher", f.get("howpublished", ""))))
        ref_items.append(
            f"<li>[{idx}] {clean_bib_val(f.get('author',''))}, &ldquo;{clean_bib_val(f.get('title',''))},&rdquo; "
            f"<em>{clean_bib_val(venue)}</em>, {clean_bib_val(f.get('year',''))}.</li>"
        )

    body_html = "".join(blocks)
    visible_only = re.sub(r"<[^>]+>", " ", body_html)
    leaks = re.findall(r"\\[A-Za-z]+", visible_only)
    if leaks:
        raise RuntimeError(f"Unrendered LaTeX macros detected in HTML preview: {sorted(set(leaks))}")

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head><meta charset="utf-8"><title>{html.escape(title)}</title>
<style>
  @page {{ size: letter portrait; margin: 0.48in; }}
  body {{ font-family: "Times New Roman", serif; font-size: 8.6pt; line-height: 1.26; color: #111; margin: 0; }}
  .banner {{ font-family: Arial, sans-serif; font-size: 6.5pt; color: #4A5568; border-bottom: 0.7pt solid #CBD5E0; padding-bottom: 3pt; margin-bottom: 8pt; display: flex; justify-content: space-between; }}
  h1 {{ font-size: 14.6pt; text-align: center; margin: 0 0 4pt; line-height: 1.18; }}
  .authors {{ text-align: center; font-size: 8.5pt; color: #444; margin-bottom: 8pt; }}
  .abs {{ background: #F8F9FB; border-left: 2.5pt solid #0057B8; padding: 6pt 9pt; margin-bottom: 9pt; font-size: 8.2pt; }}
  .two-col {{ column-count: 2; column-gap: 15pt; }}
  h2 {{ font-size: 9.2pt; text-transform: uppercase; border-bottom: 0.5pt solid #CCC; padding-bottom: 2pt; margin: 9pt 0 4pt; break-after: avoid; }}
  h3 {{ font-size: 8.6pt; font-style: italic; margin: 6pt 0 3pt; break-after: avoid; }}
  p {{ margin: 0 0 5pt; text-align: justify; }}
  ul, ol {{ margin: 3pt 0 6pt; padding-left: 14pt; }}
  li {{ margin-bottom: 2.5pt; }}
  .prop {{ background: #F0F7FF; border: 0.7pt solid #B8D4F5; border-radius: 3pt; padding: 5pt 7pt; margin: 6pt 0; break-inside: avoid; }}
  .proof {{ margin: 0 0 6pt; text-align: justify; }}
  .eq {{ text-align: center; margin: 5pt 0; }}
  .full-span {{ column-span: all; margin: 7pt 0; break-inside: avoid; }}
  .single-tbl {{ margin: 6pt 0; break-inside: avoid; }}
  figure {{ margin: 6pt 0; text-align: center; break-inside: avoid; }}
  figure img {{ max-width: 100%; height: auto; }}
  figcaption {{ font-size: 7.4pt; color: #222; text-align: left; margin-top: 3pt; }}
  .tcap {{ font-size: 7.8pt; font-weight: bold; text-align: center; margin-bottom: 3pt; }}
  .tnote {{ font-size: 6.8pt; color: #444; margin-top: 2pt; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 6.8pt; }}
  th, td {{ border-bottom: 0.5pt solid #CCC; padding: 2.2pt 2.8pt; text-align: center; }}
  th {{ background: #F1F5F9; font-weight: bold; }}
  td:first-child, th:first-child {{ text-align: left; }}
  .refs {{ font-size: 7.1pt; list-style: none; padding-left: 0; }}
  code {{ font-family: "Courier New", monospace; font-size: 7.2pt; }}
</style></head>
<body>
<div class="banner"><span>PAPER #3 PREVIEW &mdash; SINGLE-SOURCE GENERATED FROM <code>paper_tro/main.tex</code></span><span>IEEE T-RO SUBMISSION DRAFT &middot; SOURCE-VERIFIED</span></div>
<h1>{clean_inline(title, cite_order, label_nums)}</h1>
<div class="authors"><strong>Gheorghe V. Schreiber</strong> &mdash; Independent Researcher</div>
<div class="abs"><strong><em>Abstract</em>&mdash;</strong>{clean_inline(abstract, cite_order, label_nums)}<br><strong><em>Index Terms</em>&mdash;</strong>{html.escape(keywords)}</div>
<div class="two-col">
{body_html}
<h2>References</h2>
<ul class="refs">{''.join(ref_items)}</ul>
</div>
</body></html>"""

    OUT_HTML.write_text(doc)
    subprocess.run(
        [CHROME, "--headless=new", "--disable-gpu", "--no-sandbox", f"--print-to-pdf={OUT_PDF}", "--no-pdf-header-footer", OUT_HTML.as_uri()],
        check=True, capture_output=True, text=True,
    )
    print(f"OK  {OUT_PDF} ({OUT_PDF.stat().st_size:,} B, {len(cite_order)} citations, 0 raw LaTeX leaks)")


if __name__ == "__main__":
    main()
