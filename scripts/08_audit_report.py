"""
Report Compliance & Adversarial Anti-AI Auditor for 02807 Final Project.
Checks:
  1. Exact non-whitespace character count of main body (hard cap <= 12,500 for group of 5).
  2. LIX readability index + sentence-length rhythm variance (compares against DTU exemplars).
  3. Hard scan for AI tell-signs (em dashes, banned LLM cliches, repetitive transitions, list ratio).
"""

import re
import sys
import numpy as np


AI_CLICHES = [
    r"—", r"---", r"\bdelve\b", r"\bunderscore\w*\b", r"\bpivotal\b", r"\brealm\b",
    r"\btapestry\b", r"\bleverag\w*\b", r"\brobust\b", r"\bcomprehensive\b",
    r"\bcrucial\b", r"\bshowcas\w*\b", r"\bnuanc\w*\b", r"\bnot only\b",
    r"\bfurthermore\b", r"\bmoreover\b", r"\boverall,", r"\bin conclusion\b",
    r"\bit is worth noting\b", r"\bmultifaceted\b", r"\blandscape\b", r"\bseamlessly\b",
    r"\bfoster\w*\b", r"\btestament\b", r"\bintricate\b", r"\bsignificantly enhances?\b",
    r"\bserves as a\b", r"\bstands as\b", r"\bshedding light\b", r"\bpaving the way\b",
    r"\bin an era\b", r"\bgame[- ]chang\w*\b",
]


def strip_latex_to_body(tex):
    # Extract between \begin{document} and \begin{thebibliography} or \appendix or \section*{AI Declaration}
    m = re.search(r"\\begin\{document\}(.*)", tex, flags=re.S)
    body = m.group(1) if m else tex
    # Remove title block (\maketitle or manual titlepage)
    body = re.sub(r"\\begin\{titlepage\}.*?\\end\{titlepage\}", "", body, flags=re.S)
    body = re.sub(r"\\maketitle", "", body)
    # Cut off at References / AI Declaration / Appendix
    for marker in [r"\\section\*?\{AI Declaration\}", r"\\section\*?\{References\}", r"\\begin\{thebibliography\}", r"\\appendix\b"]:
        mm = re.search(marker, body)
        if mm:
            body = body[: mm.start()]
    # Remove comments
    body = re.sub(r"(?<!\\)%.*", "", body)
    # Remove figure/table environments (keep prose separate, also report with captions)
    body_no_floats = re.sub(r"\\begin\{(figure|table)\*?\}.*?\\end\{\1\*?\}", "", body, flags=re.S)
    # Strip math and latex commands cleanly
    def clean(s):
        s = re.sub(r"\\cite\{[^}]*\}", "[1]", s)
        s = re.sub(r"\\ref\{[^}]*\}", "1", s)
        s = re.sub(r"\\label\{[^}]*\}", "", s)
        s = re.sub(r"\\(textbf|textit|emph|texttt|text|mathrm|caption)\{([^}]*)\}", r"\2", s)
        s = re.sub(r"\\(section|subsection|subsubsection|paragraph)\*?\{([^}]*)\}", r"\n\2.\n", s)
        s = re.sub(r"\\begin\{[^}]*\}(\[[^\]]*\])?", " ", s)
        s = re.sub(r"\\end\{[^}]*\}", " ", s)
        s = re.sub(r"\\item\b", " ", s)
        s = re.sub(r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^}]*\})?", " ", s)
        s = s.replace("{", "").replace("}", "").replace("~", " ").replace("$", "")
        return re.sub(r"\s+", " ", s).strip()

    return clean(body_no_floats), clean(body)


def compute_lix_and_rhythm(text):
    sents = [s.strip() for s in re.split(r"[.!?]+\s+", text) if len(s.strip().split()) >= 4]
    words = re.findall(r"[A-Za-z][A-Za-z0-9'-]*", text)
    if not sents or not words:
        return {}
    long_words = [w for w in words if len(w) > 6]
    avg_sl = len(words) / len(sents)
    pct_long = 100.0 * len(long_words) / len(words)
    lix = avg_sl + pct_long
    slens = [len(s.split()) for s in sents]
    return {
        "words": len(words),
        "sentences": len(sents),
        "avg_sent_len": round(avg_sl, 1),
        "sent_len_std": round(float(np.std(slens)), 1),
        "sent_len_min_max": (min(slens), max(slens)),
        "pct_long_words": round(pct_long, 1),
        "lix": round(lix, 1),
    }


def scan_ai_tells(raw_tex, clean_text):
    hits = {}
    for pat in AI_CLICHES:
        target = raw_tex if pat in (r"---", r"—") else clean_text
        found = re.findall(pat, target, flags=re.I)
        if found:
            hits[pat] = len(found)
    return hits


def audit_tex_file(path):
    tex = open(path, encoding="utf-8").read()
    prose, with_caps = strip_latex_to_body(tex)
    nws_prose = len("".join(prose.split()))
    nws_caps = len("".join(with_caps.split()))
    metrics = compute_lix_and_rhythm(prose)
    # Check raw_tex only inside main body (before appendix/refs) for em-dashes
    m = re.search(r"\\begin\{document\}(.*)", tex, flags=re.S)
    raw_body = m.group(1) if m else tex
    for marker in [r"\\section\*?\{References\}", r"\\begin\{thebibliography\}", r"\\appendix\b"]:
        mm = re.search(marker, raw_body)
        if mm:
            raw_body = raw_body[: mm.start()]
    hits = scan_ai_tells(raw_body, prose)
    print(f"=== AUDIT: {path} ===")
    print(f"Main body non-ws chars (prose only)   : {nws_prose} / 12500 ({'PASS' if nws_prose <= 12500 else 'OVER!'})")
    print(f"Main body non-ws chars (incl captions): {nws_caps} / 12500 ({'PASS' if nws_caps <= 12500 else 'OVER!'})")
    print(f"Readability & rhythm                  : {metrics}")
    print(f"AI tell-sign hits                     : {hits if hits else 'NONE (clean!)'}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        audit_tex_file(sys.argv[1])
    else:
        # Calibrate LIX against exemplar DTU 02807 reports!
        import pypdf
        folder = r"C:\Users\FrederikSunesen\Pictures\DTU\Computational Tools for Data Science"
        for fn, pages in [
            ("DS (1).pdf", [0, 1, 2, 3, 4]),
            ("Report1r.pdf", [0, 1, 2, 3, 4]),
            ("Report9r.pdf", [3, 4, 5, 6]),
            ("Report27r.pdf", [2, 3, 4, 5, 6, 7]),
        ]:
            r = pypdf.PdfReader(folder + "\\" + fn)
            txt = " ".join((r.pages[i].extract_text() or "") for i in pages)
            txt = re.sub(r"-\s*\n\s*", "", txt)
            txt = re.sub(r"\s+", " ", txt)
            print(f"{fn:15s}: {compute_lix_and_rhythm(txt)}")
