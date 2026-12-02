"""LaTeX formula cleanup, extraction from OCR markdown, and bracket balance checks."""

from __future__ import annotations

import re

_MATH_TOKEN_RE = re.compile(r"=|\\frac|\\sum|\\prod|\\max|\\min|\\sqrt|\\operatorname|_|\^")
_MD_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\\\[(.+?)\\\]|\\\((.+?)\\\)", re.DOTALL)


def _balance_trim(expr: str) -> str:
    """Strip unmatched outer braces left over after removing \\begin{aligned} wrappers."""
    s = expr.strip()
    while s.startswith("{}"):
        s = s[2:].strip()
    while s.endswith("{}"):
        s = s[:-2].strip()
    while True:
        opens = s.count("{") - s.count(r"\{")
        closes = s.count("}") - s.count(r"\}")
        if opens > closes and s.startswith("{"):
            s = s[1:].strip()
        elif closes > opens and s.endswith("}"):
            s = s[:-1].strip()
        else:
            break
    while s.startswith("{") and s.endswith("}"):
        depth = 0
        wraps_all = True
        for i, ch in enumerate(s):
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    wraps_all = False
                    break
        if wraps_all and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _normalize_latex_line(line: str) -> str:
    line = re.sub(
        r"\\operatorname\*?\{([A-Za-z\s]+)\}",
        lambda m: "\\" + m.group(1).replace(" ", ""),
        line,
    )
    line = re.sub(r"\\mathbf\{\\mathit\{([^{}]+)\}\}", r"\1", line)
    line = re.sub(
        r"(?<![\\A-Za-z])([A-Za-z](?: [A-Za-z]){2,})(?![A-Za-z])",
        lambda m: m.group(1).replace(" ", ""),
        line,
    )
    return re.sub(r"\s{2,}", " ", line).strip()


def clean_paddle_latex(raw_frm: str) -> list[str]:
    """Clean PaddleOCR-VL Formula Recognition LaTeX into standalone formulas."""
    s = raw_frm.strip()
    s = re.sub(r"\\\[|\\\]|\$\$", "", s)
    s = re.sub(r"\\(?:begin|end)\{aligned\}", "", s)
    s = s.replace("&", " ")
    s = s.replace("<nl>", "\n").replace("<fcel>", " ").replace("<ecel>", "").replace("<lcel>", "")

    chunks = re.split(r"\\\\|\n+", s)
    formulas: list[str] = []
    seen: set[str] = set()
    for raw in chunks:
        line = _balance_trim(raw.strip())
        while line.startswith("{}"):
            line = _balance_trim(line[2:].strip())
        if not line or line in {"___", "其中", "说明"}:
            continue
        if re.search(r"^(?:[①②③④⑤]|其中|说明)", line):
            continue
        if len(re.findall(r"[\u4e00-\u9fff]", line)) >= 4 and "=" not in line:
            continue
        if not _MATH_TOKEN_RE.search(line):
            continue
        line = _normalize_latex_line(line)
        if line and line not in seen:
            seen.add(line)
            formulas.append(line)
    return formulas


def extract_formulas_from_markdown(text: str) -> list[str]:
    """Extract and clean mathematical formulas embedded in OCR markdown output."""
    formulas: list[str] = []
    seen: set[str] = set()
    for match in _MD_MATH_RE.finditer(text):
        raw = next((grp for grp in match.groups() if grp is not None), "")
        for item in clean_paddle_latex(raw):
            if item not in seen:
                seen.add(item)
                formulas.append(item)
    return formulas


def is_latex_balanced(formula: str) -> bool:
    """Verify braces, parentheses, and \\left/\\right pairing deterministically."""
    cleaned = formula.replace(r"\{", "").replace(r"\}", "").replace(r"\(", "").replace(r"\)", "")
    depth_brace = 0
    depth_paren = 0
    for ch in cleaned:
        if ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        if depth_brace < 0 or depth_paren < 0:
            return False
    lefts = len(re.findall(r"\\left\b", formula))
    rights = len(re.findall(r"\\right\b", formula))
    return depth_brace == 0 and depth_paren == 0 and lefts == rights
