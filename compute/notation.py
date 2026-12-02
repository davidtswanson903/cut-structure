r"""The paper's notation: one table setting the Unicode mathematics of plain text as LaTeX mathematics.

The manuscript's prose and the generated tables write mathematics as plain text: Greek
letters, sub- and superscript characters, combining accents, operators (− · × ± ≈ ≠ ≤ ∈ ↦ ∂ ∇ √ ∫ ∮), and single
Latin letters as variables. `formulas(text)` finds the formulas in a run of text, `latex(formula)` sets one, and
`text(text)` sets a whole run, prose words kept and each formula in $...$. `unicode(latex)` reads a set formula back,
so a test can hold every formula to its source.

Each character has one rendering. Three settings follow the paper's own conventions rather than the character alone:
an e that is Euler's number (before a superscript, or after a digit) is upright, `\eu`; a d that is a differential
(before A or l, after ∮, ∫ or ·) is upright, `\dd`; and Σ is a sum only with a subscript index s or p, else a set.
A word the table cannot read as a formula is left as prose; the variables a, A and I, which English also uses, are
read as variables only where a caller names them (`variables`).

The code's docstrings write their mathematics in ASCII, so it reads as code: N_n = (1 - U/2n)^(2n), beta, sqrt, <=.
`docstring(doc)` sets a docstring as Markdown for the notebooks, each formula in $...$: a Greek letter spelled by its
name and an operator spelled in ASCII read onto the table's own setting (`SPELLED`, `SPELLED_OPERATORS`), the
functions and operators the docstrings name (`NAMES`) beside it, and a script's group braced. There a, A and I join a
formula only beside an operator or between its parts, and a word English also uses as a name (sum, mean, box) only
beside mathematics.
"""
from __future__ import annotations

import re

GREEK = {
    "α": r"\alpha", "β": r"\beta", "γ": r"\gamma", "δ": r"\delta", "ε": r"\varepsilon", "θ": r"\theta",
    "λ": r"\lambda", "μ": r"\mu", "ν": r"\nu", "π": r"\pi", "ρ": r"\rho", "σ": r"\sigma", "τ": r"\tau",
    "φ": r"\varphi", "ψ": r"\psi", "ω": r"\omega", "χ": r"\chi", "κ": r"\kappa", "η": r"\eta", "ξ": r"\xi",
    "Λ": r"\Lambda", "Π": r"\Pi", "Ψ": r"\Psi", "Ω": r"\Omega", "Δ": r"\Delta", "Γ": r"\Gamma", "Φ": r"\Phi",
    "Θ": r"\Theta",
}
SYMBOLS = {
    "±": r"\pm", "×": r"\times", "·": r"\cdot", "−": "-", "≈": r"\approx", "≠": r"\neq", "≤": r"\le",
    "≥": r"\ge", "∈": r"\in", "↦": r"\mapsto", "→": r"\to", "⋯": r"\cdots", "∂": r"\partial", "∇": r"\nabla",
    "∫": r"\int", "∮": r"\oint", "ℏ": r"\hbar", "ħ": r"\hbar", "ℓ": r"\ell", "ℤ": r"\mathbb{Z}", "⟨": r"\langle",
    "⟩": r"\rangle", "𝓗": r"\mathcal{H}", "𝕋": r"\mathbb{T}", "¼": r"\tfrac14", "½": r"\tfrac12", "∞": r"\infty",
    "⊗": r"\otimes", "∓": r"\mp", "≥": r"\ge", "∘": r"\circ",
}
LETTERS = {"Ĥ": r"\hat{H}", "ȧ": r"\dot{a}", "ä": r"\ddot{a}"}
SUPERSCRIPTS = dict(zip("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁽⁾ⁱⁿᵀᵁᵖˢ", "0123456789+-()inTUps"))
SUBSCRIPTS = dict(zip("₀₁₂₃₄₅₆₇₈₉₊₋ₓₖₗₘₙₚₛₜᵢⱼₐₑₒ", "0123456789+-xklmnpstijaeo"))
SUB_SPECIAL = {"ₗ": r"\ell"}      # the paper's level index, ℓ in its displays
SUP_SPECIAL = {"ᵀ": r"\top"}      # a transpose, as the displays write it
COMBINING = {"\u0302": r"\hat", "\u0304": r"\bar", "\u0307": r"\dot"}
FUNCTIONS = ("ln", "cos", "sin", "exp", "Tr", "tan", "log")
MATH_CHARS = set(GREEK) | set(SYMBOLS) | set(LETTERS) | set(SUPERSCRIPTS) | set(SUBSCRIPTS) | set(COMBINING) | \
    set("√ᵀ^Σ") | {"=", "<", ">", "′", "|"}
OPERATORS = {"=", "<", ">", "≤", "≥", "≈", "≠", "∈", "±", "×", "·", "−", "+", "/", "↦", "→", "∓"}
PUNCTUATION = ",.;:"
NUMBER = re.compile(r"^[−-]?\d+(?:[.,]\d+)?$")
PLACEHOLDER = re.compile(r"⟪[^⟫]*⟫")


# --- finding formulas -------------------------------------------------------------------------------------------------
def _core(word: str) -> str:
    """A word without its trailing punctuation or its unmatched closing brackets."""
    return word.rstrip(PUNCTUATION)


def _mathy(word: str, variables: set[str]) -> bool:
    """Whether a word, its trailing punctuation stripped, reads as mathematics."""
    core = _core(word).strip("()[]")
    if not core:
        return False
    if core in variables:
        return True
    if PLACEHOLDER.search(core):
        if any(t.startswith(("⟪var", "⟪tex")) for t in PLACEHOLDER.findall(core)):
            return True
        # a caller's other tokens (a number, a reference, a tag) are no mathematics of themselves: judge the rest
        rest = PLACEHOLDER.sub("", core).strip("()[]")
        if not rest or rest in ("'s",):
            return False
        word = core = rest
    if any(c in MATH_CHARS for c in core) or any(c in MATH_CHARS for c in word):
        return True
    if core in FUNCTIONS:
        return False   # a function name joins a formula only beside one (below)
    if re.fullmatch(r"[A-Za-z]", core):
        return core not in ("a", "A", "I")
    if re.fullmatch(r"[A-Za-z]′*", core):
        return True
    if re.fullmatch(r"[A-Za-z]\(.*", core) or re.fullmatch(r"\(?[A-Za-z]\)", core):
        return True
    if "/" in core and re.search(r"\d", core) and re.search(r"[A-Za-z]", core) and not re.search(r"[a-z]{3}", core):
        return True
    if re.fullmatch(r"\*\*[A-Za-z]\*\*", core):
        return True
    return False


def formulas(text: str, variables: set[str] = frozenset()) -> list[tuple[int, int]]:
    """The formulas of a run of text, as (start, end) spans: maximal runs of mathematical words, joined across a
    space, with an operator joining the numbers beside it and an open bracket carrying the run to its close."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
    kinds = []
    for start, end in words:
        word = text[start:end]
        core = _core(word)
        if _core(word).strip("()") in OPERATORS:
            kinds.append("op")
        elif _mathy(word, set(variables)):
            kinds.append("math")
        elif NUMBER.match(core.strip("()")) or (PLACEHOLDER.fullmatch(core.strip("()")) and core.strip("()").startswith("⟪val")):
            kinds.append("number")
        elif core in FUNCTIONS:
            kinds.append("function")
        else:
            kinds.append("text")
    # a number or function joins a formula only through an operator or beside a mathematical word
    for i, kind in enumerate(kinds):
        if kind in ("number", "function"):
            left = kinds[i - 1] if i else None
            right = kinds[i + 1] if i + 1 < len(kinds) else None
            if kind == "function" and right in ("math",):
                kinds[i] = "math"
            elif kind == "number" and (left == "op" or right == "op"):
                kinds[i] = "math"
    spans, i = [], 0
    while i < len(words):
        if kinds[i] not in ("math", "op"):
            i += 1
            continue
        j = i
        while True:
            depth = sum(text[words[k][0]:words[k][1]].count("(") - text[words[k][0]:words[k][1]].count(")")
                        for k in range(i, j + 1))
            word = text[words[j][0]:words[j][1]]
            ends = word[-1] in PUNCTUATION and depth <= 0
            nxt = j + 1
            if nxt < len(words) and not ends and (kinds[nxt] in ("math", "op") or depth > 0):
                if words[nxt][0] - words[j][1] == 1:   # one space between
                    j = nxt
                    continue
            break
        start, end = words[i][0], words[j][1]
        # trailing punctuation and an unmatched closing bracket stay prose
        while end > start and text[end - 1] in PUNCTUATION:
            end -= 1
        body = text[start:end]
        while body.count(")") > body.count("(") and body.endswith(")"):
            end -= 1
            body = text[start:end]
        while body.startswith("(") and body.count("(") > body.count(")"):
            start += 1
            body = text[start:end]
        if body.endswith("'s"):    # a possessive after a formula is prose: ℓ's share
            end -= 2
            body = text[start:end]
        # operators alone are a formula only where one is a mathematical symbol, as ≈ or a signature (−, +, +, +)
        if body.strip() and (not all(k == "op" for k in kinds[i:j + 1]) or any(ord(c) > 127 for c in body)):
            spans.append((start, end))
        i = j + 1
    return spans


# --- setting one formula ----------------------------------------------------------------------------------------------
def _group(s: str, i: int) -> tuple[str, int]:
    """The bracketed group opening at s[i] == '(', without its brackets, and the index after it."""
    depth, j = 0, i
    while j < len(s):
        depth += {"(": 1, ")": -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1
    return s[i + 1:], len(s)


def _argument(s: str, i: int) -> tuple[str, int]:
    """The argument of √ at s[i]: a bracketed group, a run of digits, or one letter with its scripts."""
    if i < len(s) and s[i] == "(":
        return _group(s, i)
    m = re.match(r"\d+", s[i:])
    if m:
        return m.group(0), i + m.end()
    j = i + 1
    while j < len(s) and (s[j] in COMBINING):
        j += 1
    return s[i:j], j


def latex(formula: str, overrides: dict[str, str] | None = None) -> str:
    """One formula set as LaTeX mathematics (without its dollars). A caller's token sets one place its own way:
    ⟪val:key⟫ prints the number \\val{key}, ⟪var:a⟫ the variable a, and ⟪tex:name⟫ the setting `overrides[name]`."""
    out: list[str] = []
    s = formula
    i = 0
    while i < len(s):
        c = s[i]
        if c == "⟪":
            j = s.index("⟫", i)
            kind, _, value = s[i + 1:j].partition(":")
            if kind == "val":
                out.append(f"\\val{{{value}}}")
            elif kind == "var":
                out.append(value)
            elif kind == "tex":
                out.append((overrides or {})[value])
            i = j + 1
            continue
        if s.startswith("**", i):
            j = s.index("**", i + 2)
            out.append(f"\\mathbf{{{s[i + 2:j]}}}")
            i = j + 2
            continue
        if c in COMBINING:
            base = out.pop() if out else ""
            out.append(f"{COMBINING[c]}{{{base}}}")
            i += 1
            continue
        if c in SUPERSCRIPTS or c in SUP_SPECIAL:
            j = i
            group = []
            while j < len(s) and (s[j] in SUPERSCRIPTS or s[j] in SUP_SPECIAL):
                group.append(SUP_SPECIAL.get(s[j], SUPERSCRIPTS.get(s[j])))
                j += 1
            if group[0] == "(" and ")" in group:   # a left superscript, as ⁽³⁾R
                out.append("{}^{" + "".join(group) + "}\\!")
            else:
                out.append("^{" + "".join(_spaced(group)) + "}")
            i = j
            continue
        if c in SUBSCRIPTS or c in SUB_SPECIAL:
            j = i
            group = []
            while j < len(s) and (s[j] in SUBSCRIPTS or s[j] in SUB_SPECIAL or (s[j] == "′" and group)):
                group.append(SUB_SPECIAL.get(s[j]) or SUBSCRIPTS.get(s[j]) or "'")
                j += 1
            out.append("_{" + "".join(_spaced(group)) + "}")
            i = j
            continue
        if c == "^" and i + 1 < len(s) and s[i + 1] == "(":
            inner, j = _group(s, i + 1)
            out.append("^{" + latex(inner) + "}")
            i = j
            continue
        if c == "√":
            arg, j = _argument(s, i + 1)
            out.append("\\sqrt{" + latex(arg) + "}")
            i = j
            continue
        if c == "Σ":
            nxt = s[i + 1] if i + 1 < len(s) else ""
            out.append(r"\sum" if nxt in ("ₛ", "ₚ") else r"\Sigma")
            i += 1
            continue
        if c in GREEK:
            out.append(GREEK[c])
            i += 1
            continue
        if c in LETTERS:
            out.append(LETTERS[c])
            i += 1
            continue
        if c in SYMBOLS:
            out.append(SYMBOLS[c])
            i += 1
            continue
        if c == "′":
            out.append("'")
            i += 1
            continue
        if c.isalpha():
            m = re.match(r"[A-Za-z]+", s[i:])
            run = m.group(0) if m else c
            name = next((f for f in FUNCTIONS if run.startswith(f) and (len(run) == len(f) or not run[len(f)].islower()
                                                                     or f in ("ln",))), None)
            if name and (len(run) == len(name) or name == "ln"):
                out.append(f"\\{name}" if name != "Tr" else r"\mathop{\mathrm{Tr}}")
                i += len(name)
                continue
            if c == "e" and _euler(s, i):
                out.append(r"\eu")
                i += 1
                continue
            if c == "d" and _differential(s, i):
                out.append(r"\dd")
                i += 1
                continue
            out.append(c)
            i += 1
            continue
        out.append(c)
        i += 1
    return _join(out)


def _spaced(group: list[str]) -> list[str]:
    return [g if not g.startswith("\\") else g + " " for g in group]


def _euler(s: str, i: int) -> bool:
    """Whether the e at s[i] is Euler's number: before a superscript or ^(, or after a digit."""
    after = s[i + 1] if i + 1 < len(s) else ""
    before = s[i - 1] if i else ""
    return after in SUPERSCRIPTS or (after == "^") or before.isdigit()


def _differential(s: str, i: int) -> bool:
    """Whether the d at s[i] is a differential: before A or l, at the start of a word or after · ∮ ∫."""
    after = s[i + 1] if i + 1 < len(s) else ""
    before = s[i - 1] if i else " "
    return after in ("A", "l") and (before in " ·∮∫(−" or not before.isalpha())


def _join(tokens: list[str]) -> str:
    """Join set tokens, separating a command from a letter that follows it."""
    out = ""
    for token in tokens:
        if out and re.search(r"\\[A-Za-z]+$", out) and re.match(r"[A-Za-z0-9]", token):
            out += " "
        out += token
    return out


# --- reading a set formula back ---------------------------------------------------------------------------------------
def unicode(tex: str, values: dict[str, str] | None = None) -> str:
    """A set formula read back into the plain text it was set from, spaces aside: the inverse of `latex`."""
    s = tex
    for key, printed in (values or {}).items():
        s = s.replace(f"\\val{{{key}}}", printed)
    inverse_cmd = {v: k for k, v in GREEK.items()}
    inverse_cmd.update({v: k for k, v in SYMBOLS.items() if k not in ("ħ",)})
    inverse_cmd.update({r"\le": "≤", r"\ge": "≥", r"\hbar": "ℏ", r"\sum": "Σ", r"\Sigma": "Σ", r"\eu": "e", r"\dd": "d",
                        r"\top": "ᵀ", r"\ln": "ln", r"\cos": "cos", r"\sin": "sin", r"\exp": "exp", r"\log": "log",
                        r"\tan": "tan"})
    s = s.replace(r"\mathop{\mathrm{Tr}}", "Tr")
    for target, source in sorted(((v, k) for k, v in LETTERS.items()), key=lambda x: -len(x[0])):
        s = s.replace(target, source)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"**\1**", s)
    s = re.sub(r"\\hat\{([^{}]*)\}", lambda m: m.group(1) + "\u0302", s)
    s = re.sub(r"\\bar\{([^{}]*)\}", lambda m: m.group(1) + "\u0304", s)
    s = re.sub(r"\\dot\{([^{}]*)\}", lambda m: m.group(1) + "\u0307", s)
    # \sqrt{...}: a single token back bare, anything longer in brackets
    while "\\sqrt{" in s:
        i = s.index("\\sqrt{")
        depth, j = 0, i + 5
        while True:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            if depth == 0:
                break
            j += 1
        inner = s[i + 6:j]
        bare = re.fullmatch(r"\d+|\\?[A-Za-z]+|[A-Za-z]", inner.strip())
        s = s[:i] + "√" + (inner if bare else f"({inner})") + s[j + 1:]
    s = re.sub(r"\{\}\^\{\(([^{}]*)\)\}\\!",
               lambda m: "⁽" + "".join({v: k for k, v in SUPERSCRIPTS.items()}.get(c, c) for c in m.group(1)) + "⁾", s)
    inv_sup = {v: k for k, v in SUPERSCRIPTS.items()}
    inv_sub = {v: k for k, v in SUBSCRIPTS.items()}

    def scripts(m):
        mark, body = m.group(1), m.group(2)
        body = body.replace(r"\ell", "ₗ" if mark == "_" else "ℓ").replace(r"\top ", "ᵀ").replace(r"\top", "ᵀ")
        table = inv_sup if mark == "^" else inv_sub
        if all(ch in table or ch in " ᵀₗ'" for ch in body):
            return "".join(table.get(ch, "′" if ch == "'" else ch) for ch in body if ch != " ")
        return ("^(" if mark == "^" else "_(") + body + ")"
    for _ in range(3):
        s = re.sub(r"([\^_])\{([^{}]*)\}", scripts, s)
    for command, char in sorted(inverse_cmd.items(), key=lambda x: -len(x[0])):
        s = re.sub(re.escape(command) + r"(?![A-Za-z])", char, s)
    s = s.replace("^(", "^(").replace("'", "′").replace("-", "−")
    s = s.replace("{}", "")
    return s


def normal(text: str) -> str:
    """A formula's text with its spaces removed, as typesetting removes them, and the plain forms the table sets alike
    read as one: ℏ and ħ, and a run of superscript characters and the same run written ^(...)."""
    text = re.sub(r"\s+", "", text).replace("ħ", "ℏ")
    plain = {k: ("−" if v == "-" else v) for k, v in SUPERSCRIPTS.items()}
    return re.sub(f"[{''.join(SUPERSCRIPTS)}]+", lambda m: "^(" + "".join(plain[c] for c in m.group(0)) + ")", text)


# --- setting a run of text --------------------------------------------------------------------------------------------
UNITS = {"μm": r"\textmu m"}  # a unit after a number is upright text, not a variable


def text(run: str, variables: set[str] = frozenset(), overrides: dict[str, str] | None = None) -> str:
    """A run of plain text with each formula in it set as $...$, its prose words kept, and a unit after a number set
    upright."""
    units = {}
    for unit, setting in UNITS.items():
        for m in list(re.finditer(rf"(?<=\s){re.escape(unit)}\b", run))[::-1]:
            token = f"⟪unit:{len(units)}⟫"
            units[token] = setting
            run = run[:m.start()] + token + run[m.end():]
    out, last = [], 0
    for start, end in formulas(run, variables):
        out.append(run[last:start])
        out.append("$" + latex(run[start:end], overrides) + "$")
        last = end
    out.append(run[last:])
    result = "".join(out)
    for token, setting in units.items():
        result = result.replace(token, setting)
    # a number standing in the prose, outside any formula, prints by its macro as text
    return re.sub(r"⟪val:([^⟫]*)⟫", r"\\val{\1}", result)


# --- a table's cell ---------------------------------------------------------------------------------------------------
MARK = re.compile(r"\s*⟦awaits: [^⟧]*⟧")
CITATION = re.compile(r"\[([a-z]+\d{4}[a-z]?(?:; [a-z]+\d{4}[a-z]?)*)\]")
DISPLAY = re.compile(r"\((\d{1,2}|[A-C]\d)\)")


def without_marks(cell: str) -> str:
    """A cell without the paper's awaits marks, which go when their results land."""
    return MARK.sub("", cell)


def cell(text_: str, numbers: list | None = None, variables: list | None = None) -> str:
    r"""A table cell set as LaTeX: each numeral `numbers` names, as [phrase, numeral, key], printed by \val{key};
    each variable `variables` names, as [phrase, name], read as one inside its phrase, where English might read it as
    a word (a, it); citations [key; key] by \cite; a display's number (n) by \eqref; the mathematics by the table
    above."""
    for phrase, numeral, key in numbers or []:
        if phrase not in text_:
            raise ValueError(f"the phrase {phrase!r} is not in the cell {text_!r}")
        text_ = text_.replace(phrase, phrase.replace(numeral, f"⟪val:{key}⟫", 1), 1)
    for phrase, name in variables or []:
        if phrase not in text_:
            raise ValueError(f"the phrase {phrase!r} is not in the cell {text_!r}")
        marked = re.sub(rf"(?<![A-Za-z]){re.escape(name)}(?![A-Za-z])", f"⟪var:{name}⟫", phrase)
        text_ = text_.replace(phrase, marked, 1)
    cites = {}
    for m in list(CITATION.finditer(text_))[::-1]:
        token = f"⟪cite:{len(cites)}⟫"
        cites[token] = r"\cite{" + m.group(1).replace("; ", ",") + "}"
        text_ = text_[:m.start()] + token + text_[m.end():]
    refs = {}
    for m in list(DISPLAY.finditer(text_))[::-1]:
        token = f"⟪ref:{len(refs)}⟫"
        refs[token] = rf"\eqref{{eq:{m.group(1)}}}"
        text_ = text_[:m.start()] + token + text_[m.end():]
    out = text(text_)
    for token, setting in {**cites, **refs}.items():
        out = out.replace(token, setting)
    return out


# --- a docstring's ASCII mathematics, for the notebooks ---------------------------------------------------------------
# The code's docstrings write their mathematics in ASCII, readable as code: N_n = (1 - U/2n)^(2n), beta, sqrt, <=. Each
# spelled letter and operator is read onto the table's own setting above (a Greek letter's name is its command's, as
# the table sets the letter), so a formula is set alike in the paper, its tables and the notebooks.
SPELLED = {command.lstrip("\\").removeprefix("var"): command for command in GREEK.values()}
SPELLED.update({"eps": SPELLED["epsilon"], "lam": SPELLED["lambda"], "zeta": r"\zeta", "iota": r"\iota",
                "upsilon": r"\upsilon", "Xi": r"\Xi", "Sigma": r"\Sigma", "Upsilon": r"\Upsilon"})
NAMES = {
    "sqrt": r"\sqrt", "lap": r"{\nabla^2}", "grad": SYMBOLS["∇"], "curl": r"\nabla\times", "div": r"\nabla\cdot",
    "nabla": SYMBOLS["∇"], "partial": SYMBOLS["∂"], "hbar": SYMBOLS["ℏ"], "box": r"\Box", "int": SYMBOLS["∫"],
    "sum": r"\sum", "prod": r"\prod", "oo": SYMBOLS["∞"], "infinity": SYMBOLS["∞"], "dagger": r"\dagger",
    "perp": r"\perp", "Tr": r"\mathop{\mathrm{Tr}}", "tr": r"\mathop{\mathrm{tr}}", "diag": r"\mathop{\mathrm{diag}}",
    "mean": r"\mathop{\mathrm{mean}}", "conj": r"\mathop{\mathrm{conj}}", "Re": r"\mathop{\mathrm{Re}}",
    "Im": r"\mathop{\mathrm{Im}}", "det": r"\det", "max": r"\max", "min": r"\min", "exp": r"\exp", "ln": r"\ln",
    "log": r"\log", "sin": r"\sin", "cos": r"\cos", "tan": r"\tan", "sinh": r"\sinh", "cosh": r"\cosh",
    "tanh": r"\tanh",
}
SHY = {"sum", "mean", "box", "int", "max", "min", "div", "Re", "Im", "tr", "det", "infinity", "lap", "curl", "grad",
       "conj", "prod", "partial"}   # names English also uses: mathematics only beside mathematics
SPELLED_OPERATORS = {"<=": "≤", ">=": "≥", "+-": "±", "-+": "∓", "->": "→", "!=": "≠"}
ASCII_OPERATORS = {"<<": r"\ll", ">>": r"\gg", "...": r"\dots", "~": r"\sim", "(x)": SYMBOLS["⊗"]}
OPERATOR_WORDS = {"=", "+", "-", "*", "/", "<", ">", "|", ".", *SPELLED_OPERATORS, *ASCII_OPERATORS}
TWO_LETTER_WORDS = {"of", "to", "in", "at", "is", "by", "or", "on", "as", "be", "an", "it", "if", "we", "no", "up",
                    "so", "do", "he", "me", "my", "us", "am", "go"}
SPAN_PUNCTUATION = ",;:."
CODE_SPAN = re.compile(r"`[^`]*`")
PATH_SEGMENT = re.compile(r"[a-z][\w.\-]{2,}")
MATH_MARKS = set("/^_()[]=+|<>'*")
ARTICLES = ("a", "A", "I")
LABELLED = ("Figure", "Figures", "Table", "Tables", "Appendix", "Display", "Eq.", "Eqs.", "Section")
ASCII_TOKEN = re.compile(r"[A-Za-z]+\d*|\d+(?:\.\d+)?|\.\.\.|<=|>=|\+-|-\+|->|!=|<<|>>|\(x\)|\s+|.")


def _bare(word: str) -> str:
    """A word without its trailing punctuation."""
    while len(word) > 1 and word[-1] in SPAN_PUNCTUATION:
        word = word[:-1]
    return word


def _depth(text_: str) -> int:
    return text_.count("(") + text_.count("[") - text_.count(")") - text_.count("]")


def is_path(word: str) -> bool:
    """Whether a word is a file's or a folder's path in the deposit (compute/levels.py, compute/inputs/), which a
    notebook sets as code."""
    core = _bare(word).strip("()[]").rstrip("/")
    parts = core.split("/")
    return len(parts) > 1 and all(PATH_SEGMENT.fullmatch(p) for p in parts)


def is_identifier(word: str) -> bool:
    """Whether a word is a code identifier rather than mathematics: lower-case snake case opening with a word that
    names no letter or function (lapse_at_n_levels), or holding two words of three letters or more, the later ones
    naming no letter (mean_rate, not omega_lambda)."""
    parts = _bare(word).strip("()[]").split("_")
    if len(parts) < 2 or not all(p.isalnum() and p == p.lower() for p in parts) or not parts[0].isalpha():
        return False
    if len(parts[0]) >= 3 and parts[0] not in SPELLED and parts[0] not in NAMES:
        return True
    return sum(len(p) >= 3 and p.isalpha() for p in parts) >= 2 and not any(p in SPELLED for p in parts[1:])


def _mathematical_run(run: str, scripted: bool) -> bool:
    return scripted or run in SPELLED or run in NAMES or (len(run) <= 2 and run not in TWO_LETTER_WORDS) or \
        (run.isupper() and len(run) <= 3)


def _mathematical_word(word: str) -> bool:
    """Whether a word of a docstring reads as mathematics."""
    core = _bare(word)
    if core.endswith("'s"):   # a possessive: its word's own reading
        base = core[:-2].strip("()[]")
        return base in SPELLED or (len(base) == 1 and base not in ARTICLES) or bool(set(base) & MATH_MARKS - {"'"})
    c = core.strip("()[]")
    if not c or is_path(core) or is_identifier(core):
        return False
    if any(ch in SYMBOLS or ch in GREEK for ch in c):
        return True
    if c.isalpha():
        return c in SPELLED or (c in NAMES and c not in SHY) or (len(c) == 1 and c not in ARTICLES)
    if re.fullmatch(r"[-+](?:[A-Za-z]|" + "|".join([*SPELLED, *NAMES]) + r")", c):   # -b, -kappa, -cos
        return True
    if re.fullmatch(r"[A-Za-z]'+|(?:[A-Za-z]|" + "|".join(SPELLED) + r")\d+'*", c):   # u', m1, phi2
        return True
    if re.fullmatch(r"[-+]{1,2}\d+(?:[./]\d+)?|[-+]?\d+/\d+|[-+]?\d+[A-Za-z]{1,2}", c):  # +-1, -1/2, 2U, -2U
        return True
    if not (set(c) & MATH_MARKS or re.search(r"\d", c)):
        return False
    runs = [(m.group(0), m.start()) for m in re.finditer(r"[A-Za-z]+", c)]
    if not runs:
        return bool(set(c) & MATH_MARKS - set("()[]")) and bool(re.search(r"\d", c))
    if all(_mathematical_run(r, start > 0 and c[start - 1] in "^_") for r, start in runs):
        return True
    call = re.fullmatch(r"[-+]?([A-Za-z]+)\(.*", c)   # a call of a named function: sin(a, mean(S)
    return bool(call and (call.group(1) in SPELLED or call.group(1) in NAMES))


def _kinds(text_: str, words: list[tuple[int, int]]) -> list[str]:
    """Each word's kind: an operator, mathematics, a number, a name English also uses, or prose; a number, such a name
    or a, A and I joining a formula only beside one."""
    kinds = []
    for start, end in words:
        word = text_[start:end]
        core = _bare(word) if word != "." else word
        named = kinds and _bare(text_[words[len(kinds) - 1][0]:words[len(kinds) - 1][1]]) in LABELLED
        if named and re.fullmatch(r"\(?[A-Z]?\d+[a-z]?\)?", core):   # Figure A1, Table B1: a label, not a formula
            kinds.append("text")
        elif core in OPERATOR_WORDS:
            kinds.append("op")
        elif _mathematical_word(word):
            kinds.append("math")
        elif re.fullmatch(r"[(\[]?\d+(?:\.\d+)?[)\]]?", core):
            kinds.append("number")
        elif core.strip("()") in NAMES or core.strip("()") in ARTICLES:
            kinds.append("shy")
        else:
            kinds.append("text")
    for _ in range(2):
        for i, kind in enumerate(kinds):
            left = kinds[i - 1] if i else None
            right = kinds[i + 1] if i + 1 < len(kinds) else None
            word = text_[words[i][0]:words[i][1]]
            open_left = bool(i) and text_[words[i - 1][1] - 1] not in SPAN_PUNCTUATION
            beside = [_bare(text_[words[k][0]:words[k][1]]) for k in (i - 1, i + 1) if 0 <= k < len(words)]
            if kind == "number" and ("op" in (left, right) or "sqrt" in beside
                                     or (right == "math" and word[-1] not in SPAN_PUNCTUATION)):
                kinds[i] = "math"
            elif kind == "shy" and _bare(word).strip("()") in ARTICLES:
                if right == "op" or left == "op" or (left == "math" and open_left and right in ("math", "op")):
                    kinds[i] = "math"
            elif kind == "shy" and (right == "math" or left == "op"):
                kinds[i] = "math"
    return kinds


def _trimmed(text_: str, start: int, end: int) -> tuple[int, int]:
    """A formula's span without its trailing punctuation, an unmatched bracket at either end, a bracket left open
    inside it, or a possessive after it."""
    while end > start and text_[end - 1] in SPAN_PUNCTUATION and not text_[start:end].endswith("..."):
        end -= 1
    while end > start and text_[end - 1] in ")]" and _depth(text_[start:end]) < 0:
        end -= 1
    while text_[start] in "([" and _depth(text_[start:end]) > 0:
        start += 1
    if _depth(text_[start:end]) > 0:   # an open bracket the formula never closes: it stops before it
        cut = end
        while _depth(text_[start:cut]) > 0:
            cut = max(text_.rfind("(", start, cut), text_.rfind("[", start, cut))
        end = start + len(text_[start:cut].rstrip())
    if text_[start:end].endswith("'s"):
        end -= 2
    return start, end


def docstring_formulas(text_: str) -> list[tuple[int, int]]:
    """The formulas of a run of a docstring's prose, as (start, end) spans: maximal runs of mathematical words joined
    across single spaces, an open bracket carrying the run to its close."""
    words = [(m.start(), m.end()) for m in re.finditer(r"\S+", text_)]
    kinds = _kinds(text_, words)
    spans, i = [], 0
    while i < len(words):
        if kinds[i] not in ("math", "op"):
            i += 1
            continue
        j = i
        while j + 1 < len(words):
            depth = _depth(text_[words[i][0]:words[j][1]])
            word = text_[words[j][0]:words[j][1]]
            if depth <= 0 and (word[-1] in ",;:" or (word.endswith(".") and word not in (".", "..."))):
                break
            if kinds[j + 1] in ("math", "op") or (depth > 0 and kinds[j + 1] in ("number", "shy")):
                j += 1
                continue
            break
        start, end = _trimmed(text_, words[i][0], words[j][1])
        body = text_[start:end]
        if body.strip() and not all(k == "op" for k in kinds[i:j + 1]) and re.search(r"[A-Za-z0-9]", body):
            spans.append((start, end))
        i = j + 1
    return spans


def _spelled(part: str) -> str:
    return SPELLED[part] + " " if part in SPELLED else NAMES[part] + " " if part in NAMES else part


def _ascii_script(s: str, i: int, mark: str) -> tuple[str, int]:
    """The script after ^ or _ at s[i]: a bracketed group; ± or ∓; a power's digits (d^2R is d squared, then R), or a
    letter's letters; an index's letters and digits, with a pair after a comma (ij,kl)."""
    if s.startswith("(", i):
        depth, j = 0, i
        while j < len(s):
            depth += {"(": 1, ")": -1}.get(s[j], 0)
            if depth == 0:
                break
            j += 1
        return docstring_latex(s[i + 1:j]), j + 1
    if s[i:i + 2] in ("+-", "-+"):
        return SYMBOLS[SPELLED_OPERATORS[s[i:i + 2]]], i + 2
    pattern = r"[-+]?\d+(?:\.\d+)?|[-+]?[A-Za-z]+\d*|[-+*']" if mark == "^" else \
        r"[-+]?[A-Za-z0-9]+(?:,[A-Za-z0-9]+)?|[-+*']"
    m = re.compile(pattern).match(s, i)
    if not m:
        return "", i
    return "".join(_spelled(p) for p in re.findall(r"[A-Za-z]+|\d+|.", m.group(0))).strip(), m.end()


def docstring_latex(formula: str) -> str:
    """One formula of a docstring set as LaTeX mathematics (without its dollars): its letters and symbols by the
    table, the spelled ones by their spellings, a script's group braced, <x> as a mean or a bracket of a state."""
    s, out, i = formula, [], 0
    while i < len(s):
        m = ASCII_TOKEN.match(s, i)
        token = m.group(0)
        if token in ("^", "_"):
            body, i = _ascii_script(s, i + 1, token)
            out.append(f"{token}{{{body}}}")
            continue
        if token == "sqrt":
            k = m.end()
            while k < len(s) and s[k] == " ":
                k += 1
            if s.startswith("(", k):
                body, i = _ascii_script(s, k, "^")
            else:
                argument = ASCII_TOKEN.match(s, k) if k < len(s) else None
                body, i = (docstring_latex(argument.group(0)), argument.end()) if argument else ("", k)
            out.append(r"\sqrt{" + body + "}")
            continue
        before, after = s[i - 1] if i else "", s[i + 1] if i + 1 < len(s) else ""
        if token == "<" and after and after not in " =":
            out.append(r"\langle ")
        elif token == ">" and before and before not in " -=":
            out.append(r"\rangle ")
        elif token == "*" and (before.isalnum() or before == ")") and not after.isalnum():
            if after == "^" and out:   # r*^2: the starred letter, then its power
                out[-1] = "{" + out[-1] + "^{*}}"
            else:
                out.append("^{*}")
        elif token == "*":
            out.append(SYMBOLS["·"] + " ")
        elif token in SPELLED_OPERATORS:
            out.append(SYMBOLS[SPELLED_OPERATORS[token]] + " ")
        elif token in ASCII_OPERATORS:
            out.append(ASCII_OPERATORS[token] + " ")
        elif token == "." and before == " " and after == " ":
            out.append(SYMBOLS["·"] + " ")
        elif token in ("%", "#", "&", "$", "{", "}"):
            out.append("\\" + token)
        elif token in GREEK or token in SYMBOLS:
            out.append({**GREEK, **SYMBOLS}[token] + " ")
        elif re.fullmatch(r"[A-Za-z]+\d*", token):
            name, digits = re.fullmatch(r"([A-Za-z]+)(\d*)", token).groups()
            if name in SPELLED or name in NAMES:
                out.append(_spelled(name))
            elif len(name) > 2 and not name.isupper():
                out.append(r"\mathrm{" + name + "}")
            else:
                out.append(name)
            if digits:
                out.append(f"_{{{digits}}}")
        else:
            out.append(token)
        i = m.end()
    tex = re.sub(r" +", " ", "".join(out)).strip()
    return re.sub(r"(\\[A-Za-z]+) ([_^'])", r"\1\2", tex)


MARKDOWN_ESCAPES = str.maketrans({"*": r"\*", "_": r"\_", "<": "&lt;", ">": "&gt;", "$": r"\$", "\\": "\\\\",
                                  "#": r"\#"})


def _docstring_prose(run: str) -> str:
    """Prose between formulas, its Markdown characters escaped and each path or identifier set as code."""
    out = []
    for piece in re.split(r"(\s+)", run):
        core = _bare(piece)
        name = core.lstrip("([").rstrip(")]")
        if name and (is_path(name) or is_identifier(name)):
            lead = core.index(name)
            out.append(core[:lead] + f"`{name}`" + core[lead + len(name):] + piece[len(core):])
        else:
            out.append(piece.translate(MARKDOWN_ESCAPES))
    return "".join(out)


def docstring_text(run: str) -> str:
    """A run of a docstring's prose as Markdown, each formula set as $...$ and its code spans kept."""
    out, last, parts = [], 0, []
    for m in CODE_SPAN.finditer(run):
        parts += [(last, m.start(), False), (m.start(), m.end(), True)]
        last = m.end()
    parts.append((last, len(run), False))
    for a, b, code in parts:
        piece = run[a:b]
        if code:
            out.append(piece)
            continue
        position = 0
        for start, end in docstring_formulas(piece):
            out += [_docstring_prose(piece[position:start]), "$" + docstring_latex(piece[start:end]) + "$"]
            position = end
        out.append(_docstring_prose(piece[position:]))
    return "".join(out)


DISPLAY_TAG = re.compile(r"\s*\(([A-Z]?\d+[a-z]?)\)\s*$")
COMMAND_LINE = re.compile(r"^(?:python|make|lake|pip|git)\s")


def docstring_display(line: str) -> str:
    """An indented line of a docstring as display mathematics: its label (C1) its tag, a wide space a quad."""
    tag = DISPLAY_TAG.search(line)
    parts = re.split(r"\s{2,}", (line[:tag.start()] if tag else line).strip())
    tex = r" \quad ".join(docstring_latex(part) for part in parts)
    return "$$" + tex + (rf" \tag{{{tag.group(1)}}}" if tag else "") + "$$"


def docstring(doc: str) -> str:
    """A docstring as Markdown with its mathematics set: each paragraph's formulas in $...$, an indented line as
    display mathematics, a command line as code, and a list as a list."""
    blocks = []
    for block in re.split(r"\n\s*\n", doc.strip("\n")):
        prose, items, commands, item_indent = [], [], [], 0

        def flush():
            if prose:
                blocks.append(docstring_text(" ".join(p.strip() for p in prose)))
            if items:
                blocks.append("\n".join("- " + docstring_text(item) for item in items))
            if commands:
                blocks.append("```\n" + "\n".join(commands) + "\n```")
            prose.clear(), items.clear(), commands.clear()
        for line in block.splitlines():
            stripped, indent = line.strip(), len(line) - len(line.lstrip(" "))
            if re.match(r"\s*- ", line):
                if prose or commands:
                    flush()
                items.append(stripped[2:])
                item_indent = indent
            elif items and indent > item_indent:
                items[-1] += " " + stripped
            elif indent >= 4 and COMMAND_LINE.match(stripped):
                if prose or items:
                    flush()
                commands.append(stripped)
            elif indent >= 4:
                flush()
                blocks.append(docstring_display(stripped))
            else:
                if items or commands:
                    flush()
                prose.append(line)
        flush()
    return "\n\n".join(blocks)
