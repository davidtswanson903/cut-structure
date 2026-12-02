r"""Each computed value set against its record: the deviation in standard errors, or the margin to a bound.

A record is one file in records/, `<key>.yaml`, the key naming the measurement and its quantity
(`planetary-ephemerides.beta`). Every record carries:
  - `kind`, what its source states: `measurement` (a value with its uncertainty), `bound` (limits at a stated
    confidence), `outcome` (a statistic comparing hypotheses), or `absent` (no measurement exists: where it was
    searched, and when);
  - `role`, what it does here: `tests` a reading, `selects` a freedom, `bounds` a freedom, `context` (never a
    conformance target) or `annotation` (nothing rests on it);
  - `quantity`, `unit`, `source` (the citation as the paper gives it), `identifier` (DOI, arXiv with its version),
    `checked` (against the source's text, its abstract, or a secondary source that quotes it), and `checked_against`
    (what was read, and where);
  - `measured` (what the instrument measured) and `chain`, the links from it to the value the source reports, each
    `apparatus` or `interpreted`; an interpreted link names its `model` and how the systems stand to it, `sanctioned`:
    `systems` (built from their equations), `coincides` (shown equal to theirs at the record's precision) or
    `stepping stone` (a taken model), and a stepping stone says whether it `moves_verdict`, with `why`; a link that
    bears on some readings only lists them in `readings`;
  - `forms`, each form the source states its result in (datasets, priors, events, combinations), each with an `id`,
    a `label`, `where` in the source it is stated, and `cited: true` on the one the paper cites; a form from another
    source names its own `source` and `identifier`, and a form's own `chain` adds its links. A measurement's form
    holds `value` and `uncertainty` (a number, or [below, above]) at its `confidence` (one standard error unless
    stated), and a `count` where the source states one; or a `derive` from stated components. A bound's form holds
    `lower` and `upper` (or `limit`, on the magnitude) at its `confidence`, or none where it is a window, not a
    statistic. An outcome's form holds its `statistic` and its `alternatives`, each with its `value` and `error` and
    whether it `contains` the reading's hypothesis.
An absent record holds `searched` instead of forms. A `selects` record names the freedom in `selects`, a `bounds`
record in `bounds`.

A computation module offers the values a record tests by `CONFORMS()`, {record: {reading: value}}, one module per
record; a value is a number, {"at_most": x} for a reading that bounds (with "ideal": true where x is its value at an
ideal source), {"departure": d, "tolerance": t} for a departure against the tolerance the record gives,
{"hypothesis": h} for an outcome, {"selects": freedom} or {"bounds": {...}} for the reading that holds the freedom.

The bar is two standard deviations, the paper's own (compute/inputs/conformance.toml). A reading within it is met;
beyond it, it departs, naming the reading; where the deviation's own error, from the record's count, crosses the bar,
undecided. Readings that differ yet all lie within the bar each stay met, with the note that the record does not
separate them. A bound is read at its two-standard-deviation equivalent
(a window, which states no confidence, at its edges): met inside it, undecided between it and a wider stated limit
(one at a confidence above the bar's), and departing outside both. Where a stepping stone moves the
verdict, the record reads open, modelled under that model, and the deviation is the comparator's.

    python -m compute.conformance    write tables/conformance.tex: each record, form and reading, and its verdict
"""
from __future__ import annotations

import math
import re
import statistics

import yaml

from compute import ROOT, computations, inputs

RECORDS = ROOT / "records"
KINDS = ("measurement", "bound", "outcome", "absent")
ROLES = ("tests", "selects", "bounds", "context", "annotation")
CHECKED = ("text", "abstract", "secondary")
LINKS = ("apparatus", "interpreted")
SANCTIONS = ("systems", "coincides", "stepping stone")
COMMON = ("kind", "role", "quantity", "unit", "source", "identifier", "checked", "checked_against")
MEASURED = ("measured", "chain", "forms")
ONE_SIGMA = math.erf(1 / math.sqrt(2))  # 0.6827, one standard error
READINGS = {"filtered": "the filtered system", "field": "the field equations", "field-one-level":
            "the field equations at one level", "field-levels": "the field equations at n levels",
            "general-relativity": "general relativity", "two-ended": "the systems' two-ended whole",
            "independent-settings": "settings independent of the state", "one-turn": "one quarter turn for the whole",
            "turn-per-source": "a quarter turn per source", "minimal-coupling": "minimal coupling",
            "pauli-term": "a Pauli term", "quantum-theory": "complex quantum theory"}


# --- reading the records ----------------------------------------------------------------------------------------------
def records(folder=None) -> dict[str, dict]:
    """Every record in records/ (or the folder given), by its key, the file's name."""
    folder = RECORDS if folder is None else folder
    return {p.stem: yaml.safe_load(p.read_text(encoding="utf-8")) or {} for p in sorted(folder.glob("*.yaml"))}


def record(key: str) -> dict | None:
    """One record, by its key; the one reader every computation that needs a record's value goes through."""
    path = RECORDS / f"{key}.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else None


def bar() -> float:
    """The bar, in standard deviations: the paper's two."""
    return float(inputs("conformance")["deviations"])


def cited_form(found: dict) -> dict:
    """The form the paper cites, or the first where it cites none."""
    forms = found.get("forms") or []
    return next((f for f in forms if f.get("cited")), forms[0] if forms else {})


def z_two_sided(confidence: float) -> float:
    """The standard normal quantile a two-sided interval at the confidence spans either side, 1 at one standard
    error."""
    return statistics.NormalDist().inv_cdf((1 + confidence) / 2)


def z_one_sided(confidence: float) -> float:
    """The quantile a one-sided limit at the confidence lies at."""
    return statistics.NormalDist().inv_cdf(confidence)


def _pair(uncertainty) -> tuple[float, float]:
    """An uncertainty as (below, above)."""
    if isinstance(uncertainty, (list, tuple)):
        return float(uncertainty[0]), float(uncertainty[1])
    return float(uncertainty), float(uncertainty)


def _component(stated: dict) -> tuple[float, tuple[float, float]]:
    """A stated component's value and its errors below and above: its `uncertainty`, or its separately stated
    `uncertainties` (statistical and systematic) added in quadrature."""
    if "uncertainties" in stated:
        error = math.hypot(*(float(u) for u in stated["uncertainties"]))
        return float(stated["value"]), (error, error)
    return float(stated["value"]), _pair(stated["uncertainty"])


def _scale(stated) -> float:
    """A stated rescaling: a number, or [a, b] for a/b (a distance over the one a mass was stated at)."""
    if isinstance(stated, (list, tuple)):
        return float(stated[0]) / float(stated[1])
    return float(stated)


def _month(text: str) -> float:
    """A month 'YYYY-MM' as a year with its fraction, the month's middle."""
    year, month = (int(p) for p in str(text).split("-")[:2])
    return year + (month - 0.5) / 12


def ratio_minus_one(numerator, denominator, scale=1.0) -> tuple[float, float, float]:
    """a/(b s) - 1 for stated a +- da and b +- db (each a number or [below, above], or statistical and systematic
    errors in quadrature), s a stated rescaling of b, with its errors below and above from the relative errors in
    quadrature: the ratio falls with a's lower error and b's upper one."""
    a, (a_lo, a_hi) = _component(numerator)
    b, (b_lo, b_hi) = _component(denominator)
    b = b * scale
    b_lo, b_hi = b_lo * scale, b_hi * scale
    ratio = a / b
    below = ratio * math.hypot(a_lo / a, b_hi / b)
    above = ratio * math.hypot(a_hi / a, b_lo / b)
    return ratio - 1, below, above


def ratio(numerator, denominator) -> tuple[float, float, float]:
    """a/b for a stated a +- da and an exact b."""
    a, (a_lo, a_hi) = float(numerator["value"]), _pair(numerator["uncertainty"])
    b = float(denominator["value"])
    return a / b, a_lo / abs(b), a_hi / abs(b)


def rate_of_change(earlier, later) -> tuple[float, float, float]:
    """(v2 - v1)/(t2 - t1) for two stated values over two stated spans of months, each read at its span's middle, the
    errors added in quadrature."""
    t1 = (_month(earlier["span"][0]) + _month(earlier["span"][1])) / 2
    t2 = (_month(later["span"][0]) + _month(later["span"][1])) / 2
    v1, v2 = float(earlier["value"]), float(later["value"])
    error = math.hypot(max(_pair(earlier["uncertainty"])), max(_pair(later["uncertainty"]))) / (t2 - t1)
    return (v2 - v1) / (t2 - t1), error, error


def chsh_from_counts(counts) -> tuple[float, float, float, int]:
    """S = |E11 + E12 + E21 - E22| (Clauser and others 1969) from the coincidence counts of each pair of settings
    (++, +-, -+, --), each E = (N++ + N-- - N+- - N-+)/N, and its standard error from the binomial variance of each correlation,
    (1 - E^2)/N, summed; the total count."""
    values, variance, total = [], 0.0, 0
    for pair in ("11", "12", "21", "22"):
        pp, pm, mp, mm = (int(x) for x in counts[pair])
        n = pp + pm + mp + mm
        e = (pp + mm - pm - mp) / n
        values.append(e)
        variance += (1 - e * e) / n
        total += n
    s = abs(values[0] + values[1] + values[2] - values[3])
    return s, math.sqrt(variance), math.sqrt(variance), total


def one_sided_p(value, p, bound) -> tuple[float, float, float]:
    """A stated value with the source's one-sided p-value against a stated bound, as the standard error that gives that
    p-value under a Gaussian reading: (value - bound)/z(1 - p)."""
    error = (float(value) - float(bound)) / statistics.NormalDist().inv_cdf(1 - float(p))
    return float(value), error, error


DERIVATIONS = {"ratio-minus-one": lambda c: ratio_minus_one(c["numerator"], c["denominator"], _scale(c.get("scale", 1))),
               "ratio": lambda c: ratio(c["numerator"], c["denominator"]),
               "rate-of-change": lambda c: rate_of_change(c["earlier"], c["later"]),
               "chsh-from-counts": lambda c: chsh_from_counts(c["counts"]),
               "one-sided-p": lambda c: one_sided_p(c["value"], c["p"], c["bound"])}


def resolved(form: dict, kind: str) -> dict:
    """A form in one standard: a measurement's value with its standard errors below and above (a stated interval at
    another confidence read as a Gaussian's), its count; a bound's edges at its confidence and their two-standard-
    deviation equivalents; an outcome's alternatives."""
    out = {"id": form.get("id"), "label": form.get("label"), "cited": bool(form.get("cited"))}
    if kind == "measurement":
        if "derive" in form:
            found = DERIVATIONS[form["derive"]](form["components"])
            value, below, above = found[:3]
            count = found[3] if len(found) > 3 else form.get("count")
            confidence = ONE_SIGMA
        else:
            value, (below, above) = float(form["value"]), _pair(form["uncertainty"])
            count, confidence = form.get("count"), float(form.get("confidence") or ONE_SIGMA)
        z = 1.0 if confidence == ONE_SIGMA else z_two_sided(confidence)  # one standard error, exactly
        out.update(value=value, below=below / z, above=above / z, count=count, real_bound=form.get("real_bound"))
    elif kind == "bound":
        confidence = form.get("confidence")
        if "limit" in form:
            lower, upper, center = -float(form["limit"]), float(form["limit"]), 0.0
        elif "interval" in form:
            center = float(form["value"])
            below, above = _pair(form["interval"])
            lower, upper = center - below, center + above
        else:
            lower = float(form["lower"]) if form.get("lower") is not None else -math.inf
            upper = float(form["upper"]) if form.get("upper") is not None else math.inf
            center = float(form["value"]) if form.get("value") is not None else 0.0
        out.update(lower=lower, upper=upper, confidence=confidence)
        if confidence is None:
            out.update(lower_bar=lower, upper_bar=upper)
        else:
            one_sided = math.isinf(lower) or math.isinf(upper)
            z = z_one_sided(float(confidence)) if one_sided else z_two_sided(float(confidence))
            widen = bar() / z
            out.update(lower_bar=center + (lower - center) * widen if not math.isinf(lower) else lower,
                       upper_bar=center + (upper - center) * widen if not math.isinf(upper) else upper)
    elif kind == "outcome":
        out.update(statistic=form.get("statistic"), alternatives=form.get("alternatives") or [])
    return out


# --- the computed side ------------------------------------------------------------------------------------------------
def computed() -> dict[str, dict]:
    """Each record's readings, {record: {reading: value}}, from the one computation that offers it."""
    out: dict[str, dict] = {}
    for module in computations():
        for key, readings in (module.CONFORMS() if hasattr(module, "CONFORMS") else {}).items():
            if key in out:
                raise ValueError(f"two computations offer readings for the record {key}")
            out[key] = readings
    return out


# --- the verdict ------------------------------------------------------------------------------------------------------
def open_models(found: dict, form: dict | None = None, reading: str | None = None) -> list[str]:
    """The taken models that move a reading's verdict on a form: the stepping stones, of the record's chain and the
    form's own, that say so and bear on that reading."""
    links = list(found.get("chain") or []) + list((form or {}).get("chain") or [])
    return [link["model"] for link in links
            if link.get("type") == "interpreted" and link.get("sanctioned") == "stepping stone"
            and link.get("moves_verdict") and (reading is None or reading in (link.get("readings") or [reading]))]


def deviation(value, form: dict) -> tuple[float, float]:
    """(computed - recorded)/sigma, sigma the record's error on the side the computed value lies; for a reading that
    bounds ({"at_most": x}), (recorded - x)/sigma, positive beyond the bound. With it, the deviation's own error from
    the record's count, |d|/sqrt(2(N - 1)), zero where no count is stated."""
    if isinstance(value, dict):
        limit = float(value["at_most"])
        d = (form["value"] - limit) / form["above" if form["value"] < limit else "below"]
    else:
        c = float(value)
        d = (c - form["value"]) / (form["above"] if c > form["value"] else form["below"])
    count = form.get("count")
    error = abs(d) / math.sqrt(2 * (count - 1)) if count and count > 1 else 0.0
    return d, error


def _within(d: float, error: float, limit: float) -> str:
    """met, departs or undecided for a deviation against the bar, beyond it only when positive for a bounding
    reading's signed deviation."""
    if abs(abs(d) - limit) < error:
        return "undecided"
    return "met" if abs(d) <= limit else "departs"


def reading_verdict(value, form: dict, kind: str, role: str, found: dict) -> dict:
    """One reading against one form: its deviation or margin, and its verdict before the chain is read."""
    limit = bar()
    if isinstance(value, dict) and "selects" in value:
        selection = found["selects"]
        chosen = form["value"] - float(selection.get("offset", 0.0))
        return {"verdict": "selects", "selected": chosen, "error": max(form["below"], form["above"]),
                "freedom": selection["freedom"]}
    if isinstance(value, dict) and "bounds" in value:
        held = value["bounds"]
        return {"verdict": "bounds", "freedom": held["freedom"], "relation": held.get("relation", "at least"),
                "bounded": (held.get("by_form") or {}).get(form["id"]), "unit": held.get("unit", "")}
    if kind == "measurement":
        d, error = deviation(value, form)
        if isinstance(value, dict):  # a reading that bounds: departs only beyond its bound
            verdict = "undecided" if abs(d - limit) < error else ("met" if d <= limit else "departs")
            ideal = None
            if value.get("ideal"):
                ideal = (float(value["at_most"]) - form["value"]) / form["above"]
            return {"verdict": verdict, "deviation": d, "error": error, "ideal": ideal}
        return {"verdict": _within(d, error, limit), "deviation": d, "error": error}
    if kind == "bound":
        if isinstance(value, dict) and "departure" in value:
            margin = float(value["tolerance"]) - float(value["departure"])
            return {"verdict": "met" if margin >= 0 else "departs", "margin": margin,
                    "departure": float(value["departure"]), "tolerance": float(value["tolerance"])}
        c = float(value)
        inside = form["lower"] <= c <= form["upper"]
        inside_bar = form["lower_bar"] <= c <= form["upper_bar"]
        margin = min(c - form["lower"], form["upper"] - c)
        return {"verdict": "met" if inside_bar else ("undecided" if inside else "departs"), "margin": margin}
    if kind == "outcome":
        hypothesis = value["hypothesis"] if isinstance(value, dict) else value
        rows = []
        for alternative in form["alternatives"]:
            v, e = float(alternative["value"]), float(alternative["error"])
            if alternative.get("contains"):
                state = "undecided"
            elif v + e < 0:
                state = "met"
            elif v - e > 0:
                state = "departs"
            else:
                state = "undecided"
            rows.append((alternative["hypothesis"], v, e, state))
        disjoint = [r[3] for r in rows if not any(a["hypothesis"] == r[0] and a.get("contains")
                                                   for a in form["alternatives"])]
        verdict = "departs" if "departs" in disjoint else ("met" if disjoint and all(s == "met" for s in disjoint)
                                                          else "undecided")
        return {"verdict": verdict, "alternatives": rows, "hypothesis": hypothesis}
    raise ValueError(f"no verdict for a {kind} record")


def verdicts(key: str, found: dict, readings: dict) -> list[dict]:
    """Every form and reading of one record, with its verdict: the chain's taken models making it open, and
    readings that differ yet all lie within the bar noted as not separated by the record, each still met."""
    kind, role = found["kind"], found["role"]
    if kind == "absent" or role in ("context", "annotation") or not readings:
        return []
    out = []
    for raw in found["forms"]:
        form = resolved(raw, kind)
        rows = []
        for reading, value in readings.items():
            row = {"record": key, "form": form, "reading": reading, "value": value,
                   **reading_verdict(value, form, kind, role, found)}
            rows.append(row)
        plain = [r for r in rows if isinstance(r["value"], (int, float)) and "deviation" in r]
        met = [r for r in plain if r["verdict"] == "met"]
        if len({round(float(r["value"]), 12) for r in met}) > 1:
            for r in met:
                r["note"] = "the record does not separate the readings"
        for r in rows:
            r["prior"] = r["verdict"]
            models = open_models(found, raw, r["reading"])
            if models and r["verdict"] in ("met", "departs", "undecided"):
                r["verdict"] = "open, modelled under " + "; ".join(models)
        out += rows
    return out


def all_verdicts(found: dict | None = None, readings: dict | None = None) -> list[dict]:
    """Every record's rows."""
    found = records() if found is None else found
    readings = computed() if readings is None else readings
    return [row for key, r in found.items() for row in verdicts(key, r, readings.get(key) or {})]


def cited() -> dict[str, dict]:
    """Each record's cited form, resolved: the values the paper's cited figures are checked against."""
    out = {}
    for key, found in records().items():
        if found.get("kind") in ("measurement", "bound") and found.get("forms"):
            form = resolved(cited_form(found), found["kind"])
            out[key] = {k: v for k, v in form.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return out


# --- the record's own checks ------------------------------------------------------------------------------------------
def _is_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _form_problems(where: str, form: dict, kind: str) -> list[str]:
    out = [f"{where} lacks {f}" for f in ("id", "label", "where") if not form.get(f)]
    if kind == "measurement":
        if "derive" in form:
            if form["derive"] not in DERIVATIONS:
                out.append(f"{where}: derive {form['derive']!r} is not one of {', '.join(DERIVATIONS)}")
            elif not isinstance(form.get("components"), dict):
                out.append(f"{where}: a derived form states its components")
        elif not _is_number(form.get("value")):
            out.append(f"{where}: a measurement's value is a number")
        else:
            pair = form.get("uncertainty")
            pair = pair if isinstance(pair, (list, tuple)) else [pair]
            if not all(_is_number(u) and u > 0 for u in pair):
                out.append(f"{where}: the uncertainty is positive")
    elif kind == "bound":
        if not ("limit" in form or "interval" in form or form.get("lower") is not None or form.get("upper") is not None):
            out.append(f"{where}: a bound states its limits")
        if "confidence" not in form:
            out.append(f"{where}: a bound states its confidence, or null for a window")
    elif kind == "outcome":
        alternatives = form.get("alternatives") or []
        if not form.get("statistic") or not alternatives:
            out.append(f"{where}: an outcome states its statistic and its alternatives")
        for a in alternatives:
            if not (a.get("hypothesis") and _is_number(a.get("value")) and _is_number(a.get("error"))):
                out.append(f"{where}: each alternative has a hypothesis, a value and an error")
    return out


def problems(found: dict[str, dict] | None = None) -> list[str]:
    """Each record's missing or malformed fields, by its kind: the common fields, the chain with every interpreted
    link's model and standing, the forms, the cited form at most once."""
    out = []
    for key, r in (records() if found is None else found).items():
        where = f"records/{key}.yaml"
        if not re.match(r"^[a-z][a-z0-9-]*(?:\.[a-z][a-z0-9-]*)+$", key):
            out.append(f"{where}: the key is <record>.<quantity>")
        kind = r.get("kind")
        if kind not in KINDS:
            out.append(f"{where}: kind {kind!r} is not one of {', '.join(KINDS)}")
            continue
        if r.get("role") not in ROLES:
            out.append(f"{where}: role {r.get('role')!r} is not one of {', '.join(ROLES)}")
        missing = [f for f in COMMON if r.get(f) in (None, "", [])]
        if kind != "absent":
            missing += [f for f in MEASURED if r.get(f) in (None, "", [])]
        elif not r.get("searched"):
            missing.append("searched")
        if missing:
            out.append(f"{where} lacks {', '.join(missing)}")
            continue
        if r["checked"] not in CHECKED:
            out.append(f"{where}: checked {r['checked']!r} is not one of {', '.join(CHECKED)}")
        if kind == "absent":
            continue
        links = [(f"chain link {i + 1}", link) for i, link in enumerate(r["chain"])]
        links += [(f"form {f.get('id')} chain link {i + 1}", link) for f in r["forms"] for i, link in enumerate(f.get("chain") or [])]
        for label, link in links:
            name = f"{where}: {label}"
            if link.get("type") not in LINKS or not link.get("link"):
                out.append(f"{name} names its link and its type, {' or '.join(LINKS)}")
            elif link["type"] == "interpreted":
                if not link.get("model") or link.get("sanctioned") not in SANCTIONS:
                    out.append(f"{name}: an interpreted link names its model and whether the systems sanction it "
                               f"({', '.join(SANCTIONS)})")
                elif link["sanctioned"] == "stepping stone" and ("moves_verdict" not in link or not link.get("why")):
                    out.append(f"{name}: a stepping stone says whether it moves the verdict, and why")
        ids = [f.get("id") for f in r["forms"]]
        if len(set(ids)) != len(ids):
            out.append(f"{where}: the forms' ids are distinct")
        if sum(bool(f.get("cited")) for f in r["forms"]) > 1:
            out.append(f"{where}: at most one form is the one the paper cites")
        for i, form in enumerate(r["forms"]):
            out += _form_problems(f"{where}: form {form.get('id') or i + 1}", form, kind)
        if r.get("role") == "selects" and not (r.get("selects") or {}).get("freedom"):
            out.append(f"{where}: a record that selects names the freedom")
    return out


# --- what the paper prints --------------------------------------------------------------------------------------------
def number_key(row: dict, form_too: bool) -> str:
    return f"conformance.{row['record']}.{row['reading']}" + (f".{row['form']['id']}" if form_too else "")


def deviations(found: dict | None = None, readings: dict | None = None) -> dict[str, float]:
    """Each printed deviation, by its key: conformance.<record>.<reading> for the cited form (the first where none is
    cited) and conformance.<record>.<reading>.<form> for every form; a margin where the record is a bound."""
    out = {}
    found = records() if found is None else found
    for row in all_verdicts(found, readings):
        value = row.get("deviation", row.get("margin"))
        if value is None or not math.isfinite(value):
            continue
        out[number_key(row, True)] = value
        if row["form"]["id"] == resolved(cited_form(found[row["record"]]), found[row["record"]]["kind"])["id"]:
            out[number_key(row, False)] = value
    return out


def numbers() -> list:
    """The deviations and margins as numbers the paper prints."""
    from compute.numbers import Number

    return [Number(key, value, "computed", 2) for key, value in sorted(deviations().items())]


def _tex(text) -> str:
    """Text for a table cell: LaTeX's special characters escaped."""
    return re.sub(r"([&%#_])", r"\\\1", str(text))


def _num(value, figures: int = 3) -> str:
    from compute.numbers import significant

    if value is None:
        return "--"
    if isinstance(value, float) and math.isinf(value):
        return r"$\infty$" if value > 0 else r"$-\infty$"
    return f"${significant(float(value), figures)}$"


def measured_text(found: dict, form: dict) -> str:
    """A form's measured value as the table prints it."""
    kind = found["kind"]
    if kind == "measurement":
        if abs(form["below"] - form["above"]) <= 1e-12 * max(abs(form["below"]), 1e-300):
            text = f"{_num(form['value'], 4)} $\\pm$ {_num(form['below'], 2)}"
        else:
            text = f"{_num(form['value'], 4)} $-${_num(form['below'], 2)} $+${_num(form['above'], 2)}"
        text += f", $N = {form['count']}$" if form.get("count") else ""
        return text + (f"; the real bound {_num(form['real_bound'])}" if form.get("real_bound") is not None else "")
    if kind == "bound":
        level = "" if form["confidence"] is None else f" ({100 * float(form['confidence']):g}\\%)"
        if math.isinf(form["upper"]):
            return f"above {_num(form['lower'])}{level}"
        if math.isinf(form["lower"]):
            return f"below {_num(form['upper'])}{level}"
        return f"{_num(form['lower'])} to {_num(form['upper'])}{level}"
    if kind == "outcome":
        return _tex(form["statistic"])
    return ""


def computed_text(value) -> str:
    if isinstance(value, dict):
        if "at_most" in value:
            return f"at most {_num(value['at_most'])}"
        if "departure" in value:
            return f"departure {_num(value['departure'])}"
        if "hypothesis" in value:
            return _tex(value["hypothesis"])
        if "selects" in value:
            return _tex(value["selects"])
        if "bounds" in value:
            return "the freedom"
    return _num(value, 4)


def result_text(row: dict) -> str:
    """The deviation, margin, selection or bound a row prints, with its verdict."""
    verdict = _tex(row["verdict"])
    if "deviation" in row:
        text = f"{_num(row['deviation'], 2)}$\\sigma$"
        if row.get("error"):
            text += f" ($\\pm${_num(row['error'], 1)})"
        if row.get("ideal") is not None:
            text += f"; the ideal {_num(row['ideal'], 2)}$\\sigma$ above, the source's conditions"
        if row.get("note"):
            verdict += f": {_tex(row['note'])}"
        return f"{text} & {verdict}"
    if "margin" in row:
        extra = f" (tolerance {_num(row['tolerance'])})" if "tolerance" in row else ""
        return f"margin {_num(row['margin'])}{extra} & {verdict}"
    if row["verdict"] == "selects":
        return (f"{_tex(row['freedom'])} $=$ {_num(row['selected'], 6)} $\\pm$ {_num(row['error'], 2)}, one freedom "
                f"counted & selects")
    if row["verdict"] == "bounds":
        return f"{_tex(row['freedom'])} {_tex(row['relation'])} {_num(row['bounded'])} {_tex(row['unit'])} & bounds"
    if "alternatives" in row:
        parts = [f"{_tex(h)} {_num(v, 3)} $\\pm$ {_num(e, 2)} ({_tex(s)})" for h, v, e, s in row["alternatives"]]
        return "; ".join(parts) + f" & {verdict}"
    return f"-- & {verdict}"


def table_tex(found: dict | None = None, readings: dict | None = None) -> str:
    """tables/conformance.tex: each record, form and reading, the measured and computed values, the deviation in
    standard errors or the margin, and the verdict; then the records that are context, annotations or absent."""
    found = records() if found is None else found
    readings = computed() if readings is None else readings
    lines = [r"\begin{longtable}{p{2.6cm}p{2.6cm}p{2.4cm}p{2.0cm}p{3.6cm}p{2.4cm}}",
             r"Record & Form & Measured & Reading: computed & Deviation or margin & Verdict \\ \hline \endhead"]
    rows = all_verdicts(found, readings)
    last = (None, None)
    for row in rows:
        r, form = found[row["record"]], row["form"]
        label = _tex(form["label"]) + (r" (cited)" if form["cited"] else "")
        quantity = "" if last[0] == row["record"] else _tex(r["quantity"])
        stated = ("", "") if last == (row["record"], form["id"]) else (label, measured_text(r, form))
        last = (row["record"], form["id"])
        lines.append(f"{quantity} & {stated[0]} & {stated[1]} & "
                     f"{_tex(READINGS.get(row['reading'], row['reading']))}: {computed_text(row['value'])} & "
                     f"{result_text(row)} \\\\")
    for key, r in found.items():
        if r.get("kind") == "absent":
            lines.append(f"{_tex(r['quantity'])} & none & no measurement & -- & searched: {_tex('; '.join(r['searched']))}"
                         f" & none exists \\\\")
        elif r.get("role") in ("context", "annotation"):
            form = resolved(cited_form(r), r["kind"])
            lines.append(f"{_tex(r['quantity'])} & {_tex(form['label'])} & {measured_text(r, form)} & -- & "
                         f"{_tex(r.get('context') or r.get('annotation') or '')} & {r['role']} \\\\")
    lines.append(r"\end{longtable}")
    return ("% Generated by compute/conformance from records/ and compute/; do not edit. Rebuild with `make conformance`.\n"
            + "\n".join(lines) + "\n")
