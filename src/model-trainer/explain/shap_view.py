"""SHAP values grouped into factors a viewer recognises, and said in plain words.

The per-feature parts behind every explanation are SHAP values of the model's score: TreeSHAP for
LightGBM, and for the two additive models (conditional logit, EBM) the exact SHAP values, which
are read straight off the coefficients and shape functions. `pack.shap_summary` turns them into
percentage points of the displayed win probability and groups them here.

Thirty-eight inputs is not something a viewer can follow, and most of them are variations on a
handful of ideas - "how far behind is he", "how old are his tyres". So every input belongs to one
of seven factors, the points are summed per factor, and only factors are named in the plain
sentences. An EBM interaction term ("Position & TrackTemp") is split evenly between the factors of
its two inputs, the usual convention for SHAP interaction values.

Pure standard library: the API loads this file directly to render packs, as it does `render.py`.

The same three rules as `render.py` hold. Changes are in percentage points. Nothing is said to
have *caused* anything on track; the words are about what the model reacted to. And where the
parts cancel, the sentence says so instead of naming the largest one.
"""

from __future__ import annotations

import re

POINT = 100.0
VERSION = 1
# A factor below a third of a point is not worth naming to a viewer.
NOTABLE = 0.003
# A total move below half a point is "about the same".
STEADY = 0.005

FACTORS = ("position", "pace", "tyres", "neutral", "distance", "start", "weather")

# Each input's factor. Anything not listed falls into "other", which is reported but never named
# as a reason: inventing a friendly label for an input nobody described is how an explanation
# starts saying things the model did not.
FACTOR_OF = {
    # where he is on track, and how close the cars around him are
    "Position": "position",
    "GapToLeader": "position",
    "GapToAhead": "position",
    "GapToBehind": "position",
    "position_share": "position",
    "cars_within_2s": "position",
    "cars_running": "position",
    "ahead_delta_1": "position",
    "ahead_delta_3": "position",
    "leader_delta_1": "position",
    "leader_delta_3": "position",
    "behind_delta_1": "position",
    "behind_delta_3": "position",
    "closing_rate_ahead": "position",
    "laps_to_catch_ahead": "position",
    "position_delta_3": "position",
    "at_gap_cap": "position",
    "is_lapped": "position",
    "gap_ahead_vs_circuit": "position",
    "circuit_median_gap_history": "position",
    # how fast he has been lately
    "PaceRel3": "pace",
    "pace_delta_3": "pace",
    # tyres and strategy
    "TyreLife": "tyres",
    "Compound": "tyres",
    "Stops": "tyres",
    "OwesStop": "tyres",
    "PitThisLap": "tyres",
    "OutLap": "tyres",
    "last_pit_cost": "tyres",
    "last_pit_cost_vs_circuit": "tyres",
    "laps_since_pit": "tyres",
    "cars_ahead_owing_stop": "tyres",
    "cars_behind_owing_stop": "tyres",
    "tyre_age_delta_vs_ahead": "tyres",
    "median_tyre_age_ahead": "tyres",
    # safety car, virtual safety car, flags
    "is_sc": "neutral",
    "is_vsc": "neutral",
    "is_red": "neutral",
    "is_yellow": "neutral",
    "is_neutral": "neutral",
    "laps_since_neutral_start": "neutral",
    "neutral_just_ended": "neutral",
    "neutral_laps_so_far": "neutral",
    "gap_to_leader_before_neutral": "neutral",
    "gap_compression": "neutral",
    # how much race is left
    "LapsRemaining": "distance",
    "RaceProgress": "distance",
    "LapNumber": "distance",
    # what he brought to the race
    "GridPosition": "start",
    "PitLaneStart": "start",
    "QualiGapPct": "start",
    "QualiGapPctBest": "start",
    "TeamForm3": "start",
    "teammate_count": "start",
    "ahead_of_teammate": "start",
    "gap_to_teammate": "start",
    # conditions
    "TrackTemp": "weather",
    "Rainfall": "weather",
}

LABELS = {
    "en": {
        "position": "place on track & gaps to other cars",
        "pace": "recent lap times",
        "tyres": "tyre age & pit stops",
        "neutral": "safety car / flags",
        "distance": "laps left",
        "start": "starting spot & team form",
        "weather": "weather & track temperature",
        "other": "other factors",
    },
    "zh": {
        "position": "名次和与其他车的差距",
        "pace": "最近几圈的圈速",
        "tyres": "轮胎新旧和进站",
        "neutral": "安全车/旗帜",
        "distance": "剩余圈数",
        "start": "发车位置和车队近况",
        "weather": "天气和赛道温度",
        "other": "其他因素",
    },
}

# The pre-race inputs, for `prerace_shap` and the forecast endpoint.
PRERACE_LABELS = {
    "GridPosition": "grid slot",
    "QualiPosition": "qualifying position",
    "DriverForm3": "recent results",
    "QualiGapPct": "gap to pole",
    "DriverPodiumRate3": "recent podiums",
    "TeamForm3": "team's recent results",
    "PitLaneStart": "pit-lane start",
    "PriorRaceCount": "races so far this season",
    "QualiPositionMissing": "no qualifying position",
    "Q1Missing": "no Q1 lap time",
    # Longer-window history added with prerace-v0.5 (train_prerace_expanding.py)
    "DriverFormLong": "longer-run results",
    "DriverPodiumRateLong": "podium record",
    "DriverDNFRateLong": "retirement record",
    "TeamFormLong": "team's longer-run results",
    "TeamQualiGap3": "team's recent qualifying pace",
    "TeammateQualiGap": "qualifying gap to teammate",
}


def prerace_label(feature: str) -> str:
    """Plain label for a pre-race feature. A feature added to a model before it gets a label here is
    shown split into words ("DriverFormLong" -> "driver form long"), never as a raw column name."""
    feature = feature.removeprefix("shap_")
    if feature in PRERACE_LABELS:
        return PRERACE_LABELS[feature]
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", feature).lower()


def prerace_plain(name: str, probability: float, reference: float, factors: list[dict]) -> str:
    """One direct sentence for a pre-race forecast: the chance, then what lifts and holds it back.

    The points are measured from an average entry (`reference`), which the page states once under
    the cards rather than in every sentence.
    """
    up = [f for f in factors if f["points"] >= NOTABLE][:2]
    down = [f for f in factors if f["points"] <= -NOTABLE][:1]
    text = f"{name}: {_pct(probability)} chance to win."
    if up:
        text += " Helped by " + " and ".join(f"{f['label']} ({_pts(f['points'], 'en')})" for f in up) + "."
    if down:
        text += " Held back by " + " and ".join(f"{f['label']} ({_pts(f['points'], 'en')})" for f in down) + "."
    return text


COMPOUNDS = {
    "en": {"SOFT": "soft", "MEDIUM": "medium", "HARD": "hard", "INTERMEDIATE": "intermediate", "WET": "wet"},
    "zh": {"SOFT": "软胎", "MEDIUM": "中性胎", "HARD": "硬胎", "INTERMEDIATE": "半雨胎", "WET": "全雨胎"},
}

# Long names in packs are Ergast ids; most are the surname, a few are first_last.
SURNAME_EXCEPTIONS = {"de_vries": "de Vries", "kevin_magnussen": "Magnussen", "mick_schumacher": "Schumacher"}


def factor_weights(term: str) -> list[tuple[str, float]]:
    """Which factor(s) one SHAP term belongs to. An interaction is split evenly."""
    parts = [p.strip() for p in str(term).split(" & ")]
    share = 1.0 / len(parts)
    return [(FACTOR_OF.get(p, "other"), share) for p in parts]


def group(terms, values) -> dict[str, float]:
    """Sum per-feature SHAP values into factors. The total is unchanged by construction."""
    out: dict[str, float] = {}
    for term, value in zip(terms, values, strict=True):
        for factor, share in factor_weights(term):
            out[factor] = out.get(factor, 0.0) + share * float(value)
    return {k: v for k, v in out.items() if v != 0.0}


def display_name(driver_id: str, names: dict | None = None) -> str:
    if names and driver_id in names:
        return names[driver_id]
    if driver_id in SURNAME_EXCEPTIONS:
        return SURNAME_EXCEPTIONS[driver_id]
    return str(driver_id).split("_")[-1].replace("-", " ").title()


def method(model_version: str) -> str:
    """How the per-feature SHAP values were obtained, from the model id at the front of the version."""
    family = str(model_version or "").split("+")[0]
    return {
        "lightgbm": "TreeSHAP over the fitted trees",
        "condlogit": "exact SHAP from the coefficients (linear score)",
        "ebm": "exact SHAP from the shape functions (additive score)",
    }.get(family, "exact additive parts of the model score")


# ---------- reading a pack ----------


def summary(pack: dict) -> dict:
    """The pack's SHAP summary. Packs written before it existed are summarised from what they kept.

    Older packs kept only the five largest inputs per block plus a lump for the rest, so the
    fallback groups those five and reports the lump as "other" - complete, but coarser.
    """
    if pack.get("shap"):
        return pack["shap"]
    probability = pack.get("probability") or {}
    blocks = pack.get("blocks")
    out = {
        "version": VERSION,
        "method": method(pack.get("model_version", "")),
        "derived": "from the five largest inputs kept in an older pack",
        "probability": probability.get("after", (pack.get("level") or {}).get("probability")),
        "change": probability.get("change") if blocks else None,
        "versus": _versus_from_level(pack.get("level")),
    }
    if not blocks:
        return out
    signals = pack.get("driver_features") or {}
    driver = _factors_from_signals(signals)
    out["driver"] = {"points": blocks["driver"], "factors": driver, "cancelled": bool(signals.get("cancelled"))}
    rivals = []
    move = (pack.get("field_move") or {}).get("per_rival") or {}
    total = sum(move.values())
    for name, alloc in (pack.get("rival_features") or {}).items():
        points = blocks["field"] * move.get(name, 0.0) / total if total else 0.0
        rivals.append({"driver": name, "points": points, "factors": _factors_from_signals(alloc)})
    out["field"] = {"points": blocks["field"], "rivals": rivals}
    eligibility = pack.get("eligibility") or {}
    out["left"], out["joined"] = list(eligibility.get("left", [])), list(eligibility.get("joined", []))
    return out


def _factors_from_signals(signals: dict) -> dict[str, float]:
    top = signals.get("top") or []
    factors = group([t for t, _z, _p in top], [p for _t, _z, p in top])
    rest = (signals.get("other") or {}).get("in_points", 0.0)
    if rest:
        factors["other"] = factors.get("other", 0.0) + rest
    return factors


def _versus_from_level(level: dict | None) -> dict | None:
    threats = (level or {}).get("threats") or []
    if not threats:
        return None
    first = threats[0]
    feats = first.get("features") or []
    return {
        "rival": first["driver"],
        "rivalProbability": first.get("probability"),
        "factors": group([t for t, _ in feats], [v for _, v in feats]),
    }


# ---------- plain sentences ----------


def _pts(value: float, lang: str) -> str:
    number = f"{abs(value) * POINT:.1f}"
    sign = "+" if value >= 0 else "−"
    return f"{sign}{number} {'个百分点' if lang == 'zh' else 'pts'}"


def _pct(value: float) -> str:
    return f"{value * POINT:.1f}%"


def _ranked(factors: dict[str, float], sign: int) -> list[tuple[str, float]]:
    picked = [(k, v) for k, v in factors.items() if k != "other" and sign * v >= NOTABLE]
    return sorted(picked, key=lambda kv: -abs(kv[1]))[:2]


def _join(ranked, label, lang: str = "en", points: bool = False) -> str:
    parts = [f"{label[k]}（{_pts(v, lang)}）" if points and lang == "zh"
             else f"{label[k]} ({_pts(v, lang)})" if points else label[k] for k, v in ranked]  # fmt: skip
    return "、".join(parts) if lang == "zh" else " and ".join(parts)


def _facts(pack: dict, who: str, lang: str) -> str | None:
    """What a viewer can check on the timing screen, in their own units."""
    seen = {o["feature"]: o for o in pack.get("observed") or [] if not o.get("missing")}
    if not seen:
        return None
    zh = lang == "zh"
    parts = []
    if "Position" in seen:
        parts.append(f"第{seen['Position']['after']}位" if zh else f"P{seen['Position']['after']}")
    gap = seen.get("GapToLeader", {}).get("after")
    if gap is not None and seen.get("Position", {}).get("after") != 1:
        parts.append(f"落后领先者{gap:.1f}秒" if zh else f"{gap:.1f}s behind the leader")
    elif seen.get("Position", {}).get("after") == 1 and seen.get("GapToBehind", {}).get("after") is not None:
        lead = seen["GapToBehind"]["after"]
        parts.append(f"领先{lead:.1f}秒" if zh else f"{lead:.1f}s ahead")
    tyre, age = seen.get("Compound", {}).get("after"), seen.get("TyreLife", {}).get("after")
    if tyre:
        name = COMPOUNDS[lang].get(str(tyre).upper(), str(tyre).lower())
        if age is not None:
            parts.append(f"{name}已跑{int(age)}圈" if zh else f"on {int(age)}-lap-old {name} tyres")
        else:
            parts.append(name if zh else f"on {name} tyres")
    if seen.get("PitThisLap", {}).get("after"):
        parts.append("本圈进站" if zh else "pitted this lap")
    if seen.get("is_sc", {}).get("after"):
        parts.append("安全车出动" if zh else "safety car out")
    elif seen.get("is_vsc", {}).get("after"):
        parts.append("虚拟安全车" if zh else "virtual safety car")
    if not parts:
        return None
    return ("现在：" + "，".join(parts) + "。") if zh else ("Now: " + ", ".join(parts) + ".")


def _obs(pack: dict | None) -> dict:
    """feature -> (before, after) from the pack's observed values; missing values are None."""
    out = {}
    for o in (pack or {}).get("observed") or []:
        out[o["feature"]] = (o.get("before"), None if o.get("missing") else o.get("after"))
    return out


def _s(x: float) -> str:
    return f"{x:.1f}s"


def _what_changed(factor: str, seen: dict, lang: str, sign: int = 1) -> str:
    """The factor as something a viewer saw on track this lap, from the observed values.

    An event is named as the reason only when its direction agrees with the effect (moving up when
    the factor helped, dropping back when it hurt). A factor bundles many inputs and its net effect
    can run against the one a viewer notices - "held back by closing the gap" reads as nonsense -
    so otherwise the factor is named with the car's actual numbers in brackets, which says what it
    is about without claiming which way those numbers pushed.
    """
    zh = lang == "zh"
    get = lambda k: seen.get(k, (None, None))  # noqa: E731
    label = LABELS[lang].get(factor, factor)

    def with_numbers(numbers: list[str]) -> str:
        numbers = [n for n in numbers if n]
        if not numbers:
            return label
        return f"{label}：{'，'.join(numbers)}" if zh else f"{label} — {', '.join(numbers)}"

    if factor == "position":
        (p0, p1), (g0, g1), (b0, b1) = get("Position"), get("GapToLeader"), get("GapToBehind")
        event = None  # (text, +1 good for the driver / -1 bad)
        if p0 and p1 and p0 != p1:
            up = p1 < p0
            text = (f"从第{p0}位{'升' if up else '掉'}到第{p1}位" if zh
                    else f"{'moving up' if up else 'dropping'} from P{p0} to P{p1}")  # fmt: skip
            event = (text, 1 if up else -1)
        elif p1 == 1 and b0 is not None and b1 is not None and abs(b1 - b0) >= 0.1:
            event = ((f"领先优势从{_s(b0)}{'扩大' if b1 > b0 else '缩小'}到{_s(b1)}" if zh
                      else f"lead over P2 {'growing' if b1 > b0 else 'shrinking'} from {_s(b0)} to {_s(b1)}"),
                     1 if b1 > b0 else -1)  # fmt: skip
        elif p1 and p1 != 1 and g0 is not None and g1 is not None and abs(g1 - g0) >= 0.1:
            event = ((f"与领先者差距从{_s(g0)}{'缩小' if g1 < g0 else '拉大'}到{_s(g1)}" if zh
                      else f"gap to the leader {'closing' if g1 < g0 else 'growing'} from {_s(g0)} to {_s(g1)}"),
                     1 if g1 < g0 else -1)  # fmt: skip
        if event and event[1] == sign:
            return event[0]
        where = (f"第{p1}位" if zh else f"P{p1}") if p1 else None
        if p1 == 1 and b1 is not None:
            where += f"，领先{_s(b1)}" if zh else f", {_s(b1)} ahead"
        elif p1 and g1 is not None:
            where += f"，落后领先者{_s(g1)}" if zh else f", {_s(g1)} behind the leader"
        return with_numbers([where])
    if factor == "tyres":
        pit, age, stops, owes = get("PitThisLap")[1], get("TyreLife")[1], get("Stops")[1], get("OwesStop")[1]
        compound = get("Compound")[1]
        name = COMPOUNDS[lang].get(str(compound).upper(), str(compound).lower()) if compound else None
        if pit:
            return f"本圈进站换上{name or '新胎'}" if zh else f"pitting this lap for {name or 'new'} tyres"
        if sign < 0 and age is not None:
            return f"轮胎又旧了一圈，已跑{int(age)}圈" if zh else f"tyres a lap older, now {int(age)} laps"
        tyre = None
        if age is not None:
            kind = f"{name} " if name else ""
            tyre = f"{name or ''}已跑{int(age)}圈" if zh else f"{int(age)}-lap-old {kind}tyres"
        stop = None
        if stops is not None:
            if zh:
                stop = "还没进过站" if stops == 0 else f"已进站{stops}次"
            else:
                stop = "no stop yet" if stops == 0 else f"{stops} stop{'s' if stops > 1 else ''} made"
            if owes and stops:
                stop += "，还要再进站" if zh else ", one more to come"
        return with_numbers([tyre, stop])
    if factor == "neutral":
        (s0, s1), v1 = get("is_sc"), get("is_vsc")[1]
        if s1 and not s0:
            return "安全车出动" if zh else "the safety car coming out"
        if s0 and not s1:
            return "安全车离场" if zh else "the safety car going in"
        if s1:
            return "安全车仍在场上" if zh else "the safety car still out"
        if v1:
            return "虚拟安全车" if zh else "the virtual safety car"
        return with_numbers(["绿旗" if zh else "green flag"])
    if factor == "distance":
        left = get("LapsRemaining")[1]
        return with_numbers([f"还剩{left}圈" if zh else f"{left} to go"] if left is not None else [])
    return label


def _edge(factor: str, who: str, rival: str, mine: dict, theirs: dict, lang: str) -> str:
    """Why `who` is better placed than `rival` on one factor, quoting both cars when we have them."""
    zh = lang == "zh"
    a = lambda k: mine.get(k, (None, None))[1]  # noqa: E731
    b = lambda k: theirs.get(k, (None, None))[1]  # noqa: E731
    if factor == "position":
        if a("Position") and b("Position") and a("Position") < b("Position"):
            return (f"{who}名次更靠前（第{a('Position')}位对第{b('Position')}位）" if zh
                    else f"{who} is ahead on the road (P{a('Position')} vs P{b('Position')})")  # fmt: skip
        return f"{who}和周围赛车的差距更有利" if zh else f"{who}'s gaps to the cars around are better"
    if factor == "tyres":
        ta, tb, sa, sb = a("TyreLife"), b("TyreLife"), a("Stops"), b("Stops")
        if sa is not None and sb is not None and sa > sb:
            return f"{who}已经进过站，{rival}还没有" if zh else f"{who} has already pitted and {rival} hasn't"
        if ta is not None and tb is not None and ta < tb:
            return (f"{who}的轮胎更新（{int(ta)}圈对{int(tb)}圈）" if zh
                    else f"{who}'s tyres are fresher ({int(ta)} vs {int(tb)} laps old)")  # fmt: skip
        same = ta is not None and ta == tb and sa == sb
        if zh:
            return f"后面的进站对{who}更有利" + ("（两人轮胎一样旧，都还没进站）" if same and sa == 0 else "")
        return f"the pit stops still to come favour {who}" + (
            " (same tyres, neither has stopped yet)" if same and sa == 0 else ""
        )
    if factor == "pace":
        return f"{who}最近几圈跑得更快" if zh else f"{who} has been lapping faster"
    if factor == "start":
        return (f"{who}赛前的底子更好（车队近几站成绩、排位）" if zh
                else f"{who} came into the race stronger (team's recent results, qualifying)")  # fmt: skip
    if factor == "distance":
        left = a("LapsRemaining")
        if zh:
            return f"还剩{left}圈，时间对{who}有利" if left is not None else f"剩余圈数对{who}有利"
        return f"with {left} laps left, time is on {who}'s side" if left is not None else f"the laps left favour {who}"
    if factor == "neutral":
        return f"当前的安全车/旗帜状况对{who}更有利" if zh else f"the safety-car situation favours {who}"
    if factor == "weather":
        return f"天气和赛道温度对{who}更有利" if zh else f"the weather and track temperature suit {who} better"
    return LABELS[lang].get(factor, factor)


def plain(pack: dict, language: str = "en", names: dict | None = None, rival_pack: dict | None = None) -> list[str]:
    """Two to five short, direct sentences from the SHAP summary, for a viewer with no ML.

    Headline number first, then the reason in terms of what happened on track (moved from P2 to P1,
    tyres a lap older), then the biggest rival with both cars' numbers. `rival_pack` is the rival's
    pack at the same lap, when the caller has it, so the comparison can quote both cars.
    No "the model rates / predicts": the panel already says whose number this is.
    """
    lang = language if language in LABELS else "en"
    zh = lang == "zh"
    shap = summary(pack)
    who = display_name(pack.get("driver", ""), names)
    seen = _obs(pack)
    lines: list[str] = []
    p, change = shap.get("probability"), shap.get("change")

    if change is None or "driver" not in shap:
        if p is not None:
            lines.append(f"{who}夺冠概率：{_pct(p)}。" if zh else f"{who}: {_pct(p)} chance to win.")
    else:
        if abs(change) < STEADY:
            lines.append(f"{who}夺冠概率基本不变：{_pct(p)}。" if zh
                         else f"{who}: {_pct(p)} chance to win, about the same as last lap.")  # fmt: skip
        else:
            before = p - change
            lines.append(f"{who}夺冠概率：{_pct(before)} → {_pct(p)}（{_pts(change, lang)}）。" if zh
                         else f"{who}: {_pct(before)} → {_pct(p)} chance to win ({_pts(change, lang)}).")  # fmt: skip
        lines.extend(_why_moved(shap, who, lang, names, change, seen))

    facts = _facts(pack, who, lang)
    if facts:
        lines.append(facts)

    versus = shap.get("versus")
    if versus:
        rival = display_name(versus["rival"], names)
        rp = versus.get("rivalProbability")
        factors = versus.get("factors") or {}
        mine, theirs = _ranked(factors, 1)[:1], _ranked(factors, -1)[:1]
        mobs, tobs = seen, _obs(rival_pack)
        odds = f"（{_pct(rp)}）" if zh and rp is not None else f" ({_pct(rp)})" if rp is not None else ""
        bits = [_edge(k, who, rival, mobs, tobs, lang) for k, _ in mine]
        bits += [_edge(k, rival, who, tobs, mobs, lang) for k, _ in theirs]
        if zh:
            text = f"最大对手：{rival}{odds}。" + ("；".join(bits) + "。" if bits else "")
        else:
            text = f"Biggest rival: {rival}{odds}." + (
                " " + "; ".join(b[0].upper() + b[1:] for b in bits[:1]) + "".join(f"; {b}" for b in bits[1:]) + "."
                if bits
                else ""
            )
        lines.append(text)
    return lines


def _why_moved(
    shap: dict, who: str, lang: str, names: dict | None, change: float = 0.0, seen: dict | None = None
) -> list[str]:
    """At most two lines: the main reason, then what helped and what held the driver back."""
    zh = lang == "zh"
    driver, field = shap["driver"], shap.get("field") or {}
    own, others = driver.get("points", 0.0), field.get("points", 0.0)
    lines = []
    if abs(own) + abs(others) < STEADY and not driver.get("cancelled"):
        return lines

    left = [display_name(d, names) for d in shap.get("left") or []]
    if left:
        lines.append(f"{'、'.join(left)}退出，少了一个对手。" if zh
                     else f"{' and '.join(left)} dropped out: one fewer car to beat.")  # fmt: skip

    if abs(others) > abs(own) and abs(others) >= NOTABLE:
        movers = sorted(field.get("rivals") or [], key=lambda r: -abs(r["points"]))
        named = [r for r in movers if abs(r["points"]) >= NOTABLE][:2]
        # A rival's part is in this driver's points: positive means the rival's chances fell.
        fell = [display_name(r["driver"], names) for r in named if r["points"] > 0]
        rose = [display_name(r["driver"], names) for r in named if r["points"] <= 0]
        bits = []
        for group_, down_ in ((fell, True), (rose, False)):
            if not group_:
                continue
            if zh:
                bits.append(f"{'和'.join(group_)}的机会{'下降' if down_ else '上升'}")
            else:
                owners = " and ".join(f"{n}'s" for n in group_)
                bits.append(f"{owners} chances {'fell' if down_ else 'rose'}")
        if zh:
            lines.append("主要原因：" + ("，".join(bits) if bits else "其他车的变化") + "。")
        else:
            lines.append("Main reason: " + (" and ".join(bits) if bits else "what the other cars did") + ".")

    if driver.get("cancelled"):
        lines.append(f"{who}自身的几个因素互相抵消了。" if zh
                     else f"{who}'s own factors cancelled each other out.")  # fmt: skip
        return lines
    factors = driver.get("factors") or {}
    up, down = _ranked(factors, 1), _ranked(factors, -1)
    if not up and not down:
        return lines
    # Lead with the side that matches the direction of the change, two factors; the other side one.
    lead_up = change >= 0
    up, down = (up, down[:1]) if lead_up else (up[:1], down)

    def said(ranked) -> str:
        parts = [f"{_what_changed(k, seen or {}, lang, 1 if v > 0 else -1)}（{_pts(v, lang)}）" if zh
                 else f"{_what_changed(k, seen or {}, lang, 1 if v > 0 else -1)} ({_pts(v, lang)})"
                 for k, v in ranked]  # fmt: skip
        return ("；" if zh else "; ").join(parts)

    helped = (("有利：" if zh else "Helped by ") + said(up) + ("。" if zh else ".")) if up else None
    held = (("不利：" if zh else "Held back by ") + said(down) + ("。" if zh else ".")) if down else None
    for line in (helped, held) if change >= 0 else (held, helped):
        if line:
            lines.append(line)
    return lines


def bar_rows(shap: dict, language: str = "en", names: dict | None = None) -> list[dict]:
    """Every bar the Why panel draws, adding up exactly to the headline change.

    The driver's own factors, plus the other cars: the two rivals who moved this driver's number
    most, and the rest of the field as one bar. Without the other cars the bars added up to the
    driver's own part only, so a viewer saw "+2.4 pts" over bars summing to +0.6 and could not
    tell where the rest came from.
    """
    lang = language if language in LABELS else "en"
    zh = lang == "zh"
    rows = [dict(r, kind="own") for r in factor_rows(shap, lang)]
    field = shap.get("field") or {}
    total = field.get("points")
    if total is None:
        return rows
    movers = sorted(field.get("rivals") or [], key=lambda r: -abs(r["points"]))
    named = [r for r in movers if abs(r["points"]) >= NOTABLE][:2]
    for r in named:
        rival = display_name(r["driver"], names)
        # A rival's part is in this driver's points: positive means the rival's chances fell.
        fell = r["points"] > 0
        label = (
            f"{rival}的机会{'下降' if fell else '上升'}" if zh else f"{rival}'s chances {'fell' if fell else 'rose'}"
        )
        rows.append({"factor": f"rival:{r['driver']}", "label": label, "points": r["points"], "kind": "field"})
    rest = total - sum(r["points"] for r in named)
    if abs(rest) < 0.0005 and named:
        # Too small to draw as its own bar: keep the bars exact by folding it into the last rival's.
        rows[-1]["points"] += rest
    elif abs(rest) >= 0.0005:
        label = ("其余车手" if named else "其他车") if zh else ("rest of the field" if named else "the other cars")
        rows.append({"factor": "field", "label": label, "points": rest, "kind": "field"})
    return sorted(rows, key=lambda r: -abs(r["points"]))


def factor_rows(shap: dict, language: str = "en") -> list[dict]:
    """The driver's factors as rows for a small bar chart: label and signed points, largest first."""
    label = LABELS.get(language, LABELS["en"])
    factors = (shap.get("driver") or {}).get("factors") or {}
    rows = [{"factor": k, "label": label.get(k, k), "points": v} for k, v in factors.items()]
    return sorted(rows, key=lambda r: -abs(r["points"]))
