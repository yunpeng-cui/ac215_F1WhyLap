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
        "position": "track position and gaps",
        "pace": "recent lap times",
        "tyres": "tyres and pit stops",
        "neutral": "safety car and flags",
        "distance": "laps left",
        "start": "grid slot and team form",
        "weather": "track temperature and rain",
        "other": "other inputs",
    },
    "zh": {
        "position": "场上位置和差距",
        "pace": "最近几圈的速度",
        "tyres": "轮胎和进站",
        "neutral": "安全车和旗帜",
        "distance": "剩余圈数",
        "start": "发车位和车队状态",
        "weather": "赛道温度和降雨",
        "other": "其他因素",
    },
}

# The pre-race inputs, for `prerace_shap` and the forecast endpoint.
PRERACE_LABELS = {
    "GridPosition": "starting grid slot",
    "QualiPosition": "qualifying position",
    "DriverForm3": "recent results (last 3 races)",
    "QualiGapPct": "gap to pole in qualifying",
    "DriverPodiumRate3": "recent podium rate",
    "TeamForm3": "team's recent results",
    "PitLaneStart": "starting from the pit lane",
    "PriorRaceCount": "races already run this season",
    "QualiPositionMissing": "no qualifying position",
    "Q1Missing": "no Q1 lap time",
}


def prerace_plain(name: str, probability: float, reference: float, factors: list[dict]) -> str:
    """One sentence for a pre-race forecast: against an average entry, what moved it most."""
    up = [f for f in factors if f["points"] >= NOTABLE][:2]
    down = [f for f in factors if f["points"] <= -NOTABLE][:1]
    text = (
        f"The model gives {name} a {_pct(probability)} chance of winning, "
        f"against {_pct(reference)} for an average entry."
    )
    if up:
        text += " Pushing it up: " + ", ".join(f"{f['label']} ({_pts(f['points'], 'en')})" for f in up) + "."
    if down:
        text += " Pulling it down: " + ", ".join(f"{f['label']} ({_pts(f['points'], 'en')})" for f in down) + "."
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


def _join(ranked, label) -> str:
    # The labels themselves contain "and", so a second "and" between them reads as one long list.
    return ", and on ".join(label[k] for k, _ in ranked)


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
    events = []
    if seen.get("PitThisLap", {}).get("after"):
        events.append("本圈进站" if zh else "he pitted this lap")
    if seen.get("is_sc", {}).get("after"):
        events.append("安全车出动" if zh else "the safety car is out")
    elif seen.get("is_vsc", {}).get("after"):
        events.append("虚拟安全车" if zh else "a virtual safety car is on")
    if not parts and not events:
        return None
    if zh:
        return f"{who}现在" + "，".join(parts + events) + "。"
    text = f"{who} is " + ", ".join(parts) if parts else who
    if events:
        text += ("; " if parts else ": ") + ", ".join(events)
    return text + "."


def plain(pack: dict, language: str = "en", names: dict | None = None) -> list[str]:
    """Two to five sentences a viewer with no machine learning can read, from the SHAP summary."""
    lang = language if language in LABELS else "en"
    zh = lang == "zh"
    label = LABELS[lang]
    shap = summary(pack)
    who = display_name(pack.get("driver", ""), names)
    lines: list[str] = []
    p, change = shap.get("probability"), shap.get("change")

    if change is None or "driver" not in shap:
        if p is not None:
            lines.append(f"模型认为{who}的夺冠概率是{_pct(p)}。" if zh
                         else f"The model gives {who} a {_pct(p)} chance of winning.")  # fmt: skip
    else:
        before = p - change
        if abs(change) < STEADY:
            lines.append(f"{who}的夺冠概率基本不变，约{_pct(p)}。" if zh
                         else f"{who}'s chance of winning is about the same, at {_pct(p)}.")  # fmt: skip
        else:
            up = change > 0
            if zh:
                verb = "升" if up else "降"
                lines.append(f"{who}的夺冠概率从{_pct(before)}{verb}到{_pct(p)}（{_pts(change, lang)}）。")
            else:
                lines.append(f"{who}'s chance of winning {'rose' if up else 'fell'} from {_pct(before)} to "
                             f"{_pct(p)} ({_pts(change, lang)}).")  # fmt: skip
        lines.extend(_why_moved(shap, who, lang, names))

    facts = _facts(pack, who, lang)
    if facts:
        lines.append(facts)

    versus = shap.get("versus")
    if versus:
        rival = display_name(versus["rival"], names)
        rp = versus.get("rivalProbability")
        factors = versus.get("factors") or {}
        mine, theirs = _ranked(factors, 1), _ranked(factors, -1)
        if zh:
            text = f"最大的对手是{rival}" + (f"（夺冠概率{_pct(rp)}）" if rp is not None else "") + "。"
            if mine:
                text += f"和{rival}相比，模型认为{who}在{'、'.join(label[k] for k, _ in mine)}上占优"
                text += f"，{rival}在{'、'.join(label[k] for k, _ in theirs)}上占优。" if theirs else "。"
            elif theirs:
                text += f"模型认为{rival}在{'、'.join(label[k] for k, _ in theirs)}上占优。"
        else:
            text = f"Main rival: {rival}" + (f" ({_pct(rp)} to win)" if rp is not None else "") + "."
            if mine:
                text += f" Compared with {rival}, the model rates {who} better on {_join(mine, label)}"
                text += f", and {rival} better on {_join(theirs, label)}." if theirs else "."
            elif theirs:
                text += f" The model rates {rival} better on {_join(theirs, label)}."
        lines.append(text)
    return lines


def _why_moved(shap: dict, who: str, lang: str, names: dict | None) -> list[str]:
    zh = lang == "zh"
    label = LABELS[lang]
    driver, field = shap["driver"], shap.get("field") or {}
    own, others = driver.get("points", 0.0), field.get("points", 0.0)
    lines = []
    if abs(own) + abs(others) < STEADY and not driver.get("cancelled"):
        return lines

    left = [display_name(d, names) for d in shap.get("left") or []]
    if left:
        lines.append(
            f"{'、'.join(left)}已不在计时数据里，少了需要击败的对手。"
            if zh
            else f"{', '.join(left)} dropped out of the timing, so there is one car fewer to beat."
        )

    if abs(others) > abs(own) and abs(others) >= NOTABLE:
        movers = sorted(field.get("rivals") or [], key=lambda r: -abs(r["points"]))
        named = [r for r in movers if abs(r["points"]) >= NOTABLE][:2]
        if named:
            # A rival's part is in this driver's points: positive means the rival got weaker.
            bits = []
            for r in named:
                rival = display_name(r["driver"], names)
                if zh:
                    bits.append(f"{rival}的机会{'下降' if r['points'] > 0 else '上升'}")
                else:
                    bits.append(f"{rival}'s chances {'dropped' if r['points'] > 0 else 'improved'}")
            lines.append(("主要是因为其他车：" + "，".join(bits) + "。") if zh
                         else "Mostly because of the other cars: " + " and ".join(bits) + ".")  # fmt: skip
        else:
            lines.append("主要是因为其他车的变化。" if zh else "Mostly because of what the other cars did.")

    if driver.get("cancelled"):
        lines.append(f"{who}自己这边有好几个因素同时变化，互相抵消了。" if zh
                     else f"Several things changed for {who} at once and cancelled each other out.")  # fmt: skip
        return lines
    factors = driver.get("factors") or {}
    up, down = _ranked(factors, 1), _ranked(factors, -1)
    if not up and not down:
        return lines
    if zh:
        bits = []
        if up:
            bits.append("推高的是" + "、".join(f"{label[k]}（{_pts(v, lang)}）" for k, v in up))
        if down:
            bits.append("拉低的是" + "、".join(f"{label[k]}（{_pts(v, lang)}）" for k, v in down))
        lines.append(f"{who}自己这边，" + "；".join(bits) + "。")
    else:
        bits = []
        if up:
            bits.append("pushing it up: " + ", ".join(f"{label[k]} ({_pts(v, lang)})" for k, v in up))
        if down:
            bits.append("pulling it down: " + ", ".join(f"{label[k]} ({_pts(v, lang)})" for k, v in down))
        text = "; ".join(bits)
        lines.append(f"On {who}'s side, {text}.")
    return lines


def factor_rows(shap: dict, language: str = "en") -> list[dict]:
    """The driver's factors as rows for a small bar chart: label and signed points, largest first."""
    label = LABELS.get(language, LABELS["en"])
    factors = (shap.get("driver") or {}).get("factors") or {}
    rows = [{"factor": k, "label": label.get(k, k), "points": v} for k, v in factors.items()]
    return sorted(rows, key=lambda r: -abs(r["points"]))
