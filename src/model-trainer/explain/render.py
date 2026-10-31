"""Deterministic sentences, rendered from an evidence pack and nothing else.

No language model is involved, and that is an ordering rather than a placeholder. An attribution
that is wrong does not become right by being phrased fluently - it becomes harder to challenge.
Once the numbers here are trusted, a model can be given `claim_id + template_id` to choose from,
with the figures still filled in by this code.

Three rules are enforced structurally, because each of them is a mistake that reads perfectly
well and is simply false:

**Units.** A move from 62% to 47% is fifteen *percentage points*, not "a 15% fall". The pack
stores fractions and only `points()` converts, so no caller can get this wrong by accident.

**No causation.** Nothing here says a stop *cost* anything or that a driver *should* have done
something. The attribution describes the model's arithmetic; the race is not obliged to agree
with it. The strongest verb available to a feature is "moved".

**Abstention.** When the per-feature parts cancel, or the field's move is all retirements, the
template says what is known and stops, rather than filling the sentence with the largest number
it can find.
"""

from __future__ import annotations

POINT = 100.0
SMALL = 0.005  # half a point: below this a move is not worth a sentence
# A net move under SMALL still gets explained when the signals behind it moved this much in
# total: a pit stop and a safety car cancelling out is the most interesting lap of the race,
# and the first version reported it as "steady".
OFFSETTING = 0.02
LANGUAGES = ("en", "zh")
DEFAULT_LANGUAGE = "en"

# Human names for the columns. Anything missing falls through to the raw name, which is ugly but
# honest; inventing a friendly label for a feature nobody has described is how an explanation
# starts saying things the model did not.
# A feature's name is not a fact about the race, and three of these were being read as one.
# `is_neutral` is true under a safety car, a virtual safety car *and* a yellow, so calling it
# "safety car" asserts one of the three as though the feed had confirmed it. The `OwesStop`
# family is a strategy heuristic - whether a car still has a mandatory compound change due -
# not an observed obligation, and a sentence that states it flatly is stating our inference as
# the stewards' record.
LABELS = {
    "zh": {
        "Position": "场上位置",
        "GapToLeader": "与领先者的差距",
        "GapToAhead": "与前车的差距",
        "GapToBehind": "与后车的差距",
        "PaceRel3": "近三圈相对配速",
        "Stops": "已进站次数",
        "OwesStop": "按策略推断还欠一次进站",
        "PitThisLap": "本圈进站",
        "OutLap": "出站圈",
        "LapsRemaining": "剩余圈数",
        "RaceProgress": "比赛进度",
        "is_sc": "安全车",
        "is_vsc": "虚拟安全车",
        "is_red": "红旗",
        "is_yellow": "黄旗",
        "TrackTemp": "赛道温度",
        "Rainfall": "降雨",
        "PitLaneStart": "维修区发车",
        "GridPosition": "发车位",
        "TyreLife": "轮胎已跑圈数",
        "Compound": "轮胎配方",
        "QualiGapPct": "排位赛差距",
        "QualiGapPctBest": "排位赛差距(最好成绩)",
        "TeamForm3": "车队近三场状态",
        "LapNumber": "圈数",
        "is_neutral": "赛道中性化（安全车/虚拟安全车/黄旗）",
        "laps_since_neutral_start": "中性化已持续圈数",
        "neutral_just_ended": "中性化刚刚结束",
        "neutral_laps_so_far": "本场中性化总圈数",
        "gap_to_leader_before_neutral": "中性化前的差距",
        "gap_compression": "差距被压缩的幅度",
        "last_pit_cost": "上次进站耗时",
        "last_pit_cost_vs_circuit": "进站耗时相对本赛道",
        "laps_since_pit": "距上次进站圈数",
        "cars_ahead_owing_stop": "前方按策略推断还欠进站的车",
        "cars_behind_owing_stop": "后方按策略推断还欠进站的车",
        "tyre_age_delta_vs_ahead": "与前车的轮胎新旧差",
        "median_tyre_age_ahead": "前方车辆轮胎中位年龄",
        "cars_within_2s": "两秒内的车辆数",
        "circuit_median_gap_history": "本赛道历史差距中位数",
        "gap_ahead_vs_circuit": "与前车差距相对本赛道",
        "teammate_count": "队友在场数",
        "ahead_of_teammate": "领先队友",
        "gap_to_teammate": "与队友的差距",
        "at_gap_cap": "差距已达上限",
        "is_lapped": "被套圈",
        "cars_running": "在跑车辆数",
        "position_share": "位置占比",
        "ahead_delta_1": "与前车差距的一圈变化",
        "ahead_delta_3": "与前车差距的三圈变化",
        "leader_delta_1": "与领先者差距的一圈变化",
        "leader_delta_3": "与领先者差距的三圈变化",
        "behind_delta_1": "与后车差距的一圈变化",
        "behind_delta_3": "与后车差距的三圈变化",
        "closing_rate_ahead": "追上前车的速率",
        "laps_to_catch_ahead": "追上前车所需圈数",
        "position_delta_3": "三圈内的名次变化",
        "pace_delta_3": "三圈内的配速变化",
        "_baseline": "模型基准值",
    },
    "en": {
        "Position": "track position",
        "GapToLeader": "gap to the leader",
        "GapToAhead": "gap to the car ahead",
        "GapToBehind": "gap to the car behind",
        "PaceRel3": "pace over the last three laps",
        "Stops": "stops made",
        "OwesStop": "still owing a stop (inferred from strategy)",
        "PitThisLap": "pitting this lap",
        "OutLap": "the out lap",
        "LapsRemaining": "laps remaining",
        "RaceProgress": "how far the race has run",
        "is_sc": "the safety car",
        "is_vsc": "the virtual safety car",
        "is_red": "a red flag",
        "is_yellow": "a yellow flag",
        "TrackTemp": "track temperature",
        "Rainfall": "rain",
        "PitLaneStart": "a pit-lane start",
        "GridPosition": "grid slot",
        "TyreLife": "tyre age",
        "Compound": "tyre compound",
        "QualiGapPct": "qualifying gap",
        "QualiGapPctBest": "qualifying gap, best lap",
        "TeamForm3": "team form over three races",
        "LapNumber": "lap number",
        "is_neutral": "a neutralised track (safety car, VSC or yellow)",
        "laps_since_neutral_start": "laps under the safety car",
        "neutral_just_ended": "a neutralisation just ending",
        "neutral_laps_so_far": "safety car laps so far",
        "gap_to_leader_before_neutral": "the gap before the safety car",
        "gap_compression": "the gap closing up",
        "last_pit_cost": "the last stop's time loss",
        "last_pit_cost_vs_circuit": "stop time against this circuit",
        "laps_since_pit": "laps since the stop",
        "cars_ahead_owing_stop": "cars ahead still owing a stop (inferred)",
        "cars_behind_owing_stop": "cars behind still owing a stop (inferred)",
        "tyre_age_delta_vs_ahead": "tyre age against the car ahead",
        "median_tyre_age_ahead": "tyre age of the cars ahead",
        "cars_within_2s": "cars within two seconds",
        "circuit_median_gap_history": "typical gaps at this circuit",
        "gap_ahead_vs_circuit": "gap ahead against this circuit",
        "teammate_count": "team mates running",
        "ahead_of_teammate": "being ahead of the team mate",
        "gap_to_teammate": "gap to the team mate",
        "at_gap_cap": "the gap being off the scale",
        "is_lapped": "being lapped",
        "cars_running": "cars still running",
        "position_share": "position in the running order",
        "ahead_delta_1": "gap to the car ahead, one lap",
        "ahead_delta_3": "gap to the car ahead, three laps",
        "leader_delta_1": "gap to the leader, one lap",
        "leader_delta_3": "gap to the leader, three laps",
        "behind_delta_1": "gap to the car behind, one lap",
        "behind_delta_3": "gap to the car behind, three laps",
        "closing_rate_ahead": "closing rate on the car ahead",
        "laps_to_catch_ahead": "laps to catch the car ahead",
        "position_delta_3": "places gained over three laps",
        "pace_delta_3": "pace over three laps",
        "_baseline": "the model baseline",
    },
}

# A car that stops appearing in a lap's field has left the denominator. *Why* it left is not in
# the snapshot: a retirement, a disqualification, and simply having taken the chequered flag all
# look the same here. Running the first real race showed nine cars "leaving" on the last lap,
# which was the flag. So the templates state the observation and never the reason.
TEMPLATES = {
    "en": {
        # 1. Observed change - what the raw inputs did, before anything is attributed.
        "observed": "{items}.",
        "observed_none": "No change in the inputs this explanation tracks.",
        # 2. Model response - which model, and what its displayed probability did.
        "headline": "{driver}: win probability {before} to {after}, {direction} {points} percentage points.",
        "steady": "{driver}: win probability steady at {after}.",
        "offsetting": (
            "{driver}: win probability steady at {after}, but the input signals moved a long way "
            "in both directions and largely cancelled."
        ),
        "blocks": (
            "{own} points came from changes in this driver's own input signals, "
            "{field} points from the rest of the field."
        ),
        "own_only": "Almost all of the move came from changes in this driver's own input signals.",
        "field_only": "Almost all of the move came from the rest of the field, not from this driver's own signals.",
        # 3. Main signals - which inputs carried the model's response.
        "signals": "Largest signals on his side: {items}.",
        "signals_other": "The remaining {count} inputs together account for {points} points.",
        "cancelled": "His signals moved by {gross} points in total but largely offset, so no single one can be named.",
        "rivals": "On the others' side: {items}.",
        # 4. What to watch - a named variable, never a prediction.
        "watch": "Watch {items}.",
        "left": "{names} no longer in this lap's field, so no longer in the denominator.",
        "joined": "{names} back in this lap's field, so back in the denominator.",
        "level": "{driver} is on {probability}. Nearest rivals by share of the {remainder} he does not hold: {items}.",
        "threat": "{driver} on {probability}, {share} of it",
        "item": "{label} {points} points",
        "observed_item": "{label} {before} to {after}",
        "observed_missing": "{label} not reported",
        "rival_item": "{driver} {points} points",
        "up": "up",
        "down": "down",
        "caveat": "This decomposes how the model reached the number. It is not a claim about cause on track.",
    },
    "zh": {
        "observed": "{items}。",
        "observed_none": "这一圈，解释追踪的输入没有变化。",
        "headline": "{driver}：夺冠概率 {before} → {after}，{direction} {points} 个百分点。",
        "steady": "{driver}：夺冠概率 {after}，基本没动。",
        "offsetting": "{driver}：夺冠概率 {after} 基本没动，但各项输入信号大幅反向变化、相互抵消。",
        "blocks": "其中 {own} 个百分点来自这名车手自身输入信号的变化，{field} 个百分点来自场上其他车。",
        "own_only": "这一圈的变化几乎全部来自这名车手自身输入信号的变化。",
        "field_only": "这一圈的变化几乎全部来自场上其他车，不是他自身的信号。",
        "signals": "他这边最大的信号：{items}。",
        "signals_other": "其余 {count} 项输入合计 {points} 个百分点。",
        "cancelled": "他的各项信号合计动了 {gross} 个百分点，但相互抵消，无法归到单独一项。",
        "rivals": "其他车这边：{items}。",
        "watch": "接下来看 {items}。",
        "left": "{names} 不在这一圈的名单上，已从分母中移除。",
        "joined": "{names} 重新出现在名单上，已计入分母。",
        "level": "{driver} 目前 {probability}。按占其未持有的那 {remainder} 的比例，最近的对手：{items}。",
        "threat": "{driver} 自身 {probability}，占其中 {share}",
        "item": "{label} {points} 个百分点",
        "observed_item": "{label} {before} → {after}",
        "observed_missing": "{label} 无数据",
        "rival_item": "{driver} {points} 个百分点",
        "up": "上升",
        "down": "下降",
        "caveat": "以上是对模型算出这个数字的拆解，不是对赛场因果的判断。",
    },
}


def percent(fraction: float) -> str:
    """A level as a percentage, without rounding a near-certainty into a certainty.

    The first live rehearsal put `100.0%` on screen. The model had not said 100%: it said
    0.99998, and one decimal place rounded the rest away. The same happens at the other end,
    where a car the model gives 1e-5 is shown as `0.0%` - and a rival still running who is
    displayed at zero is a claim that he cannot win, which no model is entitled to make.

    The two ends are not symmetric, and the asymmetry is the point.

    **An exact zero is reported as a bound too**, because on this pipeline it is not a statement.
    The live rehearsal had one car at lap 69 scored 0.0 by the conditional logit, 0.0 by the EBM
    and 0.00064689 by LightGBM - the same car, the same lap. The zeros are `exp` of a very
    negative number hitting the floor of a float, not a model saying the car cannot win. No
    model here is entitled to say that about a car still running.

    **An exact one is printed plainly.** That one is deliberate: the normalisation caps a car at
    1.0 on purpose, so the value really is a statement. Reporting it as a bound would also hide
    a property worth seeing - three podium figures that visibly add to three.
    """
    value = fraction * POINT
    if value < 0.1:
        return "<0.1%"
    if 99.9 < value < 100.0:
        return ">99.9%"
    return f"{value:.1f}%"


def points(fraction: float) -> str:
    """Fractions of probability become percentage points, and only here."""
    return f"{abs(fraction) * POINT:.1f}"


def signed_points(fraction: float) -> str:
    return f"{fraction * POINT:+.1f}"


def label_for(term: str, language: str) -> str:
    """The human name for a column, or the column itself.

    No cross-language fallback: showing an English reader a Chinese label is worse than showing
    them `laps_since_neutral_start`, which they can at least guess at. A missing label is a gap
    in this table and should look like one.
    """
    return LABELS.get(language, {}).get(term, term)


def _items(pairs, template: str, language: str, limit: int) -> str:
    joiner = "、" if language == "zh" else ", "
    return joiner.join(template.format(**p) for p in pairs[:limit])


def render(pack: dict, language: str = DEFAULT_LANGUAGE, limit: int = 3) -> list[str]:
    """An evidence pack becomes four short layers, in this order:

        1. what the raw inputs did          (checkable against the timing screen)
        2. what this model's number did     (the thing on screen)
        3. which signals carried it         (the attribution, named as signals)
        4. what to watch next               (a named variable, never a prediction)

    The order is the point. The first draft led with the attribution, so every sentence was
    about the decomposition and none was about the race - a reader cannot check "position and
    gap were the largest negative contributions", but they can check "P2 to P5, gap 2.1s to
    18.4s". Leading with the observation also keeps the model's arithmetic in its place: it
    explains the number, not the race.
    """
    if language not in LANGUAGES:
        raise ValueError(f"no templates for {language!r}")
    say = TEMPLATES[language]
    probability = pack["probability"]
    change = probability["change"]
    lines = []

    # ---------- 1. observed ----------
    seen = [row for row in pack.get("observed", []) if row.get("delta")]
    if seen:
        # Ordered by how much the model leaned on each input, not by the size of the raw change.
        # Raw sizes are not comparable across units: a tyre twenty-three laps younger has a
        # bigger number than a gap sixteen seconds wider, and says much less about the move.
        rank = {term: i for i, (term, _z, _p) in enumerate(pack.get("driver_features", {}).get("top", []))}
        seen.sort(key=lambda row: (rank.get(row["feature"], len(rank)), -abs(row["delta"])))
        items = [
            {
                "label": label_for(row["feature"], language),
                "before": _number(row["before"]),
                "after": _number(row["after"]),
            }
            for row in seen[:limit]
        ]
        lines.append(say["observed"].format(items=_items(items, say["observed_item"], language, limit)))

    # ---------- 2. the model's response ----------
    features = pack.get("driver_features", {})
    gross = float(features.get("offsetting", 0.0))
    if abs(change) < SMALL:
        # A near-zero net move is not the same as nothing happening. When the signals moved a
        # long way in both directions, saying "steady" alone hides the most interesting lap of
        # the race - the one where a pit stop and a safety car cancelled each other out.
        key = "offsetting" if gross > OFFSETTING else "steady"
        lines.append(say[key].format(driver=pack["driver"], after=percent(probability["after"])))
    else:
        lines.append(
            say["headline"].format(
                driver=pack["driver"],
                before=percent(probability["before"]),
                after=percent(probability["after"]),
                direction=say["up"] if change > 0 else say["down"],
                points=points(change),
            )
        )

    eligibility = pack.get("eligibility", {})
    joiner = "、" if language == "zh" else ", "
    if eligibility.get("left"):
        lines.append(say["left"].format(names=joiner.join(eligibility["left"])))
    if eligibility.get("joined"):
        lines.append(say["joined"].format(names=joiner.join(eligibility["joined"])))

    if abs(change) < SMALL and gross <= OFFSETTING:
        return lines

    own, field = pack["blocks"]["driver"], pack["blocks"]["field"]
    if abs(field) < SMALL <= abs(own):
        lines.append(say["own_only"])
    elif abs(own) < SMALL <= abs(field):
        lines.append(say["field_only"])
    elif abs(change) >= SMALL:
        lines.append(say["blocks"].format(own=signed_points(own), field=signed_points(field)))

    # ---------- 3. the signals ----------
    if features.get("cancelled"):
        lines.append(say["cancelled"].format(gross=points(gross)))
    else:
        pairs = [
            {"label": label_for(term, language), "points": signed_points(pts)}
            for term, _in_z, pts in features.get("top", [])
            if abs(pts) >= SMALL
        ]
        if pairs:
            lines.append(say["signals"].format(items=_items(pairs, say["item"], language, limit)))
            rest = features.get("other", {})
            if rest and abs(rest.get("in_points", 0.0)) >= SMALL:
                lines.append(
                    say["signals_other"].format(count=rest.get("terms", 0), points=signed_points(rest["in_points"]))
                )

    rivals = pack.get("field_move", {}).get("per_rival", {})
    if abs(field) >= SMALL and rivals:
        move = pack["field_move"]
        total = move["departures"] + move["movement"] + move["arrivals"]
        if abs(total) > 0:
            ranked = sorted(rivals.items(), key=lambda kv: -abs(kv[1]))
            pairs = [
                {"driver": name, "points": signed_points(field * part / total)}
                for name, part in ranked
                if abs(field * part / total) >= SMALL
            ]
            if pairs:
                lines.append(say["rivals"].format(items=_items(pairs, say["rival_item"], language, limit)))

    # ---------- 4. what to watch ----------
    watch = _watch(pack, language, limit)
    if watch:
        lines.append(say["watch"].format(items=watch))
    return lines


def _number(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


def _watch(pack: dict, language: str, limit: int) -> str:
    """A named variable to follow, chosen from what is already in the pack.

    Deliberately not a prediction and deliberately not generated: it names the inputs that
    carried the last move, because those are the ones whose next move will matter. Anything
    cleverer would be the model speaking about the race rather than about itself.
    """
    joiner = "、" if language == "zh" else ", "
    carried = [term for term, _z, pts in pack.get("driver_features", {}).get("top", []) if abs(pts) >= SMALL]
    rivals = sorted(pack.get("field_move", {}).get("per_rival", {}).items(), key=lambda kv: -abs(kv[1]))
    names = [label_for(term, language) for term in carried[:limit]]
    if rivals:
        names = names[: max(limit - 1, 1)] + [rivals[0][0]]
    return joiner.join(dict.fromkeys(names)) if names else ""


def render_level(pack: dict, language: str = DEFAULT_LANGUAGE, limit: int = 3) -> list[str]:
    """The standing picture: who the nearest rivals are, with both numbers named.

    The share and the rival's own probability are different quantities and get confused for
    each other constantly: a driver on 70% with a rival on 20% gives that rival a 67% *share* of
    the probability the leader does not hold. Printed alone that reads as "he has a 67% chance",
    which is wrong by a factor of three. Both are stated, and the share says what it is a share
    of.
    """
    level = pack.get("level")
    if not level or not level["threats"]:
        return []
    say = TEMPLATES[language]
    pairs = [
        {
            "driver": t["driver"],
            "probability": percent(t.get("probability", 0.0)),
            "share": percent(t["share"]),
            "driver_self": level["driver"],
        }
        for t in level["threats"]
    ]
    # The qualifier is said once, in the lead-in, rather than repeated after every rival. Three
    # copies of "of the probability sainz does not hold" in one sentence is how a careful
    # distinction turns into noise that readers skip - and skipping it is exactly the failure
    # the distinction exists to prevent.
    return [
        say["level"].format(
            driver=level["driver"],
            probability=percent(level["probability"]),
            remainder=percent(1.0 - level["probability"]),
            items=_items(pairs, say["threat"], language, limit),
        )
    ]
