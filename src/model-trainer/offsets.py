"""A shrunk per-driver correction on top of a frozen state model.

Adding driver identity to the feature table made every model worse, while a direct check showed
that driver-to-driver differences survive conditioning on position: among drivers leading in the
closing quarter, conversion to a win ranges from 53% to 89%. Both can be true. The signal exists;
estimating 44 free parameters for it on about 123 training races does not pay for itself.

This module takes the other route. The state model is left exactly as it is, and identity may
only adjust what it already said:

    score_i = log p0_i + delta_{driver(i)}

    P(i wins | this lap) = p0_i exp(delta_i) / sum_j p0_j exp(delta_j)

over the drivers still running in that lap. Three properties follow from the form:

  * with every delta at zero the corrected model *is* the base model, so the correction can only
    be credited with what it adds;
  * the probabilities stay normalised within the lap without a second rescaling;
  * each delta is interpretable as a relative odds multiplier - 0.2 is a factor of about 1.22,
    1.0 about 2.72 - which is a far easier scale to put a prior on than a penalty coefficient.

A Gaussian prior centred at zero does the shrinking: a driver with many races keeps most of their
estimate, one with few is pulled back towards the base model, and a driver never seen before
correctly gets zero rather than a borrowed value.

**The base probabilities must be out-of-fold.** A correction fitted on predictions the base model
made for its own training races learns to repair memorised fit rather than real error, and will
not behave the same way in deployment. `fit` refuses a frame that does not carry the
`base_from_races` column recording how many strictly earlier races produced each prediction.

**One race does not contribute fifty times.** A driver's offset is constant through a race, so
pooling every lap would count one outcome once per lap and make the estimate look far better
supported than it is. Fitting uses a small fixed set of progress snapshots instead, one lap per
race per snapshot, which keeps each race's contribution bounded and comparable.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

RACE = ["Season", "Round"]
SNAPSHOT = ["Season", "Round", "LapNumber"]
# Where in a race the offsets are fitted. Spread across the race so the correction is not tuned
# to one phase, and few enough that a single race cannot dominate the likelihood.
PROGRESS_POINTS = (0.25, 0.50, 0.75, 0.90)
FLOOR = 1e-12
# A prior whose width is zero holds the term at zero. Reading sigma <= 0 as "no penalty" would
# turn the tightest possible prior into the loosest, which is the opposite of what a caller
# switching a term off is asking for.
PINNED = 1e12


def precision(sigma: float) -> float:
    return 1.0 / sigma**2 if sigma > 0 else PINNED


def snapshot_rows(frame: pd.DataFrame, points: tuple[float, ...] = PROGRESS_POINTS) -> pd.DataFrame:
    """One lap per race per progress point: the lap whose progress is closest to each point."""
    if frame.empty:
        return frame
    wanted = []
    for point in points:
        distance = (frame["RaceProgress"] - point).abs()
        pick = distance.groupby([frame[c] for c in RACE], sort=False).idxmin()
        chosen = frame.loc[pick.to_numpy(), SNAPSHOT].drop_duplicates()
        wanted.append(chosen)
    keys = pd.concat(wanted, ignore_index=True).drop_duplicates()
    return frame.merge(keys, on=SNAPSHOT, how="inner")


class DriverOffsets:
    """Per-driver log-odds offsets, fitted by MAP with a Gaussian prior centred at zero.

    Args:
        sigma: prior standard deviation of an offset, in log-odds. Smaller means the correction
            has to earn its departure from the base model more convincingly. 0.25 lets a
            well-supported driver reach roughly a 1.3x relative odds change.
        points: the progress points sampled from each race.
        max_iter: L-BFGS iterations.
    """

    def __init__(self, sigma: float = 0.25, points: tuple[float, ...] = PROGRESS_POINTS, max_iter: int = 300):
        self.sigma = sigma
        self.points = points
        self.max_iter = max_iter
        self.offsets_: dict[str, float] = {}
        self.n_races_ = 0
        self.n_groups_ = 0

    # ---------- fitting ----------

    def fit(self, frame: pd.DataFrame) -> DriverOffsets:
        """Fit on out-of-fold base predictions.

        `frame` needs `base_prob`, `won`, `DriverId`, `RaceProgress`, Season, Round, LapNumber
        and `base_from_races`, the count of strictly earlier races the base prediction was
        trained on. Rows whose base prediction saw no earlier race carry no information about a
        correction and are dropped.
        """
        missing = {"base_prob", "won", "DriverId", "base_from_races", *SNAPSHOT} - set(frame.columns)
        if missing:
            raise ValueError(
                f"DriverOffsets.fit needs {sorted(missing)}. `base_prob` must be out-of-fold: a "
                "correction fitted on in-sample predictions repairs memorised fit, not real error."
            )
        usable = frame[frame["base_from_races"] > 0]
        sample = snapshot_rows(usable, self.points)
        sample = sample.sort_values(SNAPSHOT)
        self.n_races_ = int(sample.groupby(RACE).ngroups) if len(sample) else 0

        drivers = sorted(sample["DriverId"].dropna().unique())
        index = {name: i for i, name in enumerate(drivers)}
        self.drivers_ = drivers
        if not drivers:
            self.offsets_ = {}
            return self

        groups = sample.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
        sizes = np.diff(np.r_[starts, len(groups)])
        # A lap with one car, or with no winner recorded, says nothing about relative odds.
        target = sample["won"].to_numpy(dtype=float)
        keep = (sizes > 1) & (np.add.reduceat(target, starts) > 0)
        if not keep.any():
            self.offsets_ = dict.fromkeys(drivers, 0.0)
            return self

        rows = np.concatenate([np.arange(s, s + n) for s, n, k in zip(starts, sizes, keep, strict=True) if k])
        sizes = sizes[keep]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.n_groups_ = len(sizes)

        who = sample["DriverId"].map(index).to_numpy()[rows].astype(int)
        log_base = np.log(np.clip(sample["base_prob"].to_numpy()[rows], FLOOR, None))
        target = target[rows]
        totals = np.repeat(np.add.reduceat(target, starts), sizes)
        target = target / np.where(totals > 0, totals, 1.0)
        n_drivers = len(drivers)
        penalty = precision(self.sigma)

        def objective(delta: np.ndarray) -> tuple[float, np.ndarray]:
            score = log_base + delta[who]
            highest = np.repeat(np.maximum.reduceat(score, starts), sizes)
            exp = np.exp(score - highest)
            probability = exp / np.repeat(np.add.reduceat(exp, starts), sizes)
            loss = -float(np.sum(target * np.log(np.clip(probability, FLOOR, None))))
            grad = np.bincount(who, weights=probability - target, minlength=n_drivers)
            n = max(self.n_groups_, 1)
            # The prior is not divided by the group count: shrinkage must not weaken simply
            # because more snapshots were taken from the same races.
            return loss / n + penalty * float(delta @ delta) / 2, grad / n + penalty * delta

        result = minimize(
            objective, np.zeros(n_drivers), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter}
        )
        self.offsets_ = dict(zip(drivers, result.x.tolist(), strict=True))
        self.converged_ = bool(result.success)
        return self

    # ---------- applying ----------

    def delta(self, driver_ids: pd.Series) -> np.ndarray:
        """Offset per row. A driver the fit never saw gets zero, not a borrowed value."""
        return driver_ids.map(self.offsets_).fillna(0.0).to_numpy(dtype=float)

    def transform(self, frame: pd.DataFrame, prob_col: str = "base_prob") -> np.ndarray:
        """Corrected probability per row, renormalised within each lap."""
        base = np.clip(frame[prob_col].to_numpy(dtype=float), FLOOR, None)
        weighted = base * np.exp(self.delta(frame["DriverId"]))
        totals = (
            pd.Series(weighted, index=pd.MultiIndex.from_frame(frame[SNAPSHOT]))
            .groupby(level=[0, 1, 2])
            .transform("sum")
        )
        totals = totals.to_numpy()
        return np.where(totals > 0, weighted / totals, base)

    # ---------- reading ----------

    def table(self) -> pd.DataFrame:
        """Offsets as relative odds multipliers, which is the scale worth arguing about."""
        rows = [{"DriverId": d, "delta": v, "odds_multiplier": float(np.exp(v))} for d, v in self.offsets_.items()]
        return pd.DataFrame(rows).sort_values("delta", ascending=False).reset_index(drop=True)


class HierarchicalOffsets(DriverOffsets):
    """Candidate 4 in full: a long-run driver effect, a team-season effect, and a driver term
    that is allowed to change across the race.

        delta_{i,r,t} = a_{driver} + c_{team,season} + b_{driver} * (progress - 0.5)

    The three pieces answer three different objections to the single-offset version in ADR-014.
    `c` separates a car that was strong for one season from a driver who is strong across many,
    which matters because pairings are reshuffled every winter. `b` lets identity matter more in
    one phase of a race than another - the thing a linear model structurally cannot do, and the
    mechanism proposed for why F4 hurt the closing laps most. Progress is centred at 0.5 so the
    interaction vanishes mid-race and `a` keeps its meaning as the average effect.

    Each family gets its own prior width. `sigma_stage` is deliberately the tightest: a slope is
    estimated from the same races as the level, so it has strictly less to go on, and letting it
    roam would buy a fit that cannot repeat. With `sigma_team` and `sigma_stage` at zero this
    reduces exactly to `DriverOffsets`, which is what makes the comparison between them fair.
    """

    def __init__(
        self,
        sigma: float = 0.25,
        sigma_team: float = 0.25,
        sigma_stage: float = 0.05,
        points: tuple[float, ...] = PROGRESS_POINTS,
        max_iter: int = 300,
    ):
        super().__init__(sigma=sigma, points=points, max_iter=max_iter)
        self.sigma_team = sigma_team
        self.sigma_stage = sigma_stage
        self.team_offsets_: dict[tuple, float] = {}
        self.stage_offsets_: dict[str, float] = {}

    @staticmethod
    def _team_season(frame: pd.DataFrame) -> pd.Series:
        return frame["TeamId"].astype(str) + "@" + frame["Season"].astype(str)

    def fit(self, frame: pd.DataFrame) -> HierarchicalOffsets:
        needed = {"base_prob", "won", "DriverId", "TeamId", "base_from_races", *SNAPSHOT}
        missing = needed - set(frame.columns)
        if missing:
            raise ValueError(f"HierarchicalOffsets.fit needs {sorted(missing)}")
        sample = snapshot_rows(frame[frame["base_from_races"] > 0], self.points).sort_values(SNAPSHOT)
        self.n_races_ = int(sample.groupby(RACE).ngroups) if len(sample) else 0
        if sample.empty:
            return self

        drivers = sorted(sample["DriverId"].dropna().unique())
        teams = sorted(self._team_season(sample).dropna().unique())
        self.drivers_, self.teams_ = drivers, teams
        nd, nt = len(drivers), len(teams)
        if not nd:
            return self

        groups = sample.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
        starts = np.flatnonzero(np.r_[True, groups[1:] != groups[:-1]])
        sizes = np.diff(np.r_[starts, len(groups)])
        target = sample["won"].to_numpy(dtype=float)
        keep = (sizes > 1) & (np.add.reduceat(target, starts) > 0)
        if not keep.any():
            return self
        rows = np.concatenate([np.arange(s, s + n) for s, n, k in zip(starts, sizes, keep, strict=True) if k])
        sizes = sizes[keep]
        starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.n_groups_ = len(sizes)

        who = sample["DriverId"].map({n: i for i, n in enumerate(drivers)}).to_numpy()[rows].astype(int)
        crew = self._team_season(sample).map({n: i for i, n in enumerate(teams)}).to_numpy()[rows].astype(int)
        stage = sample["RaceProgress"].to_numpy(dtype=float)[rows] - 0.5
        log_base = np.log(np.clip(sample["base_prob"].to_numpy()[rows], FLOOR, None))
        target = target[rows]
        totals = np.repeat(np.add.reduceat(target, starts), sizes)
        target = target / np.where(totals > 0, totals, 1.0)

        # A term switched off is left out of the parameter vector rather than penalised into
        # submission. Pinning it with a huge precision instead puts 1e12 and 1e1 in the same
        # Hessian, and L-BFGS then spends its whole budget on the stiff directions and never
        # moves the term that was supposed to stay free.
        blocks = [
            ("driver", nd, self.sigma, who, None),
            ("team", nt, self.sigma_team, crew, None),
            ("stage", nd, self.sigma_stage, who, stage),
        ]
        active = [(name, size, sigma, idx, scale) for name, size, sigma, idx, scale in blocks if sigma > 0]
        offsets_at, total = {}, 0
        for name, size, *_ in active:
            offsets_at[name] = slice(total, total + size)
            total += size
        prior = np.concatenate([np.full(size, precision(sigma)) for _, size, sigma, _, _ in active])

        def objective(w: np.ndarray) -> tuple[float, np.ndarray]:
            score = log_base.copy()
            for name, _size, _sigma, idx, scale in active:
                piece = w[offsets_at[name]][idx]
                score = score + (piece if scale is None else piece * scale)
            highest = np.repeat(np.maximum.reduceat(score, starts), sizes)
            exp = np.exp(score - highest)
            probability = exp / np.repeat(np.add.reduceat(exp, starts), sizes)
            residual = probability - target
            loss = -float(np.sum(target * np.log(np.clip(probability, FLOOR, None))))
            grad = np.concatenate(
                [
                    np.bincount(idx, weights=residual if scale is None else residual * scale, minlength=size)
                    for _name, size, _sigma, idx, scale in active
                ]
            )
            n = max(self.n_groups_, 1)
            return loss / n + float(w @ (prior * w)) / 2, grad / n + prior * w

        result = minimize(objective, np.zeros(total), jac=True, method="L-BFGS-B", options={"maxiter": self.max_iter})
        w = result.x
        zeros_d, zeros_t = np.zeros(nd), np.zeros(nt)
        a = w[offsets_at["driver"]] if "driver" in offsets_at else zeros_d
        c = w[offsets_at["team"]] if "team" in offsets_at else zeros_t
        b = w[offsets_at["stage"]] if "stage" in offsets_at else zeros_d
        self.offsets_ = dict(zip(drivers, a.tolist(), strict=True))
        self.team_offsets_ = dict(zip(teams, c.tolist(), strict=True))
        self.stage_offsets_ = dict(zip(drivers, b.tolist(), strict=True))
        self.converged_ = bool(result.success)
        return self

    def delta(self, driver_ids: pd.Series) -> np.ndarray:  # pragma: no cover - needs the frame
        raise NotImplementedError("HierarchicalOffsets needs the whole frame; call transform")

    def transform(self, frame: pd.DataFrame, prob_col: str = "base_prob") -> np.ndarray:
        base = np.clip(frame[prob_col].to_numpy(dtype=float), FLOOR, None)
        a = frame["DriverId"].map(self.offsets_).fillna(0.0).to_numpy(dtype=float)
        c = self._team_season(frame).map(self.team_offsets_).fillna(0.0).to_numpy(dtype=float)
        b = frame["DriverId"].map(self.stage_offsets_).fillna(0.0).to_numpy(dtype=float)
        delta = a + c + b * (frame["RaceProgress"].to_numpy(dtype=float) - 0.5)
        weighted = base * np.exp(delta)
        totals = (
            pd.Series(weighted, index=pd.MultiIndex.from_frame(frame[SNAPSHOT]))
            .groupby(level=[0, 1, 2])
            .transform("sum")
            .to_numpy()
        )
        return np.where(totals > 0, weighted / totals, base)
