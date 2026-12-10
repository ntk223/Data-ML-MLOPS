"""Backtest: should the risk trend change the order of the priority list?

    python -m learnguard.evaluation.priority_backtest \
        --processed-dir <ingestion output> --work-dir <new dir> \
        --doc docs/PRIORITY_RULE_BACKTEST.md

Rules fixed before looking at results:

* Presentations 2013B, 2013J and 2014B only. The 2014J holdout is not read.
* Students (id_student) are split 60/20/20 into train/validation/test.
* One logistic model per cutoff, fitted on train students with the production
  preprocessing; train rows get out-of-fold scores.
* A day's population is the production one: status `scored` that day.
* Primary endpoint: precision@10 per module-presentation, averaged over days
  27, 41 and 55.
* Trend enters the ranking only if a rule beats score-only with a 95% CI above
  zero on validation, and the rule with the largest such gain also does on test.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

from learnguard.data.features import build_feature_snapshot
from learnguard.data.leakage import audit_snapshot
from learnguard.ml.preprocessing import (
    PreparedSplit,
    _build_transformer,
    _prepare_split,
)
from learnguard.ml.scoring import BatchScorer
from learnguard.ml.training import LOGISTIC_BASELINE_PARAMS
from learnguard.ml.trajectory import TRAJECTORY_CUTOFF_DAYS

SEED = 42
PRESENTATIONS = ("2013B", "2013J", "2014B")
DECISION_DAYS = (27, 41, 55)
K_VALUES = (10, 20, 50)
PRIMARY_K = 10  # default advisor capacity of the priority list
FLAT_TOLERANCE = 0.05  # current backend value
TOLERANCES = (0.03, 0.05, 0.10)
BAND = 0.15
RULES = ("tie_trend", "band_rising", "combined")
KEY = ["code_module", "code_presentation", "id_student"]
_EVALUATION_SPLITS = ("validation", "test")


def student_partition(ids: np.ndarray) -> np.ndarray:
    """Stable 60/20/20 assignment of students."""
    buckets = np.array([
        int(sha256(f"priority-backtest:{value}".encode()).hexdigest(), 16) % 100 for value in ids
    ])
    return np.where(buckets < 60, "train", np.where(buckets < 80, "validation", "test"))


def add_trend_features(points: pd.DataFrame, key: list[str]) -> pd.DataFrame:
    """delta_prev, delta_first and slope from scored points at or before each cutoff."""
    result = points.sort_values([*key, "cutoff_day"], kind="mergesort").reset_index(drop=True)
    grouped = result.groupby(key, sort=False)
    result["delta_prev"] = result["score"] - grouped["score"].shift(1)
    first = grouped["score"].transform("first")
    count = grouped.cumcount()
    result["delta_first"] = (result["score"] - first).where(count > 0)
    # least-squares slope over the points so far, per 14-day step
    x = (result["cutoff_day"] - TRAJECTORY_CUTOFF_DAYS[0]) / 14.0
    moments = pd.DataFrame({
        "x": x, "y": result["score"], "xx": x * x, "xy": x * result["score"],
    })
    sums = moments.groupby([result[name] for name in key], sort=False).cumsum()
    n = count + 1
    denominator = n * sums["xx"] - sums["x"] ** 2
    result["slope"] = ((n * sums["xy"] - sums["x"] * sums["y"]) / denominator).where(count > 0)
    return result


def weighted_top_k(labels: np.ndarray, weights: np.ndarray, k: int) -> tuple[float, float]:
    """Precision and recall of the first k places; rows already in rank order."""
    before = np.cumsum(weights) - weights
    taken = np.clip(k - before, 0, weights)
    found = float((taken * labels).sum())
    places = float(taken.sum())
    positives = float((weights * labels).sum())
    return (
        found / places if places else float("nan"),
        found / positives if positives else float("nan"),
    )


def rank_order(group: pd.DataFrame, rule: str) -> np.ndarray:
    """Positions of the group's rows, first to review first. Ties end on the key."""
    key = group["key"].to_numpy()
    score = group["score"].to_numpy()
    not_rising = ~(group["delta_prev"].to_numpy() > FLAT_TOLERANCE)
    if rule == "score_only":
        columns: tuple[np.ndarray, ...] = (-score,)
    elif rule == "tie_trend":
        columns = (-score, not_rising)
    elif rule == "band_rising":
        band = np.minimum(np.floor(score / BAND + 1e-9), np.ceil(1 / BAND) - 1)
        columns = (-band, not_rising, -score)
    elif rule == "combined":
        columns = (-group["combined"].to_numpy(),)
    else:
        raise ValueError(f"priority_rule_unknown:{rule}")
    return np.lexsort((key, *reversed(columns)))


def wilson_interval(successes: int, total: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    if not total:
        return None, None
    rate = successes / total
    denominator = 1 + z * z / total
    centre = (rate + z * z / (2 * total)) / denominator
    half = z * np.sqrt(rate * (1 - rate) / total + z * z / (4 * total * total)) / denominator
    return float(centre - half), float(centre + half)


def decide(validation: dict[str, dict[str, float]], test: dict[str, dict[str, float]]) -> str:
    """Choose on validation, confirm on test; otherwise keep score-only."""
    winners = [rule for rule, effect in validation.items() if effect["ci_low"] > 0]
    if not winners:
        return "score_only"
    chosen = max(winners, key=lambda rule: validation[rule]["difference"])
    return chosen if test[chosen]["ci_low"] > 0 else "score_only"


# --- data ---------------------------------------------------------------------

def _build_points(processed: Path, work: Path) -> tuple[pd.DataFrame, list[dict[str, object]]]:
    """Leakage-audited snapshot and model per cutoff; one row per student-cutoff."""
    frames, cohorts = [], []
    previous: pd.DataFrame | None = None
    scorer = BatchScorer()
    for day in TRAJECTORY_CUTOFF_DAYS:
        snapshot_path = work / f"day-{day}" / "snapshot.parquet"
        snapshot_path.parent.mkdir(parents=True)
        build_feature_snapshot(processed, snapshot_path, day)
        if audit_snapshot(snapshot_path, processed, day).status != "ok":
            raise ValueError(f"priority_backtest_leakage_audit_failed:day={day}")
        snapshot = pd.read_parquet(snapshot_path)
        snapshot = snapshot[snapshot["code_presentation"].isin(PRESENTATIONS)]
        data = _prepare_split("backtest", snapshot)
        partition = student_partition(data.keys["id_student"].to_numpy())
        y = data.y.to_numpy(dtype=np.int64)
        train = partition == "train"
        scores = np.full(len(y), np.nan)

        def fit_score(fit: np.ndarray, apply: np.ndarray, data: PreparedSplit = data,
                      y: np.ndarray = y, scores: np.ndarray = scores) -> None:
            transformer = _build_transformer()
            model = LogisticRegression(**LOGISTIC_BASELINE_PARAMS)
            model.fit(transformer.fit_transform(data.X[fit]), y[fit])
            scores[apply] = model.predict_proba(transformer.transform(data.X[apply]))[:, 1]

        fit_score(train, ~train)
        positions = np.flatnonzero(train)
        groups = data.keys["id_student"].to_numpy()[positions]
        for inner, outer in GroupKFold(n_splits=5).split(positions, groups=groups):
            fit_mask = np.zeros(len(y), dtype=bool)
            apply_mask = np.zeros(len(y), dtype=bool)
            fit_mask[positions[inner]] = True
            apply_mask[positions[outer]] = True
            fit_score(fit_mask, apply_mask)

        insufficient = data.X["insufficient_data"].to_numpy(dtype=bool)
        frame = data.keys.copy()
        frame["cutoff_day"] = day
        frame["partition"] = partition
        frame["outcome"] = y
        frame["score"] = scores
        frame["status"] = [
            scorer.assign_review_state(
                float(score), 0.5, 1.0 - abs(2.0 * float(score) - 1.0),
                "insufficient_data" if missing else "ok",
            ).value
            for score, missing in zip(scores, insufficient)
        ]
        frames.append(frame)

        current = frame[[*KEY, "outcome"]]
        cohort: dict[str, object] = {
            "cutoff_day": day, "students": len(frame), "adverse_rate": float(y.mean()),
            "status_counts": {k: int(v) for k, v in frame["status"].value_counts().items()},
        }
        if previous is not None:
            left = previous.merge(current[KEY], on=KEY, how="left", indicator=True)
            gone = left[left["_merge"] == "left_only"]
            cohort["left_since_previous"] = len(gone)
            cohort["left_since_previous_adverse_rate"] = (
                float(gone["outcome"].mean()) if len(gone) else None
            )
        cohorts.append(cohort)
        previous = current
    return pd.concat(frames, ignore_index=True), cohorts


def _scored_with_trend(points: pd.DataFrame) -> pd.DataFrame:
    scored = add_trend_features(points[points["status"] == "scored"], KEY)
    scored["key"] = (
        scored["code_module"].astype(str) + "|" + scored["code_presentation"].astype(str)
        + "|" + scored["id_student"].astype(str)
    )
    # Tie order must not depend on the raw id, as in the served list (pseudonymous key).
    scored["key"] = [sha256(value.encode()).hexdigest() for value in scored["key"]]
    return scored


def _logit(score: pd.Series) -> np.ndarray:
    clipped = np.clip(score.to_numpy(dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(clipped / (1 - clipped))


def _fit_second_stage(train: pd.DataFrame, evaluate: pd.DataFrame, extra: Sequence[str]) -> np.ndarray:
    def matrix(frame: pd.DataFrame) -> np.ndarray:
        columns = [_logit(frame["score"])]
        columns += [frame[name].fillna(0.0).to_numpy(dtype=np.float64) for name in extra]
        return np.column_stack(columns)

    model = LogisticRegression(C=1e6, max_iter=5000, random_state=SEED)
    model.fit(matrix(train), train["outcome"].to_numpy())
    return model.predict_proba(matrix(evaluate))[:, 1]


# --- bootstrap ----------------------------------------------------------------

def _student_weights(frame: pd.DataFrame, repeats: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial weights per student; resampling keeps all rows of a student together."""
    _, codes = np.unique(frame["id_student"].to_numpy(), return_inverse=True)
    students = int(codes.max()) + 1
    rng = np.random.default_rng(seed)
    return codes, rng.multinomial(students, np.full(students, 1 / students), size=repeats)


def _paired(statistic: Callable[[np.ndarray], np.ndarray], frame: pd.DataFrame,
            repeats: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Point estimate and percentile 95% interval of a vector statistic."""
    codes, draws = _student_weights(frame, repeats, SEED)
    point = statistic(np.ones(len(frame)))
    samples = np.array([statistic(draw[codes].astype(np.float64)) for draw in draws])
    low, high = np.nanpercentile(samples, [2.5, 97.5], axis=0)
    return point, low, high


def _effect(point: float, low: float, high: float) -> dict[str, float]:
    return {"difference": round(float(point), 5), "ci_low": round(float(low), 5),
            "ci_high": round(float(high), 5)}


# --- analyses -----------------------------------------------------------------

def _question_one(scored: pd.DataFrame, repeats: int) -> dict[str, object]:
    """Does trend add information beyond the current score?"""
    variants = {"delta_prev": ["delta_prev"], "delta_first": ["delta_first"], "slope": ["slope"]}
    history = scored[scored["delta_prev"].notna() & scored["cutoff_day"].isin(DECISION_DAYS)]
    predictions: dict[str, list[pd.DataFrame]] = {split: [] for split in _EVALUATION_SPLITS}
    for day in DECISION_DAYS:
        rows = history[history["cutoff_day"] == day]
        train = rows[rows["partition"] == "train"]
        for split in _EVALUATION_SPLITS:
            evaluate = rows[rows["partition"] == split].copy()
            evaluate["p_score"] = _fit_second_stage(train, evaluate, [])
            for name, extra in variants.items():
                evaluate[f"p_{name}"] = _fit_second_stage(train, evaluate, extra)
            predictions[split].append(evaluate)

    result: dict[str, object] = {}
    for split, parts in predictions.items():
        frame = pd.concat(parts, ignore_index=True)
        y = frame["outcome"].to_numpy()
        names = ("p_score", *[f"p_{name}" for name in variants])
        probabilities = [np.clip(frame[name].to_numpy(), 1e-12, 1 - 1e-12) for name in names]
        losses = [-(y * np.log(p) + (1 - y) * np.log(1 - p)) for p in probabilities]

        def statistic(weights: np.ndarray, y: np.ndarray = y, losses: list = losses,
                      probabilities: list = probabilities) -> np.ndarray:
            loss = [float((weights * value).sum() / weights.sum()) for value in losses]
            auc = [float(average_precision_score(y, p, sample_weight=weights)) for p in probabilities]
            return np.array(
                [loss[0], auc[0]]
                + [value - loss[0] for value in loss[1:]]
                + [value - auc[0] for value in auc[1:]]
            )

        point, low, high = _paired(statistic, frame, repeats)
        count = len(variants)
        result[split] = {
            "rows": len(frame), "students": int(frame["id_student"].nunique()),
            "score_only": {"log_loss": round(float(point[0]), 5), "pr_auc": round(float(point[1]), 5)},
            "variants": {
                name: {
                    "log_loss": _effect(point[2 + i], low[2 + i], high[2 + i]),
                    "pr_auc": _effect(point[2 + count + i], low[2 + count + i], high[2 + count + i]),
                }
                for i, name in enumerate(variants)
            },
        }
    return result


def _trend_labels(delta: pd.Series, tolerance: float) -> np.ndarray:
    return np.where(delta > tolerance, "rising", np.where(delta < -tolerance, "falling", "flat"))


def _band_table(scored: pd.DataFrame) -> list[dict[str, object]]:
    history = scored[scored["delta_prev"].notna() & scored["cutoff_day"].isin(DECISION_DAYS)].copy()
    top = int(np.ceil(1 / BAND)) - 1
    history["band"] = np.minimum(np.floor(history["score"] / BAND + 1e-9), top).astype(int)
    history["trend"] = _trend_labels(history["delta_prev"], FLAT_TOLERANCE)
    table = []
    for split in _EVALUATION_SPLITS:
        rows = history[history["partition"] == split]
        for (band, trend), group in rows.groupby(["band", "trend"]):
            low, high = wilson_interval(int(group["outcome"].sum()), len(group))
            table.append({
                "split": split, "band": f"{band * BAND:.2f}-{min(1.0, (band + 1) * BAND):.2f}",
                "trend": trend, "n": len(group),
                "outcome_rate": round(float(group["outcome"].mean()), 4),
                "ci_low": round(low or 0.0, 4), "ci_high": round(high or 0.0, 4),
            })
    return table


def _question_two(scored: pd.DataFrame, repeats: int) -> dict[str, object]:
    """precision@K and recall@K of each ranking rule, minus score-only."""
    scored = scored.copy()
    scored["combined"] = np.nan
    scored["no_previous"] = scored["delta_prev"].isna().astype(float)
    for day in DECISION_DAYS:
        day_rows = scored["cutoff_day"] == day
        scored.loc[day_rows, "combined"] = _fit_second_stage(
            scored[day_rows & (scored["partition"] == "train")], scored[day_rows],
            ["delta_prev", "no_previous"],
        )
    result: dict[str, object] = {}
    for split in _EVALUATION_SPLITS:
        frame = scored[
            (scored["partition"] == split) & scored["cutoff_day"].isin(DECISION_DAYS)
        ].reset_index(drop=True)
        labels = frame["outcome"].to_numpy()
        groups = []
        for (day, _, _), group in frame.groupby(
            ["cutoff_day", "code_module", "code_presentation"], sort=True,
        ):
            index = group.index.to_numpy()
            orders = [index[rank_order(group, rule)] for rule in ("score_only", *RULES)]
            groups.append((day, orders))

        def statistic(weights: np.ndarray, labels: np.ndarray = labels,
                      groups: list = groups) -> np.ndarray:
            # values[group, rule, k, precision|recall]
            values = np.array([
                [[weighted_top_k(labels[order], weights[order], k) for k in K_VALUES]
                 for order in orders]
                for _, orders in groups
            ])
            days = np.array([day for day, _ in groups])
            by_day = np.array([np.nanmean(values[days == day], axis=0) for day in DECISION_DAYS])
            return np.concatenate([by_day, by_day.mean(axis=0, keepdims=True)]).ravel()

        shape = (len(DECISION_DAYS) + 1, len(RULES) + 1, len(K_VALUES), 2)
        codes, draws = _student_weights(frame, repeats, SEED)
        point = statistic(np.ones(len(frame))).reshape(shape)
        samples = np.array([statistic(draw[codes].astype(np.float64)) for draw in draws])
        samples = samples.reshape((repeats, *shape))
        # paired: every rule is compared with score-only inside the same resample
        diff_low, diff_high = np.nanpercentile(samples - samples[:, :, :1], [2.5, 97.5], axis=0)
        table = []
        for d, label in enumerate((*DECISION_DAYS, "mean")):
            for k_index, k in enumerate(K_VALUES):
                entry: dict[str, object] = {
                    "day": label, "k": k,
                    "score_only": {
                        "precision": round(float(point[d, 0, k_index, 0]), 5),
                        "recall": round(float(point[d, 0, k_index, 1]), 5),
                    },
                }
                for r, rule in enumerate(RULES, start=1):
                    entry[rule] = {
                        metric: _effect(
                            point[d, r, k_index, m] - point[d, 0, k_index, m],
                            diff_low[d, r, k_index, m], diff_high[d, r, k_index, m],
                        )
                        for m, metric in enumerate(("precision", "recall"))
                    }
                table.append(entry)
        sizes = [len(orders[0]) for _, orders in groups]
        result[split] = {
            "rows": len(frame), "ranked_lists": len(groups),
            "median_list_size": float(np.median(sizes)), "table": table,
        }
    return result


def _primary(question_two: dict[str, object], split: str) -> dict[str, dict[str, float]]:
    table = question_two[split]["table"]  # type: ignore[index]
    entry = next(row for row in table if row["day"] == "mean" and row["k"] == PRIMARY_K)
    return {rule: entry[rule]["precision"] for rule in RULES}


def _question_three(scored: pd.DataFrame, repeats: int) -> dict[str, object]:
    """Where should the flat threshold sit?"""
    history = scored[scored["delta_prev"].notna() & scored["cutoff_day"].isin(DECISION_DAYS)]
    result: dict[str, object] = {}
    for split in _EVALUATION_SPLITS:
        parts = []
        for day in DECISION_DAYS:
            rows = history[history["cutoff_day"] == day]
            evaluate = rows[rows["partition"] == split].copy()
            evaluate["expected"] = _fit_second_stage(rows[rows["partition"] == "train"], evaluate, [])
            parts.append(evaluate)
        frame = pd.concat(parts, ignore_index=True)
        delta = frame["delta_prev"]
        quantiles = {
            f"p{int(q * 100):02d}": round(float(delta.quantile(q)), 4)
            for q in (0.05, 0.25, 0.5, 0.75, 0.95)
        }
        thresholds = []
        for tolerance in TOLERANCES:
            labels = _trend_labels(delta, tolerance)
            outcome = frame["outcome"].to_numpy(dtype=np.float64)
            residual = outcome - frame["expected"].to_numpy()
            masks = [labels == name for name in ("rising", "flat", "falling")]

            def statistic(weights: np.ndarray, residual: np.ndarray = residual,
                          masks: list = masks) -> np.ndarray:
                return np.array([
                    float((weights * residual)[mask].sum() / weights[mask].sum())
                    if weights[mask].sum() else np.nan
                    for mask in masks
                ])

            point, low, high = _paired(statistic, frame, repeats)
            groups = {}
            for i, name in enumerate(("rising", "flat", "falling")):
                mask = masks[i]
                groups[name] = {
                    "n": int(mask.sum()), "share": round(float(mask.mean()), 4),
                    "outcome_rate": round(float(outcome[mask].mean()), 4) if mask.any() else None,
                    "observed_minus_expected": _effect(point[i], low[i], high[i]) if mask.any() else None,
                }
            thresholds.append({"tolerance": tolerance, "groups": groups})
        result[split] = {"rows": len(frame), "delta_quantiles": quantiles, "thresholds": thresholds}
    return result


# --- report -------------------------------------------------------------------

def _signed(effect: dict[str, float]) -> str:
    return f"{effect['difference']:+.4f} [{effect['ci_low']:+.4f}, {effect['ci_high']:+.4f}]"


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(value) for value in row) + " |" for row in rows]
    return [*lines, ""]


def _render(result: dict) -> str:
    lines = [
        "# Priority rule backtest", "",
        "Generated by `python -m learnguard.evaluation.priority_backtest`; do not edit by hand.",
        "", f"- Input: `{result['input']['processed_dir']}`",
        f"- `studentInfo` sha256 `{result['input']['student_info_sha256']}`",
        f"- Seed {SEED}; {result['bootstrap']} bootstrap resamples of students; 95% percentile intervals.",
        "- Presentations 2013B, 2013J, 2014B. The 2014J holdout is not read.",
        "- Students split 60/20/20 (train/validation/test) by a hash of `id_student`.",
        "- Population per day: students with status `scored` (manual review and insufficient data excluded).",
        ("- This is a student-grouped split, not a temporal one: it does not show how the rule "
        "behaves on a future presentation."),
        "", "## Decision", "", result["decision_text"], "",
        (f"Primary endpoint (fixed in advance): precision@{PRIMARY_K} per module-presentation, "
        "mean of days 27, 41, 55. Difference from score-only:"), "",
    ]
    lines += _table(("rule", "validation", "test"), [
        (rule, _signed(result["primary"]["validation"][rule]), _signed(result["primary"]["test"][rule]))
        for rule in RULES
    ])
    lines += [
        ("Rules: `tie_trend` rising first only on exactly equal scores; `band_rising` 0.15 score "
        "band, then rising, then score; `combined` logistic on score, delta and a no-history flag, "
        "fitted on train."), "",
        "## 1. Does trend add information beyond the current score?", "",
        ("Logistic on logit(score), with and without one trend variable, days 27/41/55, rows with an "
        "earlier scored point. Log-loss: negative is better. PR-AUC: positive is better. These are "
        "secondary results: many comparisons, no correction."), "",
    ]
    rows = []
    for split, data in result["question_one"].items():
        rows.append((split, f"score only (n={data['rows']})",
                     f"{data['score_only']['log_loss']:.4f}", f"{data['score_only']['pr_auc']:.4f}"))
        rows += [(split, f"+ {name}", _signed(value["log_loss"]), _signed(value["pr_auc"]))
                 for name, value in data["variants"].items()]
    lines += _table(("split", "model", "log-loss", "PR-AUC"), rows)
    lines += [
        ("Outcome rate (Fail or Withdrawn) by 0.15 score band and trend (flat = within "
        f"{FLAT_TOLERANCE}). Wilson intervals treat rows as independent, although a student can "
        "appear on several days."), "",
    ]
    lines += _table(("split", "score band", "trend", "n", "rate", "95% CI"), [
        (r["split"], r["band"], r["trend"], r["n"], r["outcome_rate"],
         f"{r['ci_low']}-{r['ci_high']}")
        for r in result["bands"]
    ])
    lines += ["## 2. precision@K and recall@K", "",
              ("Mean over module-presentation lists. Lists here hold only the students of one split "
              "(about a fifth of a module), so a given K covers a larger share of the list than in "
              "production."), ""]
    for split, data in result["question_two"].items():
        lines += [(f"### {split} ({data['rows']} rows, {data['ranked_lists']} lists, median list "
                  f"size {data['median_list_size']:.0f})"), ""]
        for metric in ("precision", "recall"):
            lines += _table(
                ("day", "K", f"score only {metric}@K", *[f"{rule} minus score only" for rule in RULES]),
                [(row["day"], row["k"], f"{row['score_only'][metric]:.4f}",
                  *[_signed(row[rule][metric]) for rule in RULES]) for row in data["table"]],
            )
    lines += ["## 3. Flat threshold", "",
              ("Delta = score minus the previous scored point. `observed - expected` compares the "
              "outcome rate with the score-only probability, so it is the part of the outcome the "
              "current score does not explain."), ""]
    for split, data in result["question_three"].items():
        quantiles = ", ".join(f"{k} {v:+.4f}" for k, v in data["delta_quantiles"].items())
        lines += [f"### {split} (n={data['rows']})", "", f"Delta quantiles: {quantiles}", ""]
        lines += _table(("tolerance", "group", "n", "share", "outcome rate", "observed - expected"), [
            (item["tolerance"], name, g["n"], g["share"], g["outcome_rate"],
             _signed(g["observed_minus_expected"]) if g["observed_minus_expected"] else "not available")
            for item in data["thresholds"] for name, g in item["groups"].items()
        ])
    lines += ["## Survivorship", "",
              ("A student who has withdrawn by a cutoff leaves that cohort, so trends exist only for "
              "students still registered. The table shows who leaves between cutoffs and how often "
              "their outcome is adverse: the trend results do not cover them, and they do not show "
              "whether the trend helps to catch students who withdraw before the next cutoff."), ""]
    lines += _table(
        ("cutoff day", "students", "adverse rate", "left since previous", "their adverse rate"),
        [(c["cutoff_day"], c["students"], f"{c['adverse_rate']:.4f}",
          c.get("left_since_previous", "-"),
          "-" if c.get("left_since_previous_adverse_rate") is None
          else f"{c['left_since_previous_adverse_rate']:.4f}")
         for c in result["cohorts"]],
    )
    return "\n".join(lines)


def run_backtest(processed: Path, work: Path, repeats: int) -> dict[str, object]:
    info = processed / "studentInfo.parquet"
    if not info.is_file():
        info = processed / "canonical" / "studentInfo.parquet"
    work.mkdir(parents=True, exist_ok=True)
    points, cohorts = _build_points(processed, work)
    points.to_parquet(work / "points.parquet", index=False)
    scored = _scored_with_trend(points)
    question_two = _question_two(scored, repeats)
    primary = {split: _primary(question_two, split) for split in _EVALUATION_SPLITS}
    chosen = decide(primary["validation"], primary["test"])
    text = (
        "No trend rule met the criterion. Rank by score only and show the trend as information."
        if chosen == "score_only"
        else f"`{chosen}` met the criterion on validation and test; use it for the ranking."
    )
    return {
        "input": {"processed_dir": str(processed),
                  "student_info_sha256": sha256(info.read_bytes()).hexdigest()},
        "seed": SEED, "bootstrap": repeats, "decision": chosen, "decision_text": text,
        "primary": primary, "cohorts": cohorts,
        "question_one": _question_one(scored, repeats), "bands": _band_table(scored),
        "question_two": question_two, "question_three": _question_three(scored, repeats),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="priority rule backtest")
    parser.add_argument("--processed-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--doc", type=Path, default=Path("docs/PRIORITY_RULE_BACKTEST.md"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args(argv)
    available = any(
        (root / "studentInfo.parquet").is_file()
        for root in (args.processed_dir, args.processed_dir / "canonical")
    )
    args.doc.parent.mkdir(parents=True, exist_ok=True)
    if not available:
        args.doc.write_text(
            "# Priority rule backtest\n\nResult: not available (no OULAD input).\n", encoding="utf-8",
        )
        return 1
    result = run_backtest(args.processed_dir, args.work_dir, args.bootstrap)
    (args.work_dir / "priority_backtest.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8",
    )
    args.doc.write_text(_render(result), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
