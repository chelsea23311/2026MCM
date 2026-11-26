"""第一问：数据处理 → RF/Ridge → 10维效用 → Softmax → 赛果计分。

默认读取冻结模型；train和search另存新文件，不替换冻结版本。
"""
import argparse
import json
import re
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import joblib
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import differential_evolution
from scipy.special import logit
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data/features.csv"
INDUSTRY_WEIGHTS = {
    "Influencers": 0.465,
    "Athletes": 0.258,
    "Entertainers": 0.155,
    "Anchors": 0.076,
    "Dignitaries": 0.046,
}
GENRES = {
    "A": ["samba", "jive", "contemporary", "lyrical", "freestyle"],
    "B": ["waltz", "viennese waltz", "foxtrot", "rumba", "salsa", "cha-cha-cha"],
    "C": [
        "jazz", "tango", "argentine tango", "paso doble", "quickstep",
        "charleston", "hip-hop", "swing", "mambo", "lindy hop", "lindhop",
        "disco", "hustle", "jitterbug", "boogie woogie", "lambada",
        "team dance", "group", "fusion",
    ],
}
ALIASES = {(29, "Veron Davis"): "Vernon Davis"}


# 一、职业、年龄和舞种
def contains_keyword(text, keywords):
    for keyword in keywords:
        if keyword in text:
            return True
    return False


def industry_category(value):
    """原始职业 → 5类职业，保持原来的判断顺序。"""
    text = str(value).strip().lower()
    if contains_keyword(text, ["social media", "tv personality", "reality", "youtub",
                               "beauty", "magician", "con artist"]):
        return "Influencers"
    if contains_keyword(text, ["athlete", "racing", "fitness"]):
        return "Athletes"
    if contains_keyword(text, ["anchor", "radio", "journalist", "broadcaster",
                               "motivational", "presenter"]):
        return "Anchors"
    if contains_keyword(text, ["politic", "entrepreneur", "astronaut", "military", "conservation"]):
        return "Dignitaries"
    if contains_keyword(text, ["actor", "actress", "singer", "rapper", "model",
                               "comedian", "musician", "producer", "fashion"]):
        return "Entertainers"
    raise ValueError(f"Unmapped industry: {value!r}")


def age_category(age):
    """年龄 → 青年／中年／年长。"""
    if not np.isfinite(float(age)):
        raise ValueError("Age is required for the AHP baseline")
    if age <= 31:
        return "Young"
    if age <= 42:
        return "Middle"
    return "Senior"


def baseline_popularity(frame):
    """两类固定先验权重 → Pi，不直接读取旧Pi_score列。"""
    industry_groups = frame["celebrity_industry"].map(industry_category)
    age_groups = frame["celebrity_age_during_season"].map(age_category)
    industry_scores = industry_groups.map(INDUSTRY_WEIGHTS)
    age_scores = age_groups.map({"Young": 0.658, "Middle": 0.263, "Senior": 0.079})
    popularity = 0.5 * industry_scores + 0.5 * age_scores
    return popularity.to_numpy()


def genre_vector(value, genres=None):
    """舞种文本 → A/B/Cone-hot向量，命中多个类别时均分。"""
    if pd.isna(value):
        return np.zeros(3)
    text = str(value).strip().lower()
    text = text.replace("cha cha cha", "cha-cha-cha")  # 文本替换
    text = text.replace("contemp.", "contemporary")
    mapping = GENRES
    if genres is not None:
        mapping = genres

    
    dance_patterns = []
    for dance in mapping["A"]:
        dance_patterns.append((dance, 0))
    for dance in mapping["B"]:
        dance_patterns.append((dance, 1))
    for dance in mapping["C"]:
        dance_patterns.append((dance, 2))
    # 先匹配长名称，避免argentine tango又被识别成普通tango。
    dance_patterns.sort(key=lambda item: len(item[0]), reverse=True)
    matched_categories = set()
    for dance, category_index in dance_patterns:
        if dance in text:
            matched_categories.add(category_index)
            text = text.replace(dance, " ")

    result = np.zeros(3)
    if matched_categories:
        category_weight = 1 / len(matched_categories)
        for category_index in matched_categories:
            result[category_index] = category_weight
    return result


# 二、读取赛季和真实赛果
@dataclass
class Season:
    number: int
    frame: pd.DataFrame
    weeks: np.ndarray
    scores: np.ndarray
    history: np.ndarray
    genres: np.ndarray
    active: np.ndarray
    eliminations: dict
    podium: np.ndarray
    pi: np.ndarray
    excluded_eliminations: list


def find_week_numbers(columns):
    week_numbers = set()
    for column in columns:
        match = re.fullmatch(r"week(\d+)_judge\d+_score", column)
        if match is not None:
            week_numbers.add(int(match.group(1)))
    return sorted(week_numbers)


def judge_columns(frame, week):
    columns = []
    for column in frame.columns:
        if re.fullmatch(fr"week{week}_judge\d+_score", column):
            columns.append(column)
    return columns


def normalized_week_scores(group, week):
    columns = judge_columns(group, week)
    raw_scores = group[columns].apply(pd.to_numeric, errors="raise").to_numpy(float)
    valid = np.isfinite(raw_scores) & (raw_scores > 0)
    judge_counts = valid.sum(axis=1)
    score_totals = np.where(valid, raw_scores, 0).sum(axis=1)
    normalized = np.divide(
        score_totals, 10 * judge_counts,
        out=np.zeros(len(group)), where=judge_counts > 0,
    )
    return normalized


def recorded_eliminations(group, weeks, active, season_number):
    """读取普通淘汰记录，更新淘汰后的在赛标记。"""
    eliminations = {}
    excluded = []
    for person_index, result in enumerate(group["results"].astype(str)):
        match = re.search(r"Eliminated Week (\d+)", result, re.I)
        if match is None:
            continue  # Withdrew不是普通投票淘汰。
        week = int(match.group(1))
        if week not in weeks:
            continue
        time_index = int(np.flatnonzero(weeks == week)[0])
        if active[time_index, person_index]:
            eliminations.setdefault(time_index, []).append(person_index)
        else:
            excluded.append({
                "Season": int(season_number), "Week": week,
                "Celebrity_Name": group.loc[person_index, "celebrity_name"],
                "Reason": "no valid score or sequence already terminated",
            })
        active[time_index + 1:, person_index] = False
    return eliminations, excluded


def season_genres(group, weeks, mapping):
    result = []
    for week in weeks:
        default_values = pd.Series(np.nan, index=group.index)
        dance_values = group.get(f"week{week}_dance", default_values)
        week_vectors = []
        for value in dance_values:
            week_vectors.append(genre_vector(value, mapping))
        result.append(week_vectors)
    return np.array(result)


def make_season(number, group, all_weeks, mapping):
    group = group.reset_index(drop=True)
    score_rows = []
    for week in all_weeks:
        score_rows.append(normalized_week_scores(group, week))
    scores = np.array(score_rows)
    valid_weeks = np.flatnonzero((scores > 0).any(axis=1))
    if len(valid_weeks) == 0:
        raise ValueError(f"Season {number} has no observed performances")
    end = valid_weeks[-1] + 1
    scores = scores[:end]
    weeks = np.array(all_weeks[:end])

    # 缺失或零分终止有效序列，不补造评分。
    active = np.logical_and.accumulate(scores > 0, axis=0)
    eliminations, excluded = recorded_eliminations(group, weeks, active, number)
    scores = np.where(active, scores, 0)
    history = np.zeros_like(scores)
    for time_index, week in enumerate(weeks):
        if time_index > 0:
            history[time_index] = scores[:time_index].sum(axis=0) / (week - 1)

    podium = []
    for label in ["1st Place", "2nd Place", "3rd Place"]:
        indices = np.flatnonzero(group["results"].eq(label))
        if len(indices) != 1:
            raise ValueError(f"Season {number}: expected one {label}")
        podium.append(indices[0])
    return Season(
        number=int(number), frame=group, weeks=weeks, scores=scores,
        history=history, genres=season_genres(group, weeks, mapping),
        active=active, eliminations=eliminations, podium=np.array(podium),
        pi=baseline_popularity(group), excluded_eliminations=excluded,
    )


def load_seasons(path=DATA, genres=None):
    frame = pd.read_csv(path)
    if frame.duplicated(["season", "celebrity_name"]).any():
        raise ValueError("Duplicate season/celebrity key")
    weeks = find_week_numbers(frame.columns)
    seasons = []
    for number, group in frame.groupby("season", sort=True):
        seasons.append(make_season(number, group, weeks, genres))
    return seasons


def canonical_name(season_number, name):
    return ALIASES.get((season_number, name), name)


def active_names(season, indices, normalize_names=False):
    names = []
    for index in indices:
        name = season.frame.iloc[index].celebrity_name
        if normalize_names:
            name = canonical_name(season.number, name)
        names.append(name)
    return names


def aligned_event(season, raw_season, time_index, feature_indices):
    raw_indices = np.flatnonzero(raw_season.active[time_index])
    names = active_names(season, feature_indices)
    raw_names = active_names(raw_season, raw_indices, normalize_names=True)
    assert set(names) == set(raw_names)

    raw_eliminated_names = set()
    for index in raw_season.eliminations.get(time_index, []):
        name = raw_season.frame.iloc[index].celebrity_name
        raw_eliminated_names.add(canonical_name(season.number, name))
    eliminated = []
    name_positions = {}
    for local_index, name in enumerate(names):
        name_positions[name] = local_index
        if name in raw_eliminated_names:
            eliminated.append(local_index)

    final_order = []
    if time_index == len(season.weeks) - 1:
        has_withdrawal = False
        for index in raw_indices:
            if "Withdrew" in str(raw_season.frame.iloc[index].results):
                has_withdrawal = True
                break
        if not has_withdrawal:
            ordered_indices = sorted(
                raw_indices, key=lambda index: raw_season.frame.iloc[index].placement
            )
            for index in ordered_indices:
                name = raw_season.frame.iloc[index].celebrity_name
                name = canonical_name(season.number, name)
                final_order.append(name_positions[name])
        eliminated = []
    return SimpleNamespace(
        eliminated=tuple(eliminated), final_order=tuple(final_order),
        rank_rule=season.number <= 2 or season.number >= 28,
    )


def cases_from_data():
    feature_seasons = load_seasons(ROOT / "data/features.csv", GENRES)
    raw_seasons = {}
    for season in load_seasons(ROOT / "data/original.csv"):
        raw_seasons[season.number] = season
    cases = []
    for season in feature_seasons:
        raw_season = raw_seasons[season.number]
        events = []
        active = []
        for time_index in range(len(season.weeks)):
            indices = np.flatnonzero(season.active[time_index])
            events.append(aligned_event(season, raw_season, time_index, indices))
            active.append(indices)
        cases.append(SimpleNamespace(season=season, events=events, active=active))
    return cases


# 三、特征处理：赛季、周、选手分别处理，不把三层循环写在一起。
def initial_history(person_count):
    return SimpleNamespace(
        low=np.zeros(person_count), streak=np.zeros(person_count),
        burden=np.zeros(person_count), ema=np.zeros(person_count),
        pct_sum=np.zeros(person_count), previous_pct=np.zeros(person_count),
    )


def historical_mean(history, key):
    if key in history:
        return np.mean(history[key])
    return 0.5


def person_feature_row(season, event, context, history, local_index, person_index,
                       pro_history, person_history):
    person = season.frame.iloc[person_index]
    partner = str(person.ballroom_partner)
    time_index = context.time_index
    past = season.scores[:time_index, person_index]
    age = float(person.celebrity_age_during_season)

    elimination_label = np.nan
    if event.eliminated and not event.final_order:
        elimination_label = float(person_index in season.eliminations.get(time_index, []))
    final_target = np.nan
    if local_index in context.final_ranks:
        actual_rank = context.final_ranks[local_index]
        final_target = (context.person_count - actual_rank) / max(context.person_count - 1, 1)

    previous_score = 0.0
    past_mean = 0.0
    past_sd = 0.0
    trend = 0.0
    past_mean_percentile = 0.0
    if time_index > 0:
        previous_score = past[-1]
        past_mean = past.mean()
        past_sd = past.std()
        trend = context.judges[local_index] - past[-1]
        past_mean_percentile = history.pct_sum[person_index] / time_index

    return {
        "Season": season.number,
        "Week": int(season.weeks[time_index]),
        "Celebrity_Name": person.celebrity_name,
        "Global_Index": int(person_index),
        "Time_Index": time_index,
        "Is_Final": time_index == len(season.weeks) - 1,
        "Elimination_Label": elimination_label,
        "Final_Target": final_target,
        "Industry": str(person.celebrity_industry),
        "Partner": partner,
        "Country": str(person["celebrity_homecountry/region"]),
        "Age": age,
        "Age_Squared": (age / 50) ** 2,
        "Pi": season.pi[person_index],
        "Score": context.judges[local_index],
        "Score_Share": context.judges[local_index] / context.judges.sum(),
        "Judge_Percentile": context.percentiles[local_index],
        "Judge_Z": (context.judges[local_index] - context.mean) / max(context.deviation, 0.03),
        "Gap_From_Lowest": context.judges[local_index] - context.judges.min(),
        "Gap_From_Best": context.judges.max() - context.judges[local_index],
        "Participants": context.person_count,
        "Week_Number": int(season.weeks[time_index]),
        "Rank_Rule": int(event.rank_rule),
        "Modern_Rank": int(season.number >= 28),
        "Previous_Score": previous_score,
        "Past_Mean": past_mean,
        "Past_SD": past_sd,
        "EMA": history.ema[person_index],
        "Trend": trend,
        "Previous_Judge_Percentile": history.previous_pct[person_index],
        "Past_Mean_Judge_Percentile": past_mean_percentile,
        "Past_Bottom2": history.low[person_index],
        "Bottom2_Streak": history.streak[person_index],
        "Bottom2_Rate": history.low[person_index] / max(time_index, 1),
        "Past_Judge_Hazard": history.burden[person_index],
        "Prior_Pro_Performance": historical_mean(pro_history, partner),
        "Prior_Pro_Seasons": len(pro_history.get(partner, [])),
        "Prior_Celebrity_Performance": historical_mean(person_history, person.celebrity_name),
        "Prior_Celebrity_Seasons": len(person_history.get(person.celebrity_name, [])),
        "Dance_A": season.genres[time_index, person_index, 0],
        "Dance_B": season.genres[time_index, person_index, 1],
        "Dance_C": season.genres[time_index, person_index, 2],
    }


def week_feature_rows(season, event, indices, time_index, history, pro_history, person_history):
    judges = season.scores[time_index, indices]
    ranks = rankdata(-judges, method="average")
    percentiles = 1 - (ranks - 1) / max(len(indices) - 1, 1)
    if time_index > 0:
        history.ema = 0.7 * history.ema + 0.3 * season.scores[time_index - 1]
    final_ranks = {}
    for position, local_index in enumerate(event.final_order):
        final_ranks[local_index] = position + 1
    context = SimpleNamespace(
        time_index=time_index, judges=judges, percentiles=percentiles,
        mean=judges.mean(), deviation=judges.std(),
        person_count=len(indices), final_ranks=final_ranks,
    )
    rows = []
    for local_index, person_index in enumerate(indices):
        rows.append(person_feature_row(
            season, event, context, history, local_index, person_index,
            pro_history, person_history,
        ))
    # 先输出当周特征，再更新给下一周使用的历史。
    bottom = ranks >= max(1, len(indices) - 1)
    history.low[indices] += bottom
    history.streak[indices] = np.where(bottom, history.streak[indices] + 1, 0)
    hazard = np.exp(-3 * percentiles)
    hazard /= hazard.sum()
    history.burden[indices] += hazard
    history.pct_sum[indices] += percentiles
    history.previous_pct[indices] = percentiles
    return rows


def season_feature_rows(case, pro_history, person_history):
    season = case.season
    history = initial_history(len(season.frame))
    rows = []
    for time_index, indices in enumerate(case.active):
        event = case.events[time_index]
        rows.extend(week_feature_rows(
            season, event, indices, time_index, history, pro_history, person_history,
        ))
    return rows


def update_completed_season_history(season, pro_history, person_history):
    person_count = len(season.frame)
    for _, person in season.frame.iterrows():
        placement = float(person.placement)
        if np.isfinite(placement):
            value = (person_count - placement) / max(person_count - 1, 1)
            pro_history.setdefault(str(person.ballroom_partner), []).append(value)
            person_history.setdefault(person.celebrity_name, []).append(value)


def feature_table(cases):
    rows = []
    pro_history = {}
    person_history = {}
    ordered_cases = sorted(cases, key=lambda case: case.season.number)
    for case in ordered_cases:
        rows.extend(season_feature_rows(case, pro_history, person_history))
        update_completed_season_history(case.season, pro_history, person_history)
    return pd.DataFrame(rows)


def load_features():
    cases = cases_from_data()
    table = feature_table(cases)
    return cases, table


# 四、训练预测器，构造效用信号
def numeric_columns(table):
    excluded = {
        "Season", "Week", "Celebrity_Name", "Global_Index", "Time_Index",
        "Elimination_Label", "Final_Target", "Industry", "Partner", "Country",
    }
    columns = []
    for column in table.columns:
        if column not in excluded:
            columns.append(column)
    return columns


def fit_heads(table):
    numeric_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    preprocessor = ColumnTransformer([
        ("numeric", numeric_steps, numeric_columns(table)),
        ("category", category_encoder, ["Industry", "Partner", "Country"]),
    ])
    #数值列 → 缺失填补＋标准化
    #类别列 → 独热编码
    forest = RandomForestClassifier(
        n_estimators=240, max_depth=5, min_samples_leaf=12,
        class_weight="balanced", random_state=9101, n_jobs=1,
    )#创建随机森林
    risk = Pipeline([("prep", clone(preprocessor)), ("model", forest)])
    final = Pipeline([("prep", clone(preprocessor)), ("model", Ridge(alpha=20.0))])
    train = table[table["Season"] <= 24]
    risk_rows = train[train["Elimination_Label"].notna()]
    event_sizes = risk_rows.groupby(["Season", "Week"])["Celebrity_Name"].transform("size")
    #计算每条记录所属事件的人数
    sample_weights = 1 / event_sizes.to_numpy()
    risk.fit(
        risk_rows, risk_rows["Elimination_Label"].astype(int),
        model__sample_weight=sample_weights,
    )#拟合随机森林
    final_rows = train[train["Final_Target"].notna()]
    final.fit(final_rows, final_rows["Final_Target"])#拟合岭回归
    return risk, final
    #返回两个训练好的完整流程

def packs(table, heads):
    risk_model, final_model = heads
    risk_probabilities = risk_model.predict_proba(table)[:, 1] #[未淘汰类概率, 淘汰类概率]
    final_predictions = final_model.predict(table) #决赛保证数值
    is_final = table["Is_Final"].to_numpy(float)
    clipped_risks = np.clip(risk_probabilities, 0.002, 0.998) #截断到[0.002,0.998]
    risk_signal = -logit(clipped_risks) * (1 - is_final)
    #计算普通周的风险信号,风险越低，信号越高
    final_signal = np.clip(final_predictions, -1, 2) * is_final
    #计算决赛的Ridge信号,把Ridge预测限制在−1到2之间
    final_judge_signal = is_final * table["Score"]
    signals = np.column_stack([
        risk_signal, final_signal, table["Score"], table["EMA"], table["Pi"],
        table["Trend"], table["Bottom2_Rate"], table["Dance_A"], table["Dance_B"],
        final_judge_signal,
    ])
    packed = {}
    for season_number, group in table.groupby("Season", sort=True):
        time_indices = group["Time_Index"].to_numpy(int)
        person_indices = group["Global_Index"].to_numpy(int)
        week_count = time_indices.max() + 1
        person_count = person_indices.max() + 1
        features = np.zeros((week_count, person_count, 10))
        active = np.zeros((week_count, person_count), bool)
        features[time_indices, person_indices] = signals[group.index.to_numpy()]
        active[time_indices, person_indices] = True
        packed[int(season_number)] = (features, active)
    return packed


def point_shares(pack, genes):
    features, active = pack
    # 对每人每周的10个信号逐项乘系数再求和：(周,人,10) → (周,人)。
    utilities = np.einsum("tnf,f->tn", features, genes)
    utilities = np.where(active, utilities, -np.inf)
    #排除不在赛的选手
    centered_utilities = utilities - utilities.max(1, keepdims=True)
    #防止指数计算溢出
    shares = np.exp(centered_utilities)
    shares /= shares.sum(1, keepdims=True)
    return shares


def predictions(table, packed, genes):
    rows = []
    for season_number, group in table.groupby("Season", sort=True):
        shares = point_shares(packed[int(season_number)], genes)
        for row in group.itertuples():
            time_index = int(row.Time_Index)
            person_index = int(row.Global_Index)
            rows.append({
                "Season": int(season_number), "Week": int(row.Week),
                "Celebrity": row.Celebrity_Name,
                "Share": shares[time_index, person_index],
            })
    return pd.DataFrame(rows)


# 五、计分：合并份额、计算排名、统计命中，分别实现。
@njit(cache=False)
def pooled_fan_shares(p, draw, indices, times, weights, person_count):
    fans = np.zeros(person_count)
    total = 0.0
    for i in range(person_count):
        person = indices[i]
        first_part = weights[0] * p[draw, times[0], person]
        second_part = weights[1] * p[draw, times[1], person]
        fans[i] = first_part + second_part
        total += fans[i]
    if weights[1] != 0.0:
        fans /= total
    return fans


@njit(cache=False)
def fan_rank(fans, person_index):
    rank = 1.0
    for other in range(len(fans)):
        if fans[other] > fans[person_index]:
            rank += 1.0
        elif other != person_index and fans[other] == fans[person_index]:
            rank += 0.5
    return rank


@njit(cache=False)
def combined_costs(fans, judges, rank_rule):
    costs = np.zeros(len(fans))
    for i in range(len(fans)):
        if rank_rule:
            costs[i] = judges[i] + fan_rank(fans, i)
        else:
            costs[i] = -(judges[i] + fans[i])
    return costs


@njit(cache=False)
def predicted_position(person_index, costs, fans, indices):
    position = 0
    for other in range(len(fans)):
        lower_cost = costs[other] < costs[person_index]
        same_cost = costs[other] == costs[person_index]
        higher_fan_share = fans[other] > fans[person_index]
        same_fan_share = fans[other] == fans[person_index]
        lower_original_index = indices[other] < indices[person_index]
        wins_tie = higher_fan_share or (same_fan_share and lower_original_index)
        if lower_cost or (same_cost and wins_tie):
            position += 1
    return position


@njit(cache=False)
def accumulate_hits(accumulator, costs, fans, indices, gold, count, is_final):
    person_count = len(fans)
    for actual_position in range(count):
        person_index = gold[actual_position]
        position = predicted_position(person_index, costs, fans, indices)
        if is_final:
            if position == actual_position:
                accumulator += (3 - actual_position) / 6.0
        elif position >= person_count - count:
            accumulator += 1.0 / count
    return accumulator


@njit(cache=False)
def event_average_score(p, rank_rule, indices, times, weights, judges, gold,
                        person_count, count, is_final):
    accumulator = 0.0
    for draw in range(p.shape[0]):
        fans = pooled_fan_shares(p, draw, indices, times, weights, person_count)
        costs = combined_costs(fans, judges, rank_rule)
        accumulator = accumulate_hits(
            accumulator, costs, fans, indices, gold, count, is_final
        )
    return accumulator / p.shape[0]


@njit(cache=False)
def score_draws(p, rank, indexes, times, weights, judges, gold, sizes, counts, final):
    total = 0.0
    for event in range(len(sizes)):
        total += event_average_score(
            p, rank, indexes[event], times[event], weights[event], judges[event],
            gold[event], sizes[event], counts[event], final[event],
        )
    return total


def simulated_shares(shares, active, draws, seed, season_number):
    rng = np.random.default_rng(np.random.SeedSequence([seed, season_number]))
    personal_noise = rng.normal(size=(draws, shares.shape[1]))
    personal_noise -= personal_noise.mean(1, keepdims=True)
    utilities = np.log(np.maximum(shares, 1e-7))[None]
    utilities = utilities + 0.007632410736170159 * personal_noise[:, None, :]
    utilities = np.where(active[None], utilities, -np.inf)
    simulated = np.exp(utilities - utilities.max(2, keepdims=True))
    simulated /= simulated.sum(2, keepdims=True)
    weekly_noise = rng.normal(size=simulated.shape)
    simulated = np.maximum(0, simulated * (1 + 0.02212793288299697 * weekly_noise))
    simulated /= simulated.sum(2, keepdims=True)
    return simulated


def event_layout_for_season(layouts, season_number):
    fields = ["indexes", "times", "weights", "judges", "gold", "sizes", "counts", "final"]
    event_layout = []
    for field in fields:
        event_layout.append(layouts[str(season_number) + "_" + field])
    return event_layout


def score(genes, packed, draws=2000, seeds=(6501, 6502, 6503), deterministic=False):
    layouts = np.load(ROOT / "data/score_layouts.npz")
    total_score = 0.0
    event_count = 0
    used_seeds = seeds
    if deterministic:
        used_seeds = seeds[:1]
    for seed in used_seeds:
        for season_number in range(30, 35):
            shares = point_shares(packed[season_number], genes)
            active = packed[season_number][1]
            if deterministic: #deterministic=True表示直接使用固定份额，不加噪声
                samples = shares[None] #在最前面增加一个维度
            else:
                samples = simulated_shares(shares, active, draws, seed, season_number)
                #samples：(2000, 周数, 选手数)
                #份额
            event_layout = event_layout_for_season(layouts, season_number)
            total_score += score_draws(samples, True, *event_layout)
            #对照真实赛果计分，把这一季的事件得分加进`total_score`
            event_count += len(event_layout[-1])
    return total_score / event_count


# 六、命令入口
def search_coefficients(genes, packed, generations):
    bounds = np.array([
        (0, 4), (0, 8), (-8, 8), (-8, 8), (-6, 6),
        (-6, 6), (0, 8), (-1, 1), (-1, 1), (-8, 8),
    ])
    rng = np.random.default_rng(20261121)
    initial = rng.uniform(bounds[:, 0], bounds[:, 1], (96, 10))
    initial[0] = genes
    widths = bounds[:, 1] - bounds[:, 0]

    def objective(candidate):
        accuracy = score(candidate, packed, deterministic=True)
        penalty = 1e-6 * np.mean((candidate / widths) ** 2)
        return -accuracy + penalty
        #优先提高赛果综合得分，同时对过大的效用系数施加微小惩罚。
    # 只搜索已选RF配置的确定性得分，不重跑完整候选模型筛选。
    result = differential_evolution(
        objective, bounds, init=initial, maxiter=generations,
        seed=20261121, polish=False, tol=0, atol=0,
        mutation=(0.35, 1.0), recombination=0.85,
    )
    output = ROOT / "results/new_search_coefficients.json"
    output.write_text(json.dumps(result.x.tolist()))
    print(result.x)


def main():
    parser = argparse.ArgumentParser(
        description="Current RF+Ridge+Softmax method; fixed winner only"
    )
    parser.add_argument(
        "command", choices=["predict", "evaluate", "train", "search"],
        nargs="?", default="predict",
    )
    parser.add_argument("--generations", type=int, default=140)
    args = parser.parse_args()
    _, table = load_features()
    payload = joblib.load(ROOT / "data/model.joblib")
    coefficient_text = (ROOT / "data/coefficients.json").read_text()
    coefficient_data = json.loads(coefficient_text)
    genes = np.array(coefficient_data["genes"])

    if args.command == "train":
        payload["heads"] = fit_heads(table)
        joblib.dump(payload, ROOT / "data/model_retrained.joblib")
        print("Saved model_retrained.joblib; frozen original model was not replaced.")
        return

    packed = packs(table, payload["heads"])
    (ROOT / "results").mkdir(exist_ok=True)
    if args.command == "search":
        search_coefficients(genes, packed, args.generations)
        return
    prediction_table = predictions(table, packed, genes)
    prediction_table.to_csv(ROOT / "results/q1_shares.csv", index=False)
    if args.command == "evaluate":
        report = {
            "Test30_34_Deterministic": score(genes, packed, deterministic=True),
            "Test30_34_MonteCarlo": score(genes, packed),
        }
        (ROOT / "results/q1_recheck.json").write_text(json.dumps(report, indent=2))
        print(report)
    else:
        print("Saved results/q1_shares.csv")


if __name__ == "__main__":
    main()
