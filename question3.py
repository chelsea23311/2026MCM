"""第三问：用三个线性混合效应回归分析特征与结果的关系。

Judges：真实评委评分；Fans_RF：第一问生成的观众份额；Finish：真实最终名次。
默认复用已保存的 400 次赛季重采样系数；--bootstrap 可重新计算。
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar


ROOT = Path(__file__).resolve().parent
OUTCOMES = ["Judges", "Fans_RF", "Finish"]
TRAITS = [
    "Age10",
    "Industry_Athlete",
    "Industry_Singer",
    "Industry_TV_Social",
    "Industry_Model",
    "Industry_Comedian",
    "Industry_Other",
    "Region_California",
    "Region_New_York",
    "Region_Texas",
    "Region_Florida",
    "Region_International",
]
CONTROLS = ["Week10", "LogN", "RankRule", "Final"]


class NestedREML:
    """用 REML 估计固定系数、舞伴方差和选手赛季方差。

    同一选手赛季的多周记录共享一个随机截距；同一舞伴也共享随机截距。
    s、p 分别保存每行对应的选手赛季编号、舞伴编号。
    """

    def __init__(self, x, y, subject, partner, names=None):
        self.x = np.asarray(x, float)
        self.y = np.asarray(y, float)
        self.s, subject_labels = pd.factorize(np.asarray(subject))
        self.p, partner_labels = pd.factorize(np.asarray(partner))
        self.ns = len(subject_labels)
        self.np = len(partner_labels)
        self.n, self.k = self.x.shape

        if self.n <= self.k:
            raise ValueError("Insufficient residual degrees of freedom")

        self.count = np.bincount(self.s).astype(float)
        self.parent = np.full(self.ns, -1, int)
        for row in range(self.n):
            subject_id = self.s[row]
            partner_id = self.p[row]
            previous_partner = self.parent[subject_id]
            if previous_partner not in [-1, partner_id]:
                raise ValueError("Subject assigned to multiple partners")
            self.parent[subject_id] = partner_id

        if names is not None:
            self.names = list(names)
        else:
            self.names = []
            for column in range(self.k):
                self.names.append("b" + str(column))

    @staticmethod
    def group_sum(b, group, size):
        """按组累加；向量逐组求和，矩阵每一列分别逐组求和。"""
        if b.ndim == 1:
            return np.bincount(group, weights=b, minlength=size)

        columns = []
        for column in range(b.shape[1]):
            totals = np.bincount(group, weights=b[:, column], minlength=size)
            columns.append(totals)
        return np.column_stack(columns)

    def components(self, log_lambda):
        """构造 R 的逆乘法；实际协方差为 V = scale * R。

        两个 lambda 分别是舞伴方差、选手赛季方差相对于残差方差的比值。
        solve(b) 计算 R^{-1}b，利用分组结构避免显式构建大型协方差矩阵。
        """
        partner, subject = np.exp(log_lambda)
        c = 1 / (1 + self.count * subject)
        h = np.bincount(self.parent, weights=self.count * c, minlength=self.np)
        factor = partner / (1 + partner * h)

        def solve(b):
            subject_totals = self.group_sum(b, self.s, self.ns)
            weights = (subject * c)[self.s]
            if b.ndim == 1:
                adjusted = b - weights * subject_totals[self.s]
            else:
                adjusted = b - weights[:, None] * subject_totals[self.s]

            partner_totals = self.group_sum(adjusted, self.p, self.np)
            weights = c[self.s] * factor[self.p]
            if b.ndim == 1:
                return adjusted - weights * partner_totals[self.p]
            return adjusted - weights[:, None] * partner_totals[self.p]

        return partner, subject, c, h, factor, solve

    def objective(self, log_lambda, gradient=True):
        """计算 REML 负对数似然及其梯度，供优化器最小化。"""
        partner, subject, c, h, factor, solve = self.components(log_lambda)
        rx = solve(self.x)
        ry = solve(self.y)
        info = self.x.T @ rx
        sign, logdet_x = np.linalg.slogdet(info)
        if sign <= 0:
            return 1e30, np.zeros(2)

        # 给定协方差结构，按广义最小二乘公式求固定系数 beta。
        beta = np.linalg.solve(info, self.x.T @ ry)
        residual = self.y - self.x @ beta
        adjusted_residual = solve(residual)
        rss = float(residual @ adjusted_residual)
        degrees_of_freedom = self.n - self.k
        scale = max(rss / degrees_of_freedom, 1e-15)

        logdet_r = np.log1p(self.count * subject).sum()
        logdet_r += np.log1p(partner * h).sum()
        nll = 0.5 * (
            degrees_of_freedom * (np.log(2 * np.pi) + 1 + np.log(scale))
            + logdet_r
            + logdet_x
        )
        if not gradient:
            return nll, beta, scale, info

        inverse_info = np.linalg.inv(info)
        trace_partner = np.sum(h / (1 + partner * h))
        trace_subject = np.sum(
            self.count * c - factor[self.parent] * (self.count * c) ** 2
        )
        groups = [
            (self.p, self.np, trace_partner),
            (self.s, self.ns, trace_subject),
        ]
        derivatives = []
        for group, size, trace in groups:
            grouped_x = self.group_sum(rx, group, size)
            grouped_residual = self.group_sum(adjusted_residual, group, size)
            correction = float(np.trace(inverse_info @ (grouped_x.T @ grouped_x)))
            residual_term = float(grouped_residual @ grouped_residual) / scale
            derivatives.append(0.5 * (trace - correction - residual_term))

        return float(nll), np.asarray(derivatives) * np.exp(log_lambda)

    def fit(self):
        """从三个起点优化方差比，选负对数似然最小的有效结果。"""
        starts = [np.log([0.05, 0.5]), np.log([0.01, 0.1]), np.log([0.2, 1.0])]
        fits = []
        for start in starts:
            result = minimize(
                self.objective,
                start,
                jac=True,
                method="L-BFGS-B",
                bounds=[(-22, 8)] * 2,
                options={"maxiter": 100, "ftol": 1e-11, "gtol": 1e-6},
            )
            if np.isfinite(result.fun):
                fits.append(result)

        if not fits:
            raise ValueError("No finite REML optimum")

        best = min(fits, key=lambda fit: fit.fun)
        nll, beta, scale, info = self.objective(best.x, gradient=False)
        variances = np.exp(best.x) * scale
        covariance = np.linalg.inv(info) * scale
        return SimpleNamespace(
            fe_params=pd.Series(beta, index=self.names),
            scale=scale,
            vcomp=variances,
            llf=-nll,
            converged=bool(best.success),
            params=best.x.copy(),
            cov_fixed=covariance,
            gradient=np.asarray(best.jac),
            iterations=int(best.nit),
        )


def choose_encoding(frame, outcome):
    """选择可识别的解释变量，避免零列或线性相关列导致矩阵不可逆。"""
    candidates = list(TRAITS)
    if outcome != "Finish":
        candidates += CONTROLS

    fixed = []
    x = np.ones((len(frame), 1))
    rank = 1
    for name in candidates:
        trial = np.c_[x, frame[name].to_numpy(float)]
        new_rank = np.linalg.matrix_rank(trial)
        if new_rank > rank:
            fixed.append(name)
            x = trial
            rank = new_rank

    seasons = []
    if outcome == "Finish":
        for season in sorted(frame.Season.unique()):
            seasons.append(int(season))
    return {"fixed": fixed, "seasons": seasons}


def design(frame, outcome, encoding=None):
    """把解释变量整理为设计矩阵 X，每一行对应一条观测。"""
    if encoding is None:
        encoding = choose_encoding(frame, outcome)
    #筛掉全零列或与已有列线性相关的列
    x = pd.DataFrame({"Intercept": np.ones(len(frame))}, index=frame.index)
    #创建全是 1 的截距列
    for name in encoding["fixed"]:
        x[name] = frame[name].to_numpy(float)

    # 最终名次回归加入赛季固定效应，采用和为零的编码。
    levels = encoding["seasons"]
    for season in levels[:-1]:
        current_season = frame.Season.eq(season).astype(float)
        reference_season = frame.Season.eq(levels[-1]).astype(float)
        x["Season_" + str(season)] = current_season - reference_season

    return x.to_numpy(float), list(x.columns), encoding


def fit_finish(model, names):
    """名次表每位选手赛季只有一行，因此只估计舞伴随机效应方差。"""
    def objective(log_partner_ratio):
        # -40 使选手赛季方差比接近 0，保留原程序的数值处理方式。
        parameters = np.array([log_partner_ratio, -40.0])
        return model.objective(parameters, gradient=False)[0]

    optimum = minimize_scalar(
        objective,
        bounds=(-22.0, 8.0),
        method="bounded",
        options={"xatol": 1e-8},
    )
    candidates = [float(optimum.x), -22.0, 8.0]
    log_partner_ratio = min(candidates, key=objective)
    parameters = np.array([log_partner_ratio, -40.0])
    nll, beta, scale, info = model.objective(parameters, gradient=False)
    return SimpleNamespace(
        fe_params=pd.Series(beta, index=names),
        scale=scale,
        vcomp=np.array([np.exp(log_partner_ratio) * scale, 0.0]),
        llf=-nll,
        converged=bool(optimum.success),
        params=parameters,
        cov_fixed=np.linalg.inv(info) * scale,
        gradient=np.zeros(2),
    )


def fit_one(frame, outcome, target=None):
    """拟合一个响应变量，同时计算每位舞伴的随机效应估计。"""
    if target is None:
        y = frame[outcome].to_numpy(float)
    else:
        y = np.asarray(target, float)
    x, names, encoding = design(frame, outcome)

    if outcome == "Finish":
        subject = np.arange(len(frame))
    else:
        subject = frame.Subject
    model = NestedREML(x, y, subject, frame.Partner, names)

    if outcome == "Finish":
        result = fit_finish(model, names)
    else:
        result = model.fit()

    if not result.converged:
        if np.max(np.abs(result.gradient)) > 1e-4:
            raise ValueError("REML optimization did not converge")

    partner_ratio, _, _, _, _, solve = model.components(result.params)
    residual = y - x @ result.fe_params.to_numpy()
    partner_totals = model.group_sum(solve(residual), model.p, model.np)
    partner_effects = partner_totals * partner_ratio
    labels = pd.unique(frame.Partner)
    result.partner = dict(zip(labels, partner_effects))
    result.model = model
    result.encoding = encoding
    result.solve = solve
    return result


def trait_groups():
    industry = []
    geography = []
    for name in TRAITS:
        if name.startswith("Industry_"):
            industry.append(name)
        if name.startswith("Region_"):
            geography.append(name)
    return [("Age", ["Age10"]), ("Industry", industry), ("Geography", geography)]


def reduced_design(model, columns):
    """删除指定特征组，其余解释变量保留原顺序。"""
    drop = []
    for name in columns:
        if name in model.names:
            drop.append(model.names.index(name))

    keep = []
    for column in range(model.x.shape[1]):
        if column not in drop:
            keep.append(column)
    return model.x[:, keep], len(drop)


def fixed_importance(result):
    """固定协方差结构，用删掉特征组后的残差变化衡量条件重要性。"""
    x = result.model.x
    y = result.model.y
    solve = result.solve
    full_residual = y - x @ result.fe_params.to_numpy()
    full_rss = float(full_residual @ solve(full_residual))

    rows = []
    for group, columns in trait_groups():
        reduced_x, degrees = reduced_design(result.model, columns)
        beta = np.linalg.solve(
            reduced_x.T @ solve(reduced_x), reduced_x.T @ solve(y)
        )
        residual = y - reduced_x @ beta
        reduced_rss = float(residual @ solve(residual))
        rows.append({
            "Feature_Group": group,
            "Conditional_Partial_R2": max(0.0, 1 - full_rss / reduced_rss),
            "Degrees": degrees,
        })
    return rows


def partner_conditional(result):
    """计算舞伴效应的线性预测矩阵及条件预测误差协方差。

    包含固定系数的不确定性；方差参数保持在拟合值，不传播其估计误差。
    """
    model = result.model
    x = model.x
    solve = result.solve
    partner_ratio = float(np.exp(result.params[0]))
    z = np.eye(model.np)[model.p]
    rz = solve(z)
    rx = solve(x)
    info = x.T @ rx
    cross = z.T @ rx

    prediction_matrix = partner_ratio * (
        rz.T - cross @ np.linalg.solve(info, rx.T)
    )
    covariance = result.scale * (
        partner_ratio * np.eye(model.np)
        - partner_ratio ** 2 * (z.T @ rz)
        + partner_ratio ** 2 * cross @ np.linalg.solve(info, cross.T)
    )
    return prediction_matrix, (covariance + covariance.T) / 2


def season_sample(frame, sampled):
    """整季有放回抽样，保留同一季内部各条记录之间的联系。"""
    parts = []
    for copy, season in enumerate(sampled):
        block = frame[frame.Season.eq(season)].copy()
        # 同一季被抽中多次时，每份副本需要独立的选手赛季编号。
        block["Subject"] = str(copy) + ":" + block.Subject
        block["Season"] = copy
        parts.append(block)
    return pd.concat(parts, ignore_index=True)


def bootstrap_coefficients(frame, outcome):
    """每次抽取整季数据重新拟合，收集 400 组特征系数。"""
    rows = []
    years = sorted(frame.Season.unique())
    for repetition in range(400):
        rng = np.random.default_rng(225001 + repetition)
        sampled = rng.choice(years, len(years), replace=True)
        resampled_frame = season_sample(frame, sampled)
        result = fit_one(resampled_frame, outcome)
        coefficients = result.fe_params.reindex(TRAITS).to_numpy()
        rows.append(coefficients)
        if (repetition + 1) % 50 == 0:
            print(outcome, "bootstrap", repetition + 1, flush=True)
    return np.array(rows)


def max_t_intervals(boot, point):
    """由重采样系数计算同一特征组的 95% 同时置信区间。"""
    names = []
    for name in point.index:
        if name in boot:
            names.append(name)
    complete = boot[names].dropna()
    if len(complete) < 350:
        raise ValueError("Insufficient complete paired feature resamples")

    standard_errors = complete.std(ddof=1)
    if (standard_errors < 1e-12).any():
        raise ValueError("Degenerate bootstrap coefficient")
    centered = (complete - complete.mean()) / standard_errors
    critical = float(np.quantile(np.abs(centered).max(axis=1), 0.95))
    margin = critical * standard_errors.to_numpy()
    return pd.DataFrame({
        "Feature": names,
        "Simultaneous_Lower": point[names].to_numpy() - margin,
        "Simultaneous_Upper": point[names].to_numpy() + margin,
        "Family_Critical": critical,
        "Complete_Replicates": len(complete),
    })


def centered_log_shares(values):
    """同一事件内：每人份额取对数，再减去该事件的对数份额均值。"""
    # 保留原计算顺序，便于与已保存的重采样结果精确对照。
    return np.log(values) - np.log(values).mean()


def prepare():
    """读取第一问份额，与第三问事件对齐，生成观众回归的响应变量。"""
    frame = pd.read_csv(ROOT / "data/q3_events.csv")
    weekly = pd.read_csv(ROOT / "results/q1_shares.csv")
    windows = {
        (32, 11): (10, 11),
        (33, 9): (8, 9),
        (33, 2): (1, 2),
        (34, 2): (1, 2),
    }
    frame["RF_Share"] = np.nan
    for (season, week), event in frame.groupby(["Season", "Week"]):
        # 四个跨周事件合并指定周份额，其余事件使用当周份额。
        event_key = (int(season), int(week))
        source_weeks = windows.get(event_key, [int(week)])
        same_season = weekly.Season.eq(season)
        selected_weeks = weekly.Week.isin(source_weeks)
        source = weekly[same_season & selected_weeks]

        pooled = source.groupby("Celebrity").Share.sum().loc[event.Celebrity]
        pooled /= pooled.sum()
        frame.loc[event.index, "RF_Share"] = pooled.to_numpy()

    frame["RF_CLR"] = frame.groupby("Event").RF_Share.transform(centered_log_shares)
    response_scale = np.sqrt(np.mean(frame.RF_CLR ** 2))
    frame["Fans_RF"] = frame.RF_CLR / response_scale
    return frame


def coefficient_rows(point, draws):
    """汇总特征系数、逐项区间和同时区间，供回归表和差异表共用。"""
    band = max_t_intervals(draws, point).set_index("Feature")
    rows = []
    for name in TRAITS:
        rows.append({
            "Feature": name,
            "Beta": float(point[name]),
            "Lower": draws[name].quantile(0.025),
            "Upper": draws[name].quantile(0.975),
            "Simultaneous_Lower": band.loc[name, "Simultaneous_Lower"],
            "Simultaneous_Upper": band.loc[name, "Simultaneous_Upper"],
        })
    return rows


def partner_rows(result, frame, outcome):
    """汇总各舞伴效应及条件区间，并统计样本覆盖范围。"""
    _, covariance = partner_conditional(result)
    rows = []
    for index, (name, beta) in enumerate(result.partner.items()):
        standard_error = np.sqrt(max(covariance[index, index], 0))
        partner_frame = frame[frame.Partner.eq(name)]
        rows.append({
            "Outcome": outcome,
            "Partner": name,
            "Association": beta,
            "Lower": beta - 1.96 * standard_error,
            "Upper": beta + 1.96 * standard_error,
            "Subjects": partner_frame.Subject.nunique(),
            "Seasons": partner_frame.Season.nunique(),
        })
    return rows


def outcome_rows(rows, outcome):
    """给结果行添加响应变量名称。"""
    labeled = []
    for row in rows:
        labeled.append({"Outcome": outcome, **row})
    return labeled


def difference_rows(points, draws):
    """对应的重采样结果相减，比较评委与观众的特征系数。"""
    difference = draws["Judges"] - draws["Fans_RF"]
    point = points["Judges"] - points["Fans_RF"]
    rows = coefficient_rows(point, difference)
    for row in rows:
        # 维持原差异表的列名和列顺序。
        beta = row.pop("Beta")
        row["Judge_minus_Fan"] = beta
    columns = [
        "Feature", "Judge_minus_Fan", "Lower", "Upper",
        "Simultaneous_Lower", "Simultaneous_Upper",
    ]
    return pd.DataFrame(rows, columns=columns)


def main():
    parser = argparse.ArgumentParser(
        description="Q3: three linear mixed regressions; RF-generated fan shares"
    )
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Recompute all 400 season-block resamples, conditional on fixed shares",
    )
    args = parser.parse_args()
    frame = prepare()
    overall = pd.read_csv(ROOT / "data/q3_overall.csv")

    estimates = []
    partners = []
    importance = []
    points = {}
    draws = {}
    with np.load(ROOT / "data/q3_bootstrap.npz") as saved_bootstrap:
        for outcome in OUTCOMES:
            if outcome == "Finish":
                source = overall
            else:
                source = frame

            result = fit_one(source, outcome)
            point = result.fe_params[TRAITS]
            points[outcome] = point

            if args.bootstrap:
                boot = bootstrap_coefficients(source, outcome)
            else:
                boot = saved_bootstrap[outcome]
            outcome_draws = pd.DataFrame(boot, columns=TRAITS)
            draws[outcome] = outcome_draws

            estimates.extend(outcome_rows(coefficient_rows(point, outcome_draws), outcome))
            partners.extend(partner_rows(result, source, outcome))
            importance.extend(outcome_rows(fixed_importance(result), outcome))

    contrasts = difference_rows(points, draws)
    outputs = [
        ("q3_effects.csv", estimates),
        ("q3_partners.csv", partners),
        ("q3_differences.csv", contrasts),
        ("q3_importance.csv", importance),
    ]
    for filename, rows in outputs:
        pd.DataFrame(rows).to_csv(ROOT / "results" / filename, index=False)
    print("Saved Q3 coefficients, partner effects, differences and grouped importance.")


if __name__ == "__main__":
    main()
