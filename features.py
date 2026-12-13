"""Признаки для прогноза «сколько штук в месяц продаст товар в точке, где его ещё нет».

Всё считается только по истории отгрузок (после clean.py) и справочникам.
"""
import numpy as np
import pandas as pd

HIST_END = pd.Timestamp("2026-11-29")
MONTHS = [str(p) for p in pd.period_range("2025-12", "2026-11", freq="M")]
TARGET_MONTHS = ["2026-01", "2026-02"]   # сезон январь–февраль берём из прошлой зимы


# ---------- сезонность ----------
def season_index(monthly, pairs):
    """Индекс месяца для каждого товара: продажи месяца / среднее за год.
    Считаем только по парам, которые стоят весь год, чтобы рост числа точек не путался с сезоном."""
    full = pairs.loc[pairs["first"] < "2025-12-20", ["outlet_id", "sku_id"]]
    m = monthly.merge(full, on=["outlet_id", "sku_id"])
    t = m.pivot_table(index="month", columns="sku_id", values="shipped", aggfunc="sum").reindex(MONTHS)
    return (t / t.mean()).fillna(1.0)          # строки — месяцы, колонки — товары


# ---------- уровень продаж по паре ----------
def pair_levels(pairs, sidx):
    """Уровень продаж пары, очищенный от сезона: штуки / сумма сезонных индексов за месяцы, что товар стоит."""
    p = pairs.copy()
    p["first"] = pd.to_datetime(p["first"])
    p["last"] = pd.to_datetime(p["last"])
    first_m = p["first"].dt.to_period("M").astype(str)
    cum = sidx[::-1].cumsum()[::-1]               # сумма индексов от месяца до конца истории
    pos = {m: i for i, m in enumerate(MONTHS)}
    idx_rows = first_m.map(pos).to_numpy()
    sku_cols = {s: j for j, s in enumerate(sidx.columns)}
    denom = cum.to_numpy()[idx_rows, p["sku_id"].map(sku_cols).to_numpy()]
    net = (p["units_shipped"] - p["units_returned"]).clip(lower=0)
    p["level"] = net / np.maximum(denom, 1.0)
    p["season_target"] = p["sku_id"].map(sidx.loc[TARGET_MONTHS].mean())
    return p


# ---------- матричная факторизация (как рекомендации в Netflix) ----------
def als(R, W, k=4, lam=3.0, lam_b=1.0, iters=25, seed=42):
    """R — матрица log-продаж точка × товар, W — 1 где товар стоит. Возвращает функцию предсказания."""
    rng = np.random.default_rng(seed)
    n, m = R.shape
    mu = (R * W).sum() / W.sum()
    U = rng.normal(0, 0.1, (n, k)); V = rng.normal(0, 0.1, (m, k))
    bu = np.zeros(n); bv = np.zeros(m)
    reg_u = np.diag([lam] * k + [lam_b]); reg_v = reg_u.copy()
    for _ in range(iters):
        # точки
        Vx = np.hstack([V, np.ones((m, 1))])
        T = (R - mu - bv[None, :]) * W
        A = np.einsum("ij,jk,jl->ikl", W, Vx, Vx) + reg_u
        b = T @ Vx
        sol = np.linalg.solve(A, b[..., None])[..., 0]
        U, bu = sol[:, :k], sol[:, k]
        # товары
        Ux = np.hstack([U, np.ones((n, 1))])
        T = (R - mu - bu[:, None]) * W
        A = np.einsum("ij,ik,il->jkl", W, Ux, Ux) + reg_v
        b = T.T @ Ux
        sol = np.linalg.solve(A, b[..., None])[..., 0]
        V, bv = sol[:, :k], sol[:, k]
    return mu + bu[:, None] + bv[None, :] + U @ V.T, U, bu


# ---------- контекст: всё, что знаем о точках и товарах ----------
class Context:
    def __init__(self, outlets, skus, pairs, monthly):
        self.outlets = outlets.copy()
        self.skus = skus.copy()
        self.sidx = season_index(monthly, pairs)
        p = pair_levels(pairs, self.sidx)
        o = self.outlets
        o["cat"] = np.where(o["is_key_account"] == 1, "сеть (KA)", o["type"])
        o["is_new"] = o["opened_at"].notna().astype(int)
        self.cat_of = dict(zip(o["outlet_id"], o["cat"]))
        p["cat"] = p["outlet_id"].map(self.cat_of)
        p = p.merge(o[["outlet_id", "locality", "district"]], on="outlet_id")
        p = p.merge(skus[["sku_id", "group", "price_kzt", "min_pack", "weight_kg"]], on="sku_id")
        recent = p["first"] > HIST_END - pd.Timedelta(days=45)
        p["stocked"] = (p["n_ship"] >= 2) | recent     # 1 отгрузка давно = завезли и не дозаказали
        p["failed"] = (p["n_ship"] == 1) & ~recent
        self.pairs = p
        st = p[p["stocked"]].copy()
        st["ll"] = np.log1p(st["level"])
        self.st = st

        # медианы уровня по товару в разных разрезах
        self.r_cat = st.groupby(["sku_id", "cat"])["ll"].median()
        self.r_cat_loc = st.groupby(["sku_id", "cat", "locality"])["ll"].median()
        self.n_cat_loc = st.groupby(["sku_id", "cat", "locality"]).size()
        self.r_dist = st.groupby(["sku_id", "district"])["ll"].median()
        self.r_sku = st.groupby("sku_id")["ll"].median()
        # покрытие: доля точек категории, где товар стоит; доля «завезли и не пошло»
        n_cat = o.groupby("cat").size()
        cnt = st.groupby(["sku_id", "cat"]).size()
        self.cov_cat = cnt / cnt.index.get_level_values(1).map(n_cat).to_numpy()
        self.cov_sku = st.groupby("sku_id").size() / len(o)
        tried = p[~recent]
        self.fail_sku_cat = tried.groupby(["sku_id", "cat"])["failed"].mean()

        # сила точки: насколько она продаёт больше/меньше своей категории на тех товарах, что уже берёт
        st["rel"] = st["ll"] - pd.Series(list(zip(st["sku_id"], st["cat"]))).map(self.r_cat).to_numpy()
        self.strength = st.groupby("outlet_id")["rel"].agg(["median", "count", "std"])
        self.strength_grp = st.groupby(["outlet_id", "group"])["rel"].median()
        self.n_grp = st.groupby(["outlet_id", "group"]).size()
        # профиль точки: доля денег по группам
        amt = (st["level"] * st["price_kzt"])
        prof = amt.groupby([st["outlet_id"], st["group"]]).sum().unstack(fill_value=0)
        self.total_amt = prof.sum(axis=1)
        self.profile = prof.div(self.total_amt, axis=0)
        self.total_units = st.groupby("outlet_id")["level"].sum()
        self.fail_outlet = tried.groupby("outlet_id")["failed"].mean()
        first_any = p.groupby("outlet_id")["first"].min()
        self.hist_months = ((HIST_END - first_any).dt.days / 30.4).clip(lower=0.5)

        # матрица точка × товар и факторизация
        self.oid = {x: i for i, x in enumerate(o["outlet_id"])}
        self.sid = {x: j for j, x in enumerate(skus["sku_id"])}
        R = np.zeros((len(o), len(skus))); W = np.zeros_like(R)
        i = st["outlet_id"].map(self.oid).to_numpy(); j = st["sku_id"].map(self.sid).to_numpy()
        R[i, j] = st["ll"].to_numpy(); W[i, j] = 1.0
        self.R, self.W = R, W
        self.mf, self.U, self.bu = als(R, W)

        # «похожие товары»: насколько точка продаёт больше нормы на товарах, похожих на этот
        base = np.zeros_like(R)
        base[i, j] = pd.Series(list(zip(st["sku_id"], st["cat"]))).map(self.r_cat).to_numpy()
        E = (R - base) * W                                       # отклонение от нормы категории
        cnt = W.T @ W                                            # сколько точек берут оба товара
        mean = (E.T @ W) / np.maximum(cnt, 1)
        cov = (E.T @ E) / np.maximum(cnt, 1) - mean * mean.T
        var = np.diag(cov).clip(1e-6)
        sim = cov / np.sqrt(var[:, None] * var[None, :])
        sim = sim * (cnt / (cnt + 30))                           # мало общих точек — меньше доверия
        np.fill_diagonal(sim, 0)
        self.item_sim = sim
        self.E = E

    # ---------- признаки для набора пар ----------
    def features(self, pairs):
        f = pairs[["outlet_id", "sku_id"]].copy()
        o = self.outlets.set_index("outlet_id")
        s = self.skus.set_index("sku_id")
        f["cat"] = f["outlet_id"].map(self.cat_of)
        f["type"] = f["outlet_id"].map(o["type"])
        f["locality"] = f["outlet_id"].map(o["locality"])
        f["district"] = f["outlet_id"].map(o["district"])
        f["group"] = f["sku_id"].map(s["group"])
        f["is_ka"] = f["outlet_id"].map(o["is_key_account"])
        f["is_new"] = f["outlet_id"].map(o["is_new"])
        f["area"] = f["outlet_id"].map(o["area_m2"])
        f["checkouts"] = f["outlet_id"].map(o["checkouts"])
        f["log_price"] = np.log(f["sku_id"].map(s["price_kzt"]))
        f["min_pack"] = f["sku_id"].map(s["min_pack"])
        f["season"] = f["sku_id"].map(self.sidx.loc[TARGET_MONTHS].mean())
        key = list(zip(f["sku_id"], f["cat"]))
        f["r_cat"] = pd.Series(key).map(self.r_cat).to_numpy()
        kl = list(zip(f["sku_id"], f["cat"], f["locality"]))
        f["r_cat_loc"] = pd.Series(kl).map(self.r_cat_loc).to_numpy()
        f["n_cat_loc"] = pd.Series(kl).map(self.n_cat_loc).fillna(0).to_numpy()
        f["r_dist"] = pd.Series(list(zip(f["sku_id"], f["district"]))).map(self.r_dist).to_numpy()
        f["r_sku"] = f["sku_id"].map(self.r_sku)
        f["cov_cat"] = pd.Series(key).map(self.cov_cat).fillna(0).to_numpy()
        f["cov_sku"] = f["sku_id"].map(self.cov_sku)
        f["fail_sku_cat"] = pd.Series(key).map(self.fail_sku_cat).to_numpy()
        f["strength"] = f["outlet_id"].map(self.strength["median"]).fillna(0)
        f["n_stocked"] = f["outlet_id"].map(self.strength["count"]).fillna(0)
        f["strength_sd"] = f["outlet_id"].map(self.strength["std"])
        kg = list(zip(f["outlet_id"], f["group"]))
        f["strength_grp"] = pd.Series(kg).map(self.strength_grp).to_numpy()
        f["n_grp"] = pd.Series(kg).map(self.n_grp).fillna(0).to_numpy()
        f["log_total_amt"] = np.log1p(f["outlet_id"].map(self.total_amt).fillna(0))
        f["log_total_units"] = np.log1p(f["outlet_id"].map(self.total_units).fillna(0))
        for g in self.profile.columns:
            f["share_" + g[:6]] = f["outlet_id"].map(self.profile[g]).fillna(0)
        f["share_own_grp"] = [self.profile.at[a, g] if a in self.profile.index else 0 for a, g in kg]
        f["fail_outlet"] = f["outlet_id"].map(self.fail_outlet)
        f["hist_months"] = f["outlet_id"].map(self.hist_months)
        i = f["outlet_id"].map(self.oid).to_numpy(); j = f["sku_id"].map(self.sid).to_numpy()
        f["mf"] = self.mf[i, j]
        f["outlet_bias"] = self.bu[i]
        # прогноз по похожим товарам: взвешенное отклонение точки на 5 самых похожих товарах, что она берёт
        S = self.item_sim[j] * self.W[i]                         # похожесть только по стоящим товарам
        S = np.where(S > 0, S, 0)
        top = np.argsort(-S, axis=1)[:, :5]
        Sw = np.take_along_axis(S, top, 1); Ev = np.take_along_axis(self.E[i], top, 1)
        f["item_knn"] = np.where(Sw.sum(1) > 0, (Sw * Ev).sum(1) / np.maximum(Sw.sum(1), 1e-9), np.nan)
        f["item_knn_w"] = Sw.sum(1)
        f["item_top_sim"] = Sw[:, 0]
        # простой прогноз «категория × сила точки» — понятная опора для модели
        f["simple"] = f["r_cat"].fillna(f["r_sku"]) + 0.7 * f["strength"]
        cats = {"cat": sorted(set(self.cat_of.values())), "type": sorted(o["type"].unique()),
                "locality": sorted(o["locality"].unique()), "district": sorted(o["district"].unique()),
                "group": sorted(s["group"].unique()), "sku_id": sorted(s.index)}
        for c, v in cats.items():
            f[c] = pd.Categorical(f[c], categories=v)
        return f
