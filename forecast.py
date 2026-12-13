"""Прогноз: сколько штук в месяц продаст товар в точке, где его ещё нет.

Две ступени:
1. «Как продают точки, где товар уже стоит». Модель учится на ~40 тыс. стоящих пар.
   Каждую пару прячем из истории и угадываем по остальным: так модель учится тому же,
   что ей предстоит делать на новых парах.
2. «Поправка на реальность новых постановок». Товар уже стоит там, где агент ждал хороших
   продаж, поэтому ступень 1 завышает. Вторая модель учится на val_pairs — настоящих новых
   постановках с ответом — и исправляет перекос (для сетей он другой, чем для одиночных точек).
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor as HGB
from sklearn.model_selection import GroupKFold, KFold

from features import Context

SEED = 42
STAGE1 = dict(loss="absolute_error", max_iter=500, learning_rate=0.05, max_leaf_nodes=31,
              min_samples_leaf=40, random_state=SEED, categorical_features="from_dtype")
STAGE2 = dict(loss="absolute_error", max_iter=300, learning_rate=0.05, max_leaf_nodes=15,
              min_samples_leaf=20, random_state=SEED, categorical_features="from_dtype")
SHIFT = 0.5   # стартовая поправка на перекос выбора в log-шкале (≈ в 1,65 раза), дальше её уточняет модель


def to_season(ll, season):
    """Уровень без сезона (log1p) → штуки в январе–феврале (log1p)."""
    return np.log(np.expm1(ll).clip(0) * season + 1)


class Forecaster:
    def __init__(self, outlets, skus, pairs, monthly, val):
        self.outlets, self.skus, self.pairs, self.monthly, self.val = outlets, skus, pairs, monthly, val
        self.ctx = Context(outlets, skus, pairs, monthly)
        self._fit_stage1()
        self.Fv = self._features(val)
        self.yv = np.log1p(val["units_per_month"].to_numpy())
        self.feats2 = [c for c in self.Fv.columns if c != "outlet_id"]

    # ---------- ступень 1 ----------
    def _fit_stage1(self):
        st = self.ctx.st[["outlet_id", "sku_id", "ll"]].reset_index(drop=True)
        parts = []
        for tr, te in KFold(5, shuffle=True, random_state=SEED).split(st):
            hide = st.iloc[te][["outlet_id", "sku_id"]]
            keep = self.pairs.merge(hide.assign(_h=1), on=["outlet_id", "sku_id"], how="left")
            keep = keep[keep["_h"].isna()].drop(columns="_h")
            c = Context(self.outlets, self.skus, keep, self.monthly)
            fx = c.features(hide)
            fx["y"] = st.iloc[te]["ll"].to_numpy()
            parts.append(fx)
        S1 = pd.concat(parts, ignore_index=True)
        self.feats1 = [c for c in S1.columns if c not in ("outlet_id", "y", "season")]
        self.m1 = HGB(**STAGE1).fit(S1[self.feats1], S1["y"])

    def _features(self, pairs):
        F = self.ctx.features(pairs)
        F["s1"] = self.m1.predict(F[self.feats1])
        F["s1_season"] = to_season(F["s1"], F["season"])
        return F

    # ---------- ступень 2 ----------
    def _fit_predict(self, Ftr, ytr, Fte):
        ka_te = (Fte["cat"] == "сеть (KA)").to_numpy()
        direct = HGB(**STAGE2).fit(Ftr[self.feats2], ytr).predict(Fte[self.feats2])
        off_tr = Ftr["s1_season"].to_numpy() - SHIFT
        off_te = Fte["s1_season"].to_numpy() - SHIFT
        resid = HGB(**STAGE2).fit(Ftr[self.feats2], ytr - off_tr).predict(Fte[self.feats2]) + off_te
        # сети: только «поправка к ступени 1» — их мало в val, а перекоса выбора у них нет
        return np.where(ka_te, resid, (direct + resid) / 2)

    def cross_val(self):
        """Честная проверка: 5 частей по точкам, модель ни разу не видит точку, которую прогнозирует."""
        pred = np.zeros(len(self.yv))
        for tr, te in GroupKFold(5).split(self.Fv, self.yv, groups=self.val["outlet_id"]):
            pred[te] = self._fit_predict(self.Fv.iloc[tr], self.yv[tr], self.Fv.iloc[te])
        self.cv_pred = pred
        return np.expm1(pred).clip(0)

    def predict(self, pairs):
        """Прогноз штук в месяц (январь–февраль) для любых пар «точка × товар»."""
        F = self._features(pairs)
        out = np.zeros(len(F))
        step = 20000
        for a in range(0, len(F), step):
            out[a:a + step] = self._fit_predict_cached(F.iloc[a:a + step])
        return np.expm1(out).clip(0), F

    def _fit_predict_cached(self, Fte):
        if not hasattr(self, "_m2"):
            off = self.Fv["s1_season"].to_numpy() - SHIFT
            self._m2 = (HGB(**STAGE2).fit(self.Fv[self.feats2], self.yv),
                        HGB(**STAGE2).fit(self.Fv[self.feats2], self.yv - off))
        d, r = self._m2
        ka = (Fte["cat"] == "сеть (KA)").to_numpy()
        direct = d.predict(Fte[self.feats2])
        resid = r.predict(Fte[self.feats2]) + Fte["s1_season"].to_numpy() - SHIFT
        return np.where(ka, resid, (direct + resid) / 2)


# ---------- метрики, как у организаторов ----------
def metrics(pred, y):
    y = np.asarray(y, float); pred = np.clip(np.asarray(pred, float), 0, None)
    le = np.mean(np.abs(np.log1p(pred) - np.log1p(y)))
    m = y > 0
    return {"ошибка в разах": round(float(np.exp(le)), 2),
            "WAPE": round(float(np.abs(pred - y).sum() / y.sum()), 3),
            "в пределах ±30%": round(float((np.abs(pred[m] - y[m]) <= 0.3 * y[m]).mean()), 3),
            "прогноз / факт": round(float(pred.sum() / y.sum()), 2)}


def starter_baseline(outlets, pairs, val):
    """Базовое решение из starter.ipynb (категория = тип точки), посчитанное на чистых данных —
    для сравнения в method.md."""
    cat = dict(zip(outlets["outlet_id"], np.where(outlets["is_key_account"] == 1, "KA", outlets["type"])))
    st = pairs[pairs["n_ship"] >= 2].copy()
    st["c"] = st["outlet_id"].map(cat)
    rate = st.groupby(["sku_id", "c"])["units_per_month"].median()
    sku_med = st.groupby("sku_id")["units_per_month"].median()
    key = pd.Series(list(zip(val["sku_id"], val["outlet_id"].map(cat))))
    return key.map(rate).fillna(val["sku_id"].map(sku_med).reset_index(drop=True)).fillna(0).to_numpy()
