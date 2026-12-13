"""План на следующий месяц для каждого торгового представителя (ТП).

current      — товар уже стоит и продаётся: ожидаемые штуки в декабре (с сезоном прошлого декабря).
new          — до 15 новых постановок на ТП. Выбираем по ожидаемой пользе в тенге с учётом риска:
               если за 2 месяца точка не продаст одну минимальную партию, магазин теряет её стоимость.
do_not_sell  — (1) товар завезли один раз и больше 45 дней нет повторного заказа — он лежит;
               (2) товар, который похожие точки берут, но здесь по прогнозу партия не продастся
                   за 2 месяца — не ставить.
"""
import numpy as np
import pandas as pd

from features import HIST_END

MAX_NEW_PER_REP = 15
MAX_NEW_PER_OUTLET = 3
MAX_DNS_NEW_PER_REP = 10
STALE_DAYS = 45
P_OK_MIN = 0.6      # ставим, только если шанс продать партию за 2 месяца не ниже 60%
N_Q = 200


def fmt(x):
    """12345.6 → '12 346'"""
    return f"{x:,.0f}".replace(",", " ")


def residual_quantiles(cv_pred_log, y_log, groups):
    """Насколько прогноз ошибается — отдельно по группам товаров (для кормов разброс больше)."""
    qs = np.linspace(0.5 / N_Q, 1 - 0.5 / N_Q, N_Q)
    res = pd.Series(y_log - cv_pred_log)
    return {g: np.quantile(res[groups == g], qs) for g in np.unique(groups)}


def risk(pred_units, group, price, mp, rq):
    """Шанс продать партию за 2 месяца и ожидаемая польза в тенге."""
    m = np.log1p(pred_units)
    Q = np.vstack([rq[g] for g in group])
    T = np.expm1(m[:, None] + Q).clip(0)
    ok = 2 * T >= mp[:, None]
    gain = np.where(ok, 2 * T * price[:, None], -mp[:, None] * price[:, None])
    return ok.mean(1), gain.mean(1)


def build(ctx, outlets, skus, val, all_pairs, all_pred, rq, letter, portraits, pot):
    o = outlets.set_index("outlet_id")
    s = skus.set_index("sku_id")
    p = ctx.pairs.copy()
    names = s["name"]
    cat_lbl = pd.Series(letter.to_numpy(), index=pd.MultiIndex.from_frame(pot[["outlet_id", "sku_id"]]))
    port = portraits.set_index("category")

    # ---------- do_not_sell (1): завезли один раз, повторного заказа нет ----------
    age = (HIST_END - p["first"]).dt.days
    stale = (p["n_ship"] == 1) & (age > STALE_DAYS)
    d1 = p[stale].copy()
    d1["action"] = "do_not_sell"
    d1["units"] = 0.0
    d1["reason"] = [
        f"Завезли один раз {f:%d.%m} ({u:.0f} шт на {fmt(u * pr)} ₸), повторного заказа нет {max(a // 30, 1)} мес. — товар лежит, не довозить"
        for f, u, pr, a in zip(d1["first"], d1["units_shipped"], d1["price_kzt"], age[stale])]
    d1["frozen_kzt"] = d1["units_shipped"] * d1["price_kzt"]

    # ---------- current: товар стоит и продаётся ----------
    cur = p[p["stocked"] & ~stale].copy()
    dec = ctx.sidx.loc["2025-12"]
    cur["units"] = cur["level"] * cur["sku_id"].map(dec)
    cur = cur[cur["units"] > 0]
    cur["action"] = "current"
    gap = cur["median_gap_days"]
    cur["reason"] = [
        f"Уже берёт: ~{u:.0f} шт/мес" + (f", заказывает примерно раз в {g:.0f} дн." if g == g else ", пока одна отгрузка")
        for u, g in zip(cur["units"], gap)]

    # ---------- кандидаты в новые постановки ----------
    shipped = set(zip(p["outlet_id"], p["sku_id"]))
    val_set = set(zip(val["outlet_id"], val["sku_id"]))
    c = all_pairs[["outlet_id", "sku_id"]].copy()
    c["pred"] = all_pred
    c = c[[(a, b) not in shipped and (a, b) not in val_set for a, b in zip(c["outlet_id"], c["sku_id"])]]
    c["rep_id"] = c["outlet_id"].map(o["rep_id"])
    c["group"] = c["sku_id"].map(s["group"])
    c["price_kzt"] = c["sku_id"].map(s["price_kzt"])
    c["min_pack"] = c["sku_id"].map(s["min_pack"])
    c["p_ok"], c["ev"] = risk(c["pred"].to_numpy(), c["group"].to_numpy(), c["price_kzt"].to_numpy(),
                              c["min_pack"].to_numpy(), rq)
    c["category"] = [f"{b}-{cat_lbl.get((a, b), '?')}" for a, b in zip(c["outlet_id"], c["sku_id"])]

    # new: лучшие по ожидаемой пользе, не больше 3 на точку и 15 на ТП
    nw = c[(c["ev"] > 0) & (c["p_ok"] >= P_OK_MIN)].sort_values("ev", ascending=False)
    nw = nw.groupby("outlet_id").head(MAX_NEW_PER_OUTLET).groupby("rep_id").head(MAX_NEW_PER_REP).copy()
    nw["action"] = "new"
    nw["units"] = nw["pred"]
    nw["reason"] = [reason_new(r, port, names, ctx) for r in nw.itertuples()]

    # do_not_sell (2): похожие точки берут, а здесь партия не продастся
    c["cov"] = [ctx.cov_cat.get((b, ctx.cat_of[a]), 0) for a, b in zip(c["outlet_id"], c["sku_id"])]
    bad = c[(c["p_ok"] < 0.25) & (2 * c["pred"] < c["min_pack"]) & (c["cov"] >= 0.3)].copy()
    bad["frozen_kzt"] = bad["min_pack"] * bad["price_kzt"]
    bad = bad.sort_values(["frozen_kzt", "cov"], ascending=False).groupby("rep_id").head(MAX_DNS_NEW_PER_REP)
    bad["action"] = "do_not_sell"
    bad["units"] = 0.0
    bad["reason"] = [
        f"Не ставить: {cv:.0%} похожих точек ({ctx.cat_of[a]}) берут этот товар, но здесь прогноз ~{u:.1f} шт/мес — "
        f"партия {mp} шт не продастся за 2 месяца, заморозит {fmt(fz)} ₸ магазина"
        for a, cv, u, mp, fz in zip(bad["outlet_id"], bad["cov"], bad["pred"], bad["min_pack"], bad["frozen_kzt"])]

    cols = ["outlet_id", "sku_id", "action", "units", "reason"]
    plan = pd.concat([cur[cols], nw[cols + ["p_ok"]], d1[cols + ["frozen_kzt"]], bad[cols + ["frozen_kzt"]]],
                     ignore_index=True)
    plan["rep_id"] = plan["outlet_id"].map(o["rep_id"])
    plan["units"] = plan["units"].round(1)
    plan["amount_kzt"] = (plan["units"] * plan["sku_id"].map(s["price_kzt"])).round()
    plan["kg"] = (plan["units"] * plan["sku_id"].map(s["weight_kg"])).round(2)
    plan = plan.sort_values(["rep_id", "action", "amount_kzt"], ascending=[True, True, False])
    return plan, c


def reason_new(r, port, names, ctx):
    cat = r.category
    med = port.at[cat, "median_units"] if cat in port.index else np.nan
    j = ctx.sid[r.sku_id]; i = ctx.oid[r.outlet_id]
    sims = ctx.item_sim[j] * ctx.W[i]
    k = int(np.argmax(sims))
    sim_txt = f"уже берёт похожий «{names.iloc[k]}»; " if sims[k] > 0.3 else ""
    return (f"Категория {cat[-1] if not cat.endswith('KA') else 'KA'}: похожие точки продают ~{med:.0f} шт/мес; "
            f"{sim_txt}прогноз {r.pred:.0f} шт/мес на {fmt(r.pred * r.price_kzt)} ₸, "
            f"шанс продать партию за 2 мес. {r.p_ok:.0%}")


def selection_check(val, cv_pred, base_pred, rq, outlets, skus):
    """Проверка выбора постановок на val_pairs: сколько тенге реально дали бы выбранные пары.
    Правило оценки как у организаторов: не продал партию за 2 месяца — минус её стоимость."""
    s = skus.set_index("sku_id")
    v = val.copy()
    v["pred"] = cv_pred
    v["rep_id"] = v["outlet_id"].map(outlets.set_index("outlet_id")["rep_id"])
    v["price"] = v["sku_id"].map(s["price_kzt"]); v["mp"] = v["sku_id"].map(s["min_pack"])
    v["group"] = v["sku_id"].map(s["group"])
    v["p_ok"], v["ev"] = risk(v["pred"].to_numpy(), v["group"].to_numpy(), v["price"].to_numpy(), v["mp"].to_numpy(), rq)
    v["real"] = np.where(2 * v["units_per_month"] >= v["mp"], 2 * v["units_per_month"] * v["price"], -v["mp"] * v["price"])

    def pick(df, score, filt):
        d = df[filt(df)].sort_values(score, ascending=False)
        d = d.groupby("outlet_id").head(MAX_NEW_PER_OUTLET).groupby("rep_id").head(MAX_NEW_PER_REP)
        return {"постановок": len(d), "реальные тенге": round(d["real"].sum()),
                "провалов": int((d["real"] < 0).sum()), "заморожено тенге": round(-d["real"].clip(upper=0).sum())}

    v["value"] = v["pred"] * v["price"]
    v["base"] = base_pred
    v["bvalue"] = v["base"] * v["price"]
    return {
        "Стартовый ноутбук целиком": pick(v, "bvalue", lambda d: 2 * d["base"] >= d["mp"]),
        "Наш прогноз, максимум денег (польза > 0)": pick(v, "ev", lambda d: d["ev"] > 0),
        f"Наш прогноз, осторожно (польза > 0 и шанс ≥ {P_OK_MIN:.0%}) — выбран": pick(v, "ev", lambda d: (d["ev"] > 0) & (d["p_ok"] >= P_OK_MIN)),
        "Наш прогноз, очень осторожно (шанс ≥ 80%)": pick(v, "ev", lambda d: (d["ev"] > 0) & (d["p_ok"] >= 0.8)),
    }
