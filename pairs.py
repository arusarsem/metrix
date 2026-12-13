"""Пары товаров: какие товары «ходят вместе» и что это даёт ТП.

Связь двух товаров = насколько согласованно точки продают их выше или ниже нормы своего типа
(если точка продаёт жвачки больше нормы, продаёт ли она больше нормы и энергетика).
Проверяем на данных две вещи:
  1. Сигнал аудитории: новая постановка (val_pairs) продаётся лучше, если в точке уже стоит пара этого товара?
     Сравниваем с той же проверкой на случайном товаре и делаем поправку на силу и ширину ассортимента точки.
  2. Прямой прирост: если поставить товар X, растут ли продажи уже стоящего Y (разность разностей,
     точки с постановкой X против точек без X, 3 месяца до и после).
"""
import numpy as np
import pandas as pd

TOP = 3


def partners(ctx, skus):
    S = list(skus["sku_id"])
    names = skus.set_index("sku_id")["name"]
    rows = []
    for j, s in enumerate(S):
        order = np.argsort(-ctx.item_sim[j])[:TOP]
        for rank, k in enumerate(order, 1):
            rows.append({"sku_id": s, "name": names[s], "rank": rank, "partner_id": S[k], "partner": names[S[k]],
                         "link": round(float(ctx.item_sim[j, k]), 2)})
    return pd.DataFrame(rows)


def audience_effect(ctx, val, part, seed=42):
    """Во сколько раз лучше продаётся новая постановка, если пара уже стоит (на val, с поправкой на силу точки)."""
    top = part.groupby("sku_id")["partner_id"].apply(list).to_dict()
    S = list(top)
    stocked = set(zip(ctx.st["outlet_id"], ctx.st["sku_id"]))
    rng = np.random.default_rng(seed)
    rnd = {s: rng.choice([x for x in S if x not in top[s] and x != s]) for s in S}
    v = val.copy()
    v["cat"] = v["outlet_id"].map(ctx.cat_of)
    v["has1"] = [(a, top[b][0]) in stocked for a, b in zip(v["outlet_id"], v["sku_id"])]
    v["n_has"] = [sum((a, p) in stocked for p in top[b]) for a, b in zip(v["outlet_id"], v["sku_id"])]
    v["has_rnd"] = [(a, rnd[b]) in stocked for a, b in zip(v["outlet_id"], v["sku_id"])]
    ly = np.log1p(v["units_per_month"])
    v["res"] = ly - ly.groupby([v["sku_id"], v["cat"]]).transform("median")
    n_st = np.log1p(v["outlet_id"].map(ctx.strength["count"]).fillna(0))
    strength = v["outlet_id"].map(ctx.strength["median"]).fillna(0)
    X = np.column_stack([np.ones(len(v)), v["has1"], v["has_rnd"], n_st, strength])
    b = np.linalg.lstsq(X, v["res"], rcond=None)[0]
    X2 = np.column_stack([np.ones(len(v)), v["n_has"], n_st, strength])
    b2 = np.linalg.lstsq(X2, v["res"], rcond=None)[0]
    g = v.assign(group=v["sku_id"].map(ctx.skus.set_index("sku_id")["group"]))
    by_group = g.groupby(["group", "has1"])["res"].mean().unstack()
    raw_n = v.groupby("n_has")["res"].mean()
    per_sku = []
    for s, d in v.groupby("sku_id"):
        a, c = d[d["has1"]]["res"], d[~d["has1"]]["res"]
        if len(a) >= 8 and len(c) >= 8:
            per_sku.append({"sku_id": s, "partner_id": top[s][0], "n_with": len(a), "n_without": len(c),
                            "times_better": round(float(np.exp(a.mean() - c.mean())), 2)})
    return {
        "partner_x": round(float(np.exp(b[1])), 2),
        "random_x": round(float(np.exp(b[2])), 2),
        "per_partner_x": round(float(np.exp(b2[1])), 2),
        "raw_has1_x": round(float(np.exp(v[v.has1]["res"].mean() - v[~v.has1]["res"].mean())), 2),
        "by_n_partners": {int(k): round(float(np.exp(x)), 2) for k, x in raw_n.items()},
        "by_group": {k: round(float(np.exp(r[True] - r[False])), 2) for k, r in by_group.iterrows()},
    }, pd.DataFrame(per_sku)


def halo_effect(ctx, monthly, part, skus, seed=42):
    """Растут ли продажи уже стоящего товара Y, когда в точку ставят его пару X (разность разностей)."""
    m = monthly.pivot_table(index=["outlet_id", "sku_id"], columns="month", values="shipped", aggfunc="sum").fillna(0)
    months = list(m.columns)
    mv = m.to_numpy()
    row = {k: i for i, k in enumerate(m.index)}
    p = ctx.pairs.set_index(["outlet_id", "sku_id"])
    full = p[(p["first"] < "2025-12-20") & (p["n_ship"] >= 6)]
    full_by_sku = full.reset_index().groupby("sku_id")["outlet_id"].apply(set).to_dict()
    placed = p[p["n_ship"] >= 3].reset_index()
    placed["m"] = placed["first"].dt.to_period("M").astype(str)
    placed_by = placed.groupby(["sku_id", "m"])["outlet_id"].apply(set).to_dict()
    has_x = p.reset_index().groupby("sku_id")["outlet_id"].apply(set).to_dict()

    def did(pairlist):
        eff = []
        for X_, Y_ in pairlist:
            yo = full_by_sku.get(Y_, set())
            for i in range(4, 9):                      # постановки апрель–август 2026
                tr = placed_by.get((X_, months[i]), set()) & yo
                ctrl = yo - has_x.get(X_, set())
                if len(tr) < 3 or len(ctrl) < 10:
                    continue

                def chg(outs):
                    r = [row[(o, Y_)] for o in outs]
                    pre = mv[r, i - 3:i].sum(axis=1); post = mv[r, i + 1:i + 4].sum(axis=1)
                    return np.log1p(post) - np.log1p(pre)
                eff.append((chg(tr).mean() - chg(ctrl).mean(), len(tr)))
        e = np.array(eff)
        return round(float(np.exp(np.average(e[:, 0], weights=e[:, 1]))), 3), int(e[:, 1].sum())

    top = part.groupby("sku_id")["partner_id"].apply(list).to_dict()
    S = list(top)
    rng = np.random.default_rng(seed)
    rnd = {s: rng.choice([x for x in S if x not in top[s] and x != s]) for s in S}
    pairs_ = [(top[s][0], s) for s in S] + [(s, top[s][0]) for s in S]
    x, n = did(pairs_)
    xr, nr = did([(rnd[s], s) for s in S])
    return {"halo_x": x, "halo_n": n, "halo_random_x": xr, "halo_random_n": nr}


def bundles(plan_new, part):
    """Новые постановки в одну точку, которые образуют пару: предлагаем ТП «пакетом»."""
    link = {(a, b): l for a, b, l in zip(part["sku_id"], part["partner_id"], part["link"])}
    out = []
    for oid, g in plan_new.groupby("outlet_id"):
        sk = list(g["sku_id"])
        for i in range(len(sk)):
            for j in range(i + 1, len(sk)):
                l = max(link.get((sk[i], sk[j]), 0), link.get((sk[j], sk[i]), 0))
                if l > 0:
                    a = g[g["sku_id"].isin([sk[i], sk[j]])]
                    out.append({"rep_id": a["rep_id"].iloc[0], "outlet_id": oid, "sku_a": sk[i], "sku_b": sk[j],
                                "link": l, "units": round(a["units"].sum(), 1), "amount_kzt": round(a["amount_kzt"].sum())})
    return pd.DataFrame(out, columns=["rep_id", "outlet_id", "sku_a", "sku_b", "link", "units", "amount_kzt"])
