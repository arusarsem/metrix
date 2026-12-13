"""Категории точек отдельно для каждого товара.

Идея: категория = группа точек, которые продают ЭТОТ товар примерно одинаково.
Для каждого товара считаем потенциал каждой точки:
  - товар уже стоит  → фактические продажи (с поправкой на сезон январь–февраль);
  - товара нет       → прогноз модели (forecast.py);
  - пара из val_pairs → известный ответ.
Дальше режем точки на 5 равных по численности ступеней — от A (лучшие 20%) до E (слабые 20%).
Сети (ключевые клиенты) — отдельная категория KA: у них своя шкала.
Для каждой категории пишем портрет одной фразой: кто там, что уже берут, сколько продаёт.
"""
import numpy as np
import pandas as pd

LETTERS = ["A", "B", "C", "D", "E"]
TIER_NAME = {"A": "лучшие 20%", "B": "сильные", "C": "средние", "D": "слабые", "E": "худшие 20%", "KA": "сети"}


def potentials(ctx, all_pairs, all_pred, val, val_pred=None):
    """Потенциал каждой пары «точка × товар», шт/мес в январе–феврале."""
    p = ctx.pairs[["outlet_id", "sku_id", "level", "season_target", "months_active", "failed"]]
    pot = all_pairs[["outlet_id", "sku_id"]].copy()
    pot["forecast"] = all_pred
    pot = pot.merge(p, on=["outlet_id", "sku_id"], how="left")
    observed = pot["level"] * pot["season_target"]
    use_obs = pot["level"].notna() & ((pot["months_active"] >= 3) | pot["failed"].fillna(False).astype(bool))
    pot["potential"] = np.where(use_obs, observed, pot["forecast"])
    pot["source"] = np.where(use_obs, "факт", "прогноз")
    v = val[["outlet_id", "sku_id"]].copy()
    v["vy"] = val["units_per_month"].to_numpy() if val_pred is None else val_pred
    pot = pot.merge(v, on=["outlet_id", "sku_id"], how="left")
    pot.loc[pot["vy"].notna(), "source"] = "val"
    pot["potential"] = pot["vy"].fillna(pot["potential"])
    return pot.drop(columns=["vy"])


def assign(pot, outlets, k=5):
    """Ступени A..E по потенциалу внутри товара; сети — KA."""
    ka_ids = set(outlets.loc[outlets["is_key_account"] == 1, "outlet_id"])
    ka = pot["outlet_id"].isin(ka_ids)
    letter = pd.Series("KA", index=pot.index, dtype=object)
    lp = np.log1p(pot["potential"])
    for _, idx in pot[~ka].groupby("sku_id").groups.items():
        q = pd.qcut(lp[idx].rank(method="first"), k, labels=False)      # 0 = слабые
        letters = list("ABCDEF")[:k]
        letter[idx] = [letters[k - 1 - int(x)] for x in q]
    return letter


def category_error(pot, letter, val, val_pred):
    """Проверка в духе S2: каждую val-пару прогнозируем медианой потенциала её категории."""
    p = pot.copy()
    p["letter"] = letter.to_numpy()
    p["med"] = p.groupby(["sku_id", "letter"])["potential"].transform("median")
    m = p.merge(val, on=["outlet_id", "sku_id"])
    return float(np.exp(np.mean(np.abs(np.log1p(m["med"]) - np.log1p(m["units_per_month"])))))


def portraits(pot, letter, ctx, outlets, skus):
    """Портрет каждой категории одной фразой."""
    o = outlets.set_index("outlet_id")
    s = skus.set_index("sku_id")
    p = pot.copy()
    p["letter"] = letter.to_numpy()
    p["type"] = p["outlet_id"].map(o["type"])
    p["locality"] = p["outlet_id"].map(o["locality"])
    p["area"] = p["outlet_id"].map(o["area_m2"])
    stocked = set(zip(ctx.st["outlet_id"], ctx.st["sku_id"]))
    names = s["name"]
    rows = []
    for (sku, let), g in p.groupby(["sku_id", "letter"]):
        allg = p[(p["sku_id"] == sku) & (p["letter"] != "KA")]
        med = g["potential"].median()
        mp = s.at[sku, "min_pack"]
        # кто перепредставлен в категории по сравнению со всеми точками
        share = g["type"].value_counts(normalize=True)
        lift = share / allg["type"].value_counts(normalize=True).reindex(share.index).fillna(1e-9)
        top_types = [t for t in share.index if share[t] >= 0.2 and lift[t] >= 1.15][:2] or [share.index[0]]
        types_txt = " и ".join(f"{t} ({share[t]:.0%})" for t in top_types)
        loc = g["locality"].value_counts(normalize=True)
        loc_all = allg["locality"].value_counts(normalize=True)
        loc_txt = next((f", чаще {l}" for l in ["село", "пригород"] if loc.get(l, 0) > 1.5 * loc_all.get(l, 0) and loc.get(l, 0) >= 0.2), "")
        # «аудитория»: самый похожий товар и сколько точек категории его уже берут
        j = ctx.sid[sku]
        sim_sku = skus["sku_id"].iloc[int(np.argmax(ctx.item_sim[j]))]
        has = np.mean([(oid, sim_sku) in stocked for oid in g["outlet_id"]])
        verdict = "ставить: за 2 месяца продаёт минимальную партию" if 2 * med >= mp else "ставить рискованно: за 2 месяца не продаёт минимальную партию"
        if let == "KA":
            phrase = f"Сети: своя шкала; медиана {med:.0f} шт/мес"
        else:
            phrase = (f"{let} — {TIER_NAME[let]}: в основном {types_txt}{loc_txt}, площадь ~{g['area'].median():.0f} м²; "
                      f"{has:.0%} уже берут «{names[sim_sku]}»; медиана {med:.1f} шт/мес — {verdict}")
        gt = g[g["type"] == top_types[0]] if let != "KA" else g     # пример — точка того типа, что в портрете
        ex = gt.iloc[(np.log1p(gt["potential"]) - np.log1p(med)).abs().argmin()]
        rows.append({"sku_id": sku, "name": names[sku], "category": f"{sku}-{let}", "letter": let,
                     "outlets": len(g), "median_units": round(med, 1),
                     "median_amount_kzt": round(med * s.at[sku, "price_kzt"]),
                     "example_outlet": ex["outlet_id"], "portrait": phrase})
    out = pd.DataFrame(rows)
    out["order"] = out["letter"].map({l: i for i, l in enumerate(LETTERS + ["KA"])})
    return out.sort_values(["sku_id", "order"]).drop(columns="order")
