"""Весь ответ одним запуском:  python run.py

Читает только папку DATA и свои файлы. Пишет:
  submission/  categories.csv, forecast.csv, plan.csv, method.md   — то, что сдаём
  reports/     метрики, портреты категорий, сводка для супервайзеров, план в читаемом виде
  clean/       очищенные отгрузки
  app/data/    готовые данные для сайта (streamlit run app/app.py)
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path("data")            # <- единственное место, где задан путь к данным
SUB = Path("submission")
REP = Path("reports")
CLEAN = Path("clean")
APP = Path("app")              # сайт (Streamlit): сюда пишутся готовые данные для него
np.random.seed(42)


def main():
    t0 = time.time()
    import clean
    from features import Context
    from forecast import Forecaster, metrics, starter_baseline
    from categories import potentials, assign, category_error, portraits
    from plan import build, residual_quantiles, selection_check, MAX_NEW_PER_REP
    from report import simple_rule_cv, breakdown, md_table, write_method, summaries, err_x
    from pairs import partners, audience_effect, halo_effect, bundles
    from export_app import bundle_opportunities, export

    for d in (SUB, REP):
        d.mkdir(exist_ok=True)

    # 1. Очистка
    cl = clean.main(DATA, CLEAN, verbose=False)
    print(f"[{time.time() - t0:5.0f} с] очистка готова")
    outlets = pd.read_csv(DATA / "outlets.csv")
    skus = pd.read_csv(DATA / "skus.csv")
    reps = pd.read_csv(DATA / "reps.csv")
    val = pd.read_csv(DATA / "val_pairs.csv")
    test = pd.read_csv(DATA / "test_pairs.csv")
    pairs = pd.read_csv(CLEAN / "pairs_stats.csv")
    monthly = pd.read_csv(CLEAN / "monthly_clean.csv")

    # 2. Прогноз
    fc = Forecaster(outlets, skus, pairs, monthly, val)
    cv_pred = fc.cross_val()
    base_pred = starter_baseline(outlets, pairs, val)
    simple_pred = simple_rule_cv(fc, val)
    y = val["units_per_month"].to_numpy()
    test_pred, _ = fc.predict(test)
    fcst = test[["outlet_id", "sku_id"]].copy()
    fcst["units_per_month"] = np.round(test_pred, 2)
    fcst.to_csv(SUB / "forecast.csv", index=False)
    all_pairs = pd.MultiIndex.from_product([outlets["outlet_id"], skus["sku_id"]],
                                           names=["outlet_id", "sku_id"]).to_frame(index=False)
    all_pred, _ = fc.predict(all_pairs)
    print(f"[{time.time() - t0:5.0f} с] прогноз готов: ошибка на val {metrics(cv_pred, y)['ошибка в разах']} раза")

    # 3. Категории
    ctx = fc.ctx
    pot_cv = potentials(ctx, all_pairs, all_pred, val, val_pred=cv_pred)
    cat_k = {k: round(category_error(pot_cv, assign(pot_cv, outlets, k), val, cv_pred), 2) for k in (3, 4, 5, 6)}
    type_lbl = pd.Series(np.where(pot_cv["outlet_id"].map(outlets.set_index("outlet_id")["is_key_account"]) == 1, "KA",
                                  pot_cv["outlet_id"].map(outlets.set_index("outlet_id")["type"])))
    cat_type = round(category_error(pot_cv, type_lbl, val, cv_pred), 2)
    pot = potentials(ctx, all_pairs, all_pred, val)
    letter = assign(pot, outlets, 5)
    port = portraits(pot, letter, ctx, outlets, skus)
    cats = pot[["outlet_id", "sku_id"]].copy()
    cats["category"] = pot["sku_id"] + "-" + letter.to_numpy()
    cats.to_csv(SUB / "categories.csv", index=False)
    port.to_csv(REP / "category_portraits.csv", index=False, encoding="utf-8-sig")
    print(f"[{time.time() - t0:5.0f} с] категории готовы")

    # 3б. Устойчивость категорий: всё заново без последнего месяца истории
    import stability
    stab, stab_grp, stab_why = stability.run(DATA, CLEAN, outlets, skus, val, pot, letter)
    stab_grp.to_csv(REP / "category_stability_by_group.csv", index=False, encoding="utf-8-sig")
    stab_why.to_csv(REP / "category_stability_reasons.csv", index=False, encoding="utf-8-sig")
    print(f"[{time.time() - t0:5.0f} с] устойчивость категорий: сменили {stab['changed_share']:.1%} пар")

    # 4. План
    grp = val["sku_id"].map(skus.set_index("sku_id")["group"]).to_numpy()
    rq = residual_quantiles(np.log1p(cv_pred), np.log1p(y), grp)
    plan, cand = build(ctx, outlets, skus, val, all_pairs, all_pred, rq, letter, port, pot)
    plan_out = plan[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason"]]
    plan_out.to_csv(SUB / "plan.csv", index=False)
    sel = selection_check(val, cv_pred, base_pred, rq, outlets, skus)
    summaries(plan, outlets, skus, reps, REP)
    print(f"[{time.time() - t0:5.0f} с] план готов")

    # 4б. Пары товаров
    part = partners(ctx, skus)
    aud, aud_sku = audience_effect(ctx, val, part)
    halo = halo_effect(ctx, monthly, part, skus)
    bp = bundles(plan[plan["action"] == "new"], part)
    bo = bundle_opportunities(cand, part)
    names = skus.set_index("sku_id")["name"]
    part.to_csv(REP / "product_pairs.csv", index=False, encoding="utf-8-sig")
    bo.assign(товар_1=bo["sku_a"].map(names), товар_2=bo["sku_b"].map(names)).to_csv(
        REP / "bundle_opportunities.csv", index=False, encoding="utf-8-sig")
    print(f"[{time.time() - t0:5.0f} с] пары товаров готовы")

    # 5. Метрики и method.md
    preds = {"базовое": base_pred, "простое правило": simple_pred, "наша модель": cv_pred}
    overall = pd.DataFrame({k: metrics(p, y) for k, p in preds.items()}).T.reset_index().rename(columns={"index": "решение"})
    bd = breakdown(val, outlets, skus, preds)
    bd.to_csv(REP / "val_errors_breakdown.csv", index=False, encoding="utf-8-sig")
    overall.to_csv(REP / "val_errors_overall.csv", index=False, encoding="utf-8-sig")

    F = fc.Fv
    ka = (F["cat"] == "сеть (KA)").to_numpy()
    yl = np.log1p(y)
    v = val.copy(); v["pred"] = cv_pred
    v["ae"] = np.abs(np.log1p(cv_pred) - yl)
    o = outlets.set_index("outlet_id"); s = skus.set_index("sku_id")
    misses = []
    for x in v.nlargest(3, "ae").itertuples():
        misses.append(f"- {o.at[x.outlet_id, 'type']} {x.outlet_id}, «{s.at[x.sku_id, 'name']}»: прогноз {x.pred:.1f}, факт {x.units_per_month:.1f} шт/мес")
    grp_v = v["sku_id"].map(s["group"])
    new_mask = v["outlet_id"].map(o["opened_at"].notna()).to_numpy()
    dns_ours, dns_starter, dns_pause = dns_backtest(CLEAN)
    sku_ex = "S19"
    pe = port[port["sku_id"] == sku_ex].copy()
    pe["пример точки"] = [f"{e} ({o.at[e, 'type']}, {o.at[e, 'locality']})" for e in pe["example_outlet"]]
    cat_example = md_table(pe[["category", "outlets", "median_units", "пример точки", "portrait"]]
                           .rename(columns={"category": "категория", "outlets": "точек", "median_units": "шт/мес (медиана)",
                                            "portrait": "портрет"}))
    sel_df = pd.DataFrame(sel).T.reset_index().rename(columns={"index": "как выбираем постановки (на val)"})
    for c in ["реальные тенге", "заморожено тенге"]:
        sel_df[c] = sel_df[c].map(lambda x: f"{x / 1e6:.1f} млн")
    info = {
        "clean": cl,
        "cat_sku_name": s.at[sku_ex, "name"],
        "cat_example": cat_example,
        "cat_k": ", ".join(f"{k} кат. — {e}" for k, e in cat_k.items()) + f"; по типу точки (как в базовом) — {cat_type}",
        "overall": md_table(overall),
        "breakdown": md_table(bd),
        "bias_single": float(np.exp(np.mean((F["s1_season"] - yl)[~ka]))),
        "bias_ka": float(np.exp(np.mean((F["s1_season"] - yl)[ka]))),
        "base_pf": metrics(base_pred, y)["прогноз / факт"],
        "ours_pf": metrics(cv_pred, y)["прогноз / факт"],
        "new_err": err_x(cv_pred[new_mask], y[new_mask]), "old_err": err_x(cv_pred[~new_mask], y[~new_mask]),
        "dns_ours": dns_ours, "dns_starter": dns_starter, "dns_pause": dns_pause,
        "misses": "\n".join(misses),
        "pets_err": err_x(cv_pred[grp_v == "Корма для животных"], y[grp_v == "Корма для животных"]),
        "other_err": err_x(cv_pred[grp_v != "Корма для животных"], y[grp_v != "Корма для животных"]),
        "base_err": err_x(base_pred, y), "simple_err": err_x(simple_pred, y), "ours_err": err_x(cv_pred, y),
        "ml_gain": 1 - np.log(err_x(cv_pred, y)) / np.log(err_x(simple_pred, y)),
        "selection": md_table(sel_df),
        "aud": aud, "halo": halo, "n_bundles": len(bp),
        "pair_example": part[(part["sku_id"] == "S02") & (part["rank"] == 1)].iloc[0].to_dict(),
    }
    write_method(SUB / "method.md", info)
    with open(SUB / "method.md", "a", encoding="utf-8") as fh:
        top = stab_why.iloc[0] if len(stab_why) else None
        fh.write(
            f"\n**Дополнительно: устойчивость категорий.** Пересчитали всё (очистку, модель, категории) по истории до 31.10 "
            f"и сравнили с полной историей. Категорию сменили {format(stab['changed'], ',').replace(',', ' ')} из {format(stab['pairs'], ',').replace(',', ' ')} пар "
            f"({stab['changed_share']:.1%}); из них {stab['one_step_share_of_changed']:.0%} — на одну ступень "
            f"(соседи по границе), на 2+ ступени — {format(stab['two_plus'], ',').replace(',', ' ')} пар; из A–B в D–E и обратно — {format(stab['ab_to_de'], ',').replace(',', ' ')}. "
            + (f"Главная причина: {top['причина']} ({top['доля']:.0%} смен). " if top is not None else "")
            + "Вывод: категории можно пересчитывать раз в месяц — точки двигаются в основном на соседнюю ступень.\n"
        )

    # 6. Данные для сайта
    season = ctx.sidx.loc[["2026-01", "2026-02"]].mean().groupby(skus.set_index("sku_id")["group"]).mean().round(2)
    meta = {
        "overall": overall, "breakdown": bd, "selection": sel, "cat_k": cat_k, "cat_type": cat_type,
        "clean": cl, "dns": {"ours": dns_ours, "starter": dns_starter, "pause": dns_pause},
        "pairs_audience": aud, "pairs_by_sku": aud_sku, "pairs_halo": halo,
        "bias_single": info["bias_single"], "bias_ka": info["bias_ka"], "season_jan_feb": season.to_dict(),
        "misses": misses, "pets_err": info["pets_err"], "other_err": info["other_err"],
        "stability": stab, "stability_by_group": stab_grp.to_dict("records"), "stability_reasons": stab_why.to_dict("records"),
        "team_models": {"решение 2 (линейная модель)": 1.70, "решение 1 (Ridge + RandomForest)": 1.67,
                        "итоговое (двухступенчатый бустинг)": round(info["ours_err"], 2)},
    }
    export(APP, DATA, pot, letter, plan, cand, port, part, bp, bo, meta, ctx, val)
    print(f"[{time.time() - t0:5.0f} с] данные для сайта готовы")

    # 7. Проверка формата
    assert len(fcst) == len(test) and fcst["units_per_month"].ge(0).all() and fcst["units_per_month"].notna().all()
    assert plan_out["action"].isin(["current", "new", "do_not_sell"]).all()
    assert plan_out[plan_out["action"] == "new"].groupby("rep_id").size().max() <= MAX_NEW_PER_REP
    nw = plan_out[plan_out["action"] == "new"]
    assert not set(zip(nw.outlet_id, nw.sku_id)) & set(zip(val.outlet_id, val.sku_id))
    assert (nw["rep_id"] == nw["outlet_id"].map(o["rep_id"])).all()
    assert cats.groupby("sku_id")["category"].nunique().max() <= 6
    print(f"[{time.time() - t0:5.0f} с] готово: {sorted(p.name for p in SUB.iterdir())}")


def dns_backtest(clean_dir):
    """Проверка правил «сюда не продавать» на истории: срез, потом смотрим 60 дней вперёд."""
    from plan import STALE_DAYS
    s = pd.read_csv(clean_dir / "shipments_clean.csv", usecols=["date", "outlet_id", "sku_id", "doc_type", "units"],
                    parse_dates=["date"])
    s = s[(s["doc_type"] == "отгрузка") & (s["units"] > 0)].drop_duplicates(["outlet_id", "sku_id", "date"])
    ours, starter, pause = [], [], []
    for cut in ["2026-07-31", "2026-08-29", "2026-09-30"]:
        C = pd.Timestamp(cut)
        x = s[s["date"] <= C]
        g = x.groupby(["outlet_id", "sku_id"])["date"]
        st = pd.DataFrame({"first": g.min(), "last": g.max(), "n": g.size()})
        after = s[(s["date"] > C) & (s["date"] <= C + pd.Timedelta(days=60))].groupby(["outlet_id", "sku_id"]).size()
        alive = st.index.isin(after.index)
        f1 = ((st["n"] == 1) & ((C - st["first"]).dt.days > STALE_DAYS)).to_numpy()
        f2 = ((C - st["last"]).dt.days > 70).to_numpy()
        gap = x.sort_values("date").assign(d=g.diff().dt.days).groupby(["outlet_id", "sku_id"])["d"].median()
        since = (C - st["last"]).dt.days
        f3 = ((st["n"] >= 2) & (since > np.maximum(3 * gap.reindex(st.index), 42))).to_numpy()
        ours.append((f1 & alive).sum() / f1.sum()); starter.append((f2 & alive).sum() / f2.sum())
        pause.append((f3 & alive).sum() / f3.sum())
    rng = lambda a: f"{min(a):.0%}–{max(a):.0%}"
    return rng(ours), rng(starter), rng(pause)


if __name__ == "__main__":
    main()
