"""Устойчивость категорий: пересчитываем всё без последнего месяца истории и сравниваем.

Обрезаем отгрузки по 31.10.2026, заново чистим, учим модель и режем точки на категории A–E — ровно так же,
как в основном расчёте. Потом сравниваем с категориями по полной истории (по 29.11.2026):
сколько пар «точка × товар» сменили категорию, на сколько ступеней и почему.

Код читает только папку DATA; урезанную копию отгрузок пишет в свою папку clean/cut/.
"""
import numpy as np
import pandas as pd

import clean
import features
from categories import potentials, assign

CUT = pd.Timestamp("2026-10-31")
ORDER = {l: i for i, l in enumerate("ABCDE")}


def _cut_pipeline(DATA, CLEAN, outlets, skus, val):
    from forecast import Forecaster
    work = CLEAN / "cut"
    data_cut = work / "data"
    data_cut.mkdir(parents=True, exist_ok=True)
    sh = pd.read_csv(clean.shipments_file(DATA))
    sh[pd.to_datetime(sh["date"]) <= CUT].to_csv(data_cut / "shipments.csv", index=False)
    pd.read_csv(DATA / "skus.csv").to_csv(data_cut / "skus.csv", index=False)

    saved = (clean.HIST_END, features.HIST_END, features.MONTHS)
    clean.HIST_END = CUT
    features.HIST_END = CUT
    features.MONTHS = [str(p) for p in pd.period_range("2025-12", "2026-10", freq="M")]
    try:
        clean.main(data_cut, work, verbose=False)
        pairs = pd.read_csv(work / "pairs_stats.csv")
        monthly = pd.read_csv(work / "monthly_clean.csv")
        monthly = monthly[monthly["month"].isin(features.MONTHS)]
        fc = Forecaster(outlets, skus, pairs, monthly, val)
        all_pairs = pd.MultiIndex.from_product([outlets["outlet_id"], skus["sku_id"]],
                                               names=["outlet_id", "sku_id"]).to_frame(index=False)
        pred, _ = fc.predict(all_pairs)
        pot = potentials(fc.ctx, all_pairs, pred, val)
        letter = assign(pot, outlets, 5)
    finally:
        clean.HIST_END, features.HIST_END, features.MONTHS = saved
    return pot, letter


def run(DATA, CLEAN, outlets, skus, val, pot_full, letter_full):
    """Возвращает (сводка dict, таблица по группам, таблица причин)."""
    pot_cut, letter_cut = _cut_pipeline(DATA, CLEAN, outlets, skus, val)
    d = pot_full[["outlet_id", "sku_id", "potential", "source"]].copy()
    d["full"] = letter_full.to_numpy()
    cut = pot_cut[["outlet_id", "sku_id", "potential", "source"]].rename(
        columns={"potential": "potential_cut", "source": "source_cut"})
    cut["cut"] = letter_cut.to_numpy()
    d = d.merge(cut, on=["outlet_id", "sku_id"])
    d = d[d["full"] != "KA"].copy()                      # сети — своя категория, она не меняется
    d["group"] = d["sku_id"].map(skus.set_index("sku_id")["group"])
    d["steps"] = (d["full"].map(ORDER) - d["cut"].map(ORDER)).abs()
    d["changed"] = d["steps"] > 0

    # почему сменилась категория
    why = np.select(
        [d["source_cut"].eq("прогноз") & d["source"].eq("факт"),
         d["source_cut"].eq("факт") & d["source"].eq("факт"),
         d["source_cut"].eq("прогноз") & d["source"].eq("прогноз")],
        ["товар встал в точку или набрал 3 месяца истории: прогноз заменили фактом",
         "товар стоит: продажи ноября сдвинули фактический темп",
         "товара нет: прогноз сдвинулся, потому что модель увидела ещё месяц"],
        default="прочее (проверочные пары и т. п.)")
    d["why"] = why

    ch = d[d["changed"]]
    summary = {
        "pairs": int(len(d)),
        "changed": int(len(ch)),
        "changed_share": float(d["changed"].mean()),
        "one_step_share_of_changed": float((ch["steps"] == 1).mean()) if len(ch) else 0.0,
        "two_plus": int((d["steps"] >= 2).sum()),
        "outlets_any_change": int(ch["outlet_id"].nunique()),
        "outlets_total": int(d["outlet_id"].nunique()),
        "ab_to_de": int((d["full"].isin(["A", "B"]) & d["cut"].isin(["D", "E"])
                         | d["full"].isin(["D", "E"]) & d["cut"].isin(["A", "B"])).sum()),
    }
    by_group = (d.groupby("group").agg(пар=("changed", "size"), сменили=("changed", "sum"),
                                        доля=("changed", "mean"), на_2_и_больше=("steps", lambda s: int((s >= 2).sum())))
                .reset_index().rename(columns={"group": "группа"}))
    reasons = (ch.groupby("why").size().rename("пар").reset_index().rename(columns={"why": "причина"})
               .sort_values("пар", ascending=False))
    reasons["доля"] = reasons["пар"] / max(len(ch), 1)
    return summary, by_group, reasons
