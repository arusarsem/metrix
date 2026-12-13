"""Данные для дашборда в Power BI: один Excel, каждый лист — готовая таблица.

Запуск после run.py:  python export_powerbi.py   (нужен пакет openpyxl: pip install openpyxl)
Результат: powerbi/metrix_powerbi.xlsx. Как собрать дашборд — powerbi/README.md.
"""
import json
from pathlib import Path

import pandas as pd

DATA = Path("data")
SUB, REP, APP = Path("submission"), Path("reports"), Path("app/data")
OUT = Path("powerbi")
ACTION = {"current": "уже берут", "new": "новая постановка", "do_not_sell": "не продавать"}


def main():
    OUT.mkdir(exist_ok=True)
    outlets = pd.read_csv(DATA / "outlets.csv")
    skus = pd.read_csv(DATA / "skus.csv")
    reps = pd.read_csv(DATA / "reps.csv")
    plan = pd.read_csv(APP / "plan.csv.gz")
    meta = json.loads((APP / "meta.json").read_text(encoding="utf-8"))
    cats = pd.read_csv(SUB / "categories.csv")

    p = (plan.merge(reps, on="rep_id")
             .merge(outlets[["outlet_id", "type", "district", "locality", "is_key_account"]], on="outlet_id")
             .merge(skus[["sku_id", "name", "group", "price_kzt", "min_pack"]], on="sku_id")
             .merge(cats, on=["outlet_id", "sku_id"], how="left"))
    p["категория"] = p["category"].str.split("-").str[-1]
    p["действие"] = p["action"].map(ACTION)
    p["вид «не продавать»"] = (p["reason"].str.startswith("Завезли").map({True: "товар без движения", False: "не ставить"})
                               .where(p["action"] == "do_not_sell"))
    plan_t = p.rename(columns={
        "supervisor_id": "супервайзер", "rep_id": "ТП код", "rep_name": "ТП", "outlet_id": "точка", "type": "тип точки",
        "district": "район", "locality": "местность", "is_key_account": "сеть", "sku_id": "товар код", "name": "товар",
        "group": "группа", "units": "шт в месяц", "amount_kzt": "тенге в месяц", "kg": "кг в месяц",
        "p_ok": "шанс продать партию", "frozen_kzt": "заморожено тенге", "reason": "почему",
        "price_kzt": "цена", "min_pack": "партия шт"})[
        ["супервайзер", "ТП", "ТП код", "точка", "тип точки", "район", "местность", "сеть", "товар", "товар код", "группа",
         "категория", "действие", "вид «не продавать»", "шт в месяц", "тенге в месяц", "кг в месяц",
         "шанс продать партию", "заморожено тенге", "цена", "партия шт", "почему"]]

    errors = pd.DataFrame(meta["breakdown"]).rename(columns={"разрез": "разрез", "значение": "значение"})
    errors_long = errors.melt(id_vars=["разрез", "значение", "пар"], var_name="решение", value_name="ошибка в разах")
    overall = pd.DataFrame(meta["overall"])
    sel = pd.DataFrame(meta["selection"]).T.reset_index().rename(columns={"index": "как выбираем"})
    port = pd.read_csv(REP / "category_portraits.csv")
    stab = pd.read_csv(REP / "category_stability_by_group.csv")
    stab_why = pd.read_csv(REP / "category_stability_reasons.csv")

    with pd.ExcelWriter(OUT / "metrix_powerbi.xlsx", engine="openpyxl") as xw:
        plan_t.to_excel(xw, sheet_name="План", index=False)
        errors_long.to_excel(xw, sheet_name="Ошибка по разрезам", index=False)
        overall.to_excel(xw, sheet_name="Ошибка в целом", index=False)
        sel.to_excel(xw, sheet_name="Отбор постановок", index=False)
        port.to_excel(xw, sheet_name="Категории", index=False)
        stab.to_excel(xw, sheet_name="Устойчивость", index=False)
        stab_why.to_excel(xw, sheet_name="Устойчивость причины", index=False)
    print(f"готово: {OUT / 'metrix_powerbi.xlsx'} — {len(plan_t):,} строк плана".replace(",", " "))


if __name__ == "__main__":
    main()
