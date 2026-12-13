"""Очистка отгрузок для кейса metrix.

Запуск:  python clean.py
Путь к данным задаётся в одном месте — переменная DATA ниже.
Результат — папка clean/:
  shipments_clean.csv  — все строки после очистки, с колонкой fix (что исправлено)
  monthly_clean.csv    — те же отгрузки по месяцам: точка × товар × месяц
  pairs_stats.csv      — сводка по каждой паре «точка × товар»: объём в месяц, ритм заказов, давность
  cleaning_report.md   — что нашли и что сделали, простыми словами
"""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path("data")          # <- единственное место, где задан путь к данным
OUT = Path("clean")
HIST_END = pd.Timestamp("2026-11-29")
DISC_OK = (0.93, 1.0)        # нормальная скидка: сумма / (штуки × цена) лежит в этих пределах


def implied_units(amount, price, pack):
    """Сколько штук должно было быть, судя по сумме в тенге.
    Перебираем кратные минимальной партии и берём то, при котором скидка попадает в норму."""
    amount, price, pack = abs(amount), price, pack
    base = amount / price                       # штуки без скидки (нижняя граница)
    lo, hi = base / DISC_OK[1], base / DISC_OK[0]
    k_lo, k_hi = int(np.ceil(lo / pack - 1e-9)), int(np.floor(hi / pack + 1e-9))
    if k_hi >= k_lo and k_hi >= 1:
        cands = np.arange(max(k_lo, 1), k_hi + 1) * pack
        mid = base / 0.965                      # медианная скидка
        return int(cands[np.argmin(np.abs(cands - mid))])
    return int(max(1, round(base / 0.965)))     # не кратно партии — просто по сумме


def shipments_file(data_dir):
    """data/shipments.csv; в репозитории он лежит сжатым (shipments.csv.gz), pandas читает оба."""
    p = data_dir / "shipments.csv"
    return p if p.exists() else data_dir / "shipments.csv.gz"


def main(DATA=DATA, OUT=OUT, verbose=True):
    skus = pd.read_csv(DATA / "skus.csv")
    raw = pd.read_csv(shipments_file(DATA))
    sh = raw.merge(skus[["sku_id", "price_kzt", "min_pack"]], on="sku_id", how="left")
    n0 = len(sh)
    report = {}

    # 1. Полные дубли строк — одна и та же строка документа загружена дважды
    key = ["doc_id", "date", "outlet_id", "sku_id", "doc_type", "units", "amount_kzt"]
    report["dup"] = int(sh.duplicated(key).sum())
    sh = sh.drop_duplicates(key).reset_index(drop=True)

    # 2–4. Штуки не сходятся с суммой в тенге: лишняя цифра, потерянная цифра, ноль.
    #      Сумма в тенге во всех таких строках правдоподобна — восстанавливаем штуки по ней.
    #      Возвраты не трогаем: их возвращают поштучно, правило «кратно партии» к ним не подходит.
    #      Пустые возвраты (0 штук и 0 тенге) удаляем.
    empty_ret = (sh["doc_type"] == "возврат") & (sh["units"] == 0) & (sh["amount_kzt"] == 0)
    report["empty_ret"] = int(empty_ret.sum())
    sh = sh[~empty_ret].reset_index(drop=True)
    is_ship = sh["doc_type"] == "отгрузка"
    sign = np.ones(len(sh), dtype=int)
    disc = sh["amount_kzt"].abs() / (sh["units"].abs().replace(0, np.nan) * sh["price_kzt"])
    zero = is_ship & (sh["units"] == 0)
    too_big = is_ship & (disc < 0.5)     # штук ~в 10 раз больше, чем оплачено: приписали лишнюю цифру
    too_small = is_ship & (disc > 1.5)   # штук ~в 10 раз меньше: потеряли цифру
    bad = zero | too_big | too_small
    sh["fix"] = ""
    sh.loc[zero, "fix"] = "штуки = 0, восстановлены по сумме"
    sh.loc[too_big, "fix"] = "лишняя цифра в штуках, восстановлены по сумме"
    sh.loc[too_small, "fix"] = "потеряна цифра в штуках, восстановлены по сумме"
    sh["units_raw"] = sh["units"]
    fixed = [implied_units(a, p, k) for a, p, k in
             zip(sh.loc[bad, "amount_kzt"], sh.loc[bad, "price_kzt"], sh.loc[bad, "min_pack"])]
    sh.loc[bad, "units"] = np.array(fixed) * sign[bad.to_numpy()]
    report["zero"], report["big"], report["small"] = int(zero.sum()), int(too_big.sum()), int(too_small.sum())

    # Самопроверка метода восстановления: на заведомо нормальных строках он должен вернуть исходные штуки
    good = sh[~bad & (sh["doc_type"] == "отгрузка")].sample(20000, random_state=42)
    rec = np.array([implied_units(a, p, k) for a, p, k in zip(good["amount_kzt"], good["price_kzt"], good["min_pack"])])
    report["recover_acc"] = float((rec == good["units"].to_numpy()).mean())

    # 5. Возвраты: оставляем, но считаем отдельно — это сигнал «товар не пошёл»
    report["returns"] = int((sh["doc_type"] == "возврат").sum())

    sh["date"] = pd.to_datetime(sh["date"])
    sh["month"] = sh["date"].dt.to_period("M").astype(str)
    OUT.mkdir(exist_ok=True)
    cols = ["doc_id", "date", "month", "outlet_id", "sku_id", "doc_type", "units", "units_raw", "amount_kzt", "fix"]
    sh[cols].to_csv(OUT / "shipments_clean.csv", index=False, date_format="%Y-%m-%d")

    # По месяцам: отгрузки и возвраты отдельно
    is_ret = sh["doc_type"] == "возврат"
    m = (sh.assign(shipped=np.where(is_ret, 0, sh["units"]), returned=np.where(is_ret, -sh["units"], 0),
                   amount=sh["amount_kzt"])
         .groupby(["outlet_id", "sku_id", "month"])[["shipped", "returned", "amount"]].sum().reset_index())
    m.to_csv(OUT / "monthly_clean.csv", index=False)

    # Сводка по паре «точка × товар»
    s = sh[~is_ret & (sh["units"] > 0)]
    g = s.groupby(["outlet_id", "sku_id"])
    ps = pd.DataFrame({
        "first": g["date"].min(), "last": g["date"].max(), "n_ship": g["date"].nunique(),
        "units_shipped": g["units"].sum(), "amount_kzt": g["amount_kzt"].sum(),
    })
    ret = sh[is_ret].groupby(["outlet_id", "sku_id"])["units"].sum().abs()
    ps["units_returned"] = ret.reindex(ps.index).fillna(0)
    # Как в стартовом ноутбуке: календарные месяцы с первой отгрузки до конца истории
    ps["months_active"] = ((HIST_END.year - ps["first"].dt.year) * 12 + (HIST_END.month - ps["first"].dt.month) + 1).clip(lower=1)
    ps["units_per_month"] = ((ps["units_shipped"] - ps["units_returned"]).clip(lower=0) / ps["months_active"]).round(2)
    # Ритм заказов: медианный промежуток между отгрузками этой пары
    gaps = (s.sort_values("date").drop_duplicates(["outlet_id", "sku_id", "date"])
            .groupby(["outlet_id", "sku_id"])["date"].diff().dt.days)
    ps["median_gap_days"] = gaps.groupby([s.sort_values("date").drop_duplicates(["outlet_id", "sku_id", "date"])["outlet_id"],
                                          s.sort_values("date").drop_duplicates(["outlet_id", "sku_id", "date"])["sku_id"]]).median()
    ps["days_since_last"] = (HIST_END - ps["last"]).dt.days
    # Во сколько раз пауза дольше обычного ритма этой пары (>3 — подозрение, что товар встал)
    ps["overdue_ratio"] = (ps["days_since_last"] / ps["median_gap_days"]).round(2)
    ps = ps.reset_index()
    ps.to_csv(OUT / "pairs_stats.csv", index=False, date_format="%Y-%m-%d")

    report.update(n_raw=n0, n_clean=len(sh), pairs=len(ps),
                  pairs_one_ship=int((ps["n_ship"] == 1).sum()),
                  pairs_overdue=int((ps["overdue_ratio"] > 3).sum()))
    write_report(report, OUT)
    if verbose:
        print(open(OUT / "cleaning_report.md", encoding="utf-8").read())
    return report


def write_report(r, OUT=OUT):
    txt = f"""# Очистка отгрузок

Было строк: {r['n_raw']:,}. Стало: {r['n_clean']:,}.

| Проблема | Строк | Что сделали |
| --- | ---: | --- |
| Полный дубль строки документа | {r['dup']:,} | удалили копию |
| В штуках лишняя цифра (242 вместо 24): штук ~в 10 раз больше, чем оплачено | {r['big']:,} | восстановили штуки по сумме в тенге |
| В штуках потеряна цифра (2 вместо 24): штук ~в 10 раз меньше | {r['small']:,} | восстановили штуки по сумме в тенге |
| Штуки = 0, а сумма есть | {r['zero']:,} | восстановили штуки по сумме в тенге |
| Пустой возврат: 0 штук и 0 тенге | {r['empty_ret']:,} | удалили |
| Возвраты | {r['returns']:,} | оставили как есть, считаем отдельно: возврат — сигнал «товар не пошёл» |

**Как восстанавливаем штуки.** Сумма в тенге в ошибочных строках правдоподобна, сломано только количество.
Делим сумму на цену и подбираем ближайшее кратное минимальной партии, при котором скидка
попадает в обычные 0–7%. Проверка: на {20000:,} нормальных строках метод возвращает исходное
количество в {r['recover_acc']:.1%} случаев.

**Что не трогали.** Очень крупные, но согласованные с суммой заказы (сети, супермаркеты) — это
настоящие продажи, а не ошибки.

**Сводка по парам «точка × товар»** ({r['pairs']:,} пар):
- {r['pairs_one_ship']:,} пар с одной отгрузкой за год — товар завезли и не дозаказали;
- {r['pairs_overdue']:,} пар, где пауза после последней отгрузки в 3+ раза дольше обычного ритма этой точки —
  кандидаты в «сюда не продавать». Ритм у каждой точки свой (раз в 1–3 недели), поэтому смотрим
  на паузу относительно её ритма, а не на фиксированные «10 недель».
"""
    (OUT / "cleaning_report.md").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
