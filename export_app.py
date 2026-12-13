"""Данные для сайта (app/): всё уже посчитано, сайт только показывает. Модель на сайте не обучается."""
import json
import shutil

import numpy as np
import pandas as pd


def bundle_opportunities(cand, part, per_rep=10, p_min=0.6):
    """Пары товаров, которых ещё нет в точке, и оба по прогнозу окупаются: предложить пакетом."""
    good = cand[(cand["p_ok"] >= p_min) & (cand["ev"] > 0)][["outlet_id", "sku_id", "rep_id", "pred", "price_kzt", "p_ok"]]
    pp = part[["sku_id", "partner_id", "link"]]
    m = good.merge(pp, on="sku_id").merge(
        good.rename(columns={"sku_id": "partner_id", "pred": "pred_b", "price_kzt": "price_b", "p_ok": "p_ok_b"})
        [["outlet_id", "partner_id", "pred_b", "price_b", "p_ok_b"]], on=["outlet_id", "partner_id"])
    m = m[m["sku_id"] < m["partner_id"]].copy()          # каждую пару один раз
    m["amount_kzt"] = (m["pred"] * m["price_kzt"] + m["pred_b"] * m["price_b"]).round()
    m["units"] = (m["pred"] + m["pred_b"]).round(1)
    m["p_both"] = (m["p_ok"] * m["p_ok_b"]).round(2)
    m = m.sort_values("amount_kzt", ascending=False).groupby("rep_id").head(per_rep)
    return m.rename(columns={"sku_id": "sku_a", "partner_id": "sku_b"})[
        ["rep_id", "outlet_id", "sku_a", "sku_b", "link", "units", "amount_kzt", "p_both"]]


def export(app_dir, data_dir, pot, letter, plan, cand, port, part, bundles_plan, bundle_opps, meta, ctx, val):
    d = app_dir / "data"
    d.mkdir(parents=True, exist_ok=True)
    for f in ("outlets.csv", "skus.csv", "reps.csv"):
        (d / f).unlink(missing_ok=True)
        shutil.copyfile(data_dir / f, d / f)
    pr = pot[["outlet_id", "sku_id", "potential", "forecast", "source"]].copy()
    pr["category"] = letter.to_numpy()
    c = cand.set_index(["outlet_id", "sku_id"])[["p_ok", "ev"]]
    pr = pr.join(c, on=["outlet_id", "sku_id"])
    pr["potential"] = pr["potential"].round(2); pr["forecast"] = pr["forecast"].round(2)
    pr["p_ok"] = pr["p_ok"].round(3); pr["ev"] = pr["ev"].round(0)
    key = list(zip(pr["outlet_id"], pr["sku_id"]))
    stocked = set(zip(ctx.st["outlet_id"], ctx.st["sku_id"]))
    failed = set(zip(ctx.pairs.loc[ctx.pairs["failed"], "outlet_id"], ctx.pairs.loc[ctx.pairs["failed"], "sku_id"]))
    vset = set(zip(val["outlet_id"], val["sku_id"]))
    pr["status"] = ["стоит" if k in stocked else "завезли и не пошло" if k in failed else "val" if k in vset else "нет товара"
                    for k in key]
    pr.to_csv(d / "pairs.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pl = plan[["rep_id", "outlet_id", "sku_id", "action", "units", "amount_kzt", "kg", "reason", "p_ok", "frozen_kzt"]]
    pl.to_csv(d / "plan.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    port.to_csv(d / "portraits.csv", index=False)
    part.to_csv(d / "partners.csv", index=False)
    bundles_plan.to_csv(d / "bundles_plan.csv", index=False)
    bundle_opps.to_csv(d / "bundle_opps.csv", index=False)
    (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1, default=_conv), encoding="utf-8")


def _conv(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, pd.DataFrame):
        return x.to_dict(orient="records")
    raise TypeError(type(x))
