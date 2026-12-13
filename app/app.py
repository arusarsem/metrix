"""metrix · куда поставить товар — сайт для дистрибьютора, супервайзера и торгового представителя (ТП).

Показывает готовые результаты расчёта (python run.py пишет их в app/data/).
Модель здесь не обучается, поэтому сайт открывается за секунды.
Запуск локально:  streamlit run app.py
"""
import html
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
DATA = HERE / "data"
st.set_page_config(page_title="metrix · куда поставить товар", page_icon="📦", layout="wide",
                   initial_sidebar_state="expanded")

INK, PAPER, SAND, ORANGE, RUST, BLUE = "#14151B", "#FFFFFF", "#F4F5F8", "#E8765A", "#C2410C", "#2343F2"
CAT_NAMES = {"A": "A — лучшие 20%", "B": "B — сильные", "C": "C — средние", "D": "D — слабые",
             "E": "E — худшие 20%", "KA": "KA — сети"}
COLS = {"outlet_id": "точка", "type": "тип", "name": "товар", "units": "шт/мес", "amount_kzt": "₸/мес",
        "kg": "кг/мес", "reason": "почему", "group": "группа", "rep_name": "ТП", "district": "район",
        "p_ok": "шанс продать партию"}

# ---------------- оформление ----------------
st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Onest:wght@400;500;600;700;800&display=swap');
.block-container {{ padding-top:2.2rem; max-width:1400px; }}
.mx, .mx * {{ font-family:'Onest', Arial, sans-serif; box-sizing:border-box; }}
.mx-h {{ font-family:'Onest', Arial, sans-serif !important; }}
.hero {{ background:#EEF1FF; border-radius:20px; padding:34px 40px; margin-bottom:22px; }}
.hero .eb {{ color:{BLUE}; font-size:13px; font-weight:700;  margin-bottom:10px; }}
.hero .tt {{ color:{INK}; font-size:34px; line-height:1.15; font-weight:700; margin:0; }}
.hero .sb {{ color:#4A4F5E; font-size:16px; margin-top:12px; line-height:1.5; }}
.kpis {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(210px, 1fr)); gap:14px; margin:6px 0 26px; }}
.kpi {{ background:{SAND}; border-radius:16px; padding:20px 22px; }}
.kpi .kl {{ font-size:12px; font-weight:700;  color:#6B7080; }}
.kpi .kv {{ font-family:'Onest', Arial, sans-serif; font-size:26px; font-weight:700; color:{INK}; margin:8px 0 4px; }}
.kpi .ks {{ font-size:14px; color:#4A4F5E; }}
.kpi.go {{ background:{BLUE}; }} .kpi.go .kl, .kpi.go .ks {{ color:#DCE2FF; }} .kpi.go .kv {{ color:#FFFFFF; }}
.kpi.stop {{ background:#FFF1EE; }} .kpi.stop .kv {{ color:{RUST}; }}
.sec {{ display:flex; align-items:baseline; gap:14px; margin:30px 0 12px; }}
.sec .st {{ font-family:'Onest', Arial, sans-serif; font-size:21px; font-weight:700; color:{INK}; }}
.sec .ss {{ font-size:14px; color:#6B7080; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(300px, 1fr)); gap:14px; }}
.pc {{ background:#FFFFFF; border:1px solid #E6E8EE; border-radius:16px; padding:18px 20px; display:flex; flex-direction:column; gap:8px; }}
.pc .top {{ display:flex; justify-content:space-between; align-items:center; gap:8px; }}
.pc .where {{ font-size:13px; font-weight:600; color:#4A4F5E; }}
.pc .cat {{ font-size:12px; font-weight:700; color:#FFFFFF; background:{BLUE}; border-radius:999px; padding:3px 10px; white-space:nowrap; }}
.pc .cat.ka {{ background:{INK}; }}
.pc .nm {{ font-size:17px; font-weight:700; color:{INK}; line-height:1.3; }}
.pc .mo {{ font-family:'Onest', Arial, sans-serif; font-size:22px; font-weight:700; color:{BLUE}; }}
.pc .mo span {{ display:block; margin-top:2px; font-family:'Onest', Arial, sans-serif; font-size:14px; font-weight:600; color:#4A4F5E; }}
.bar {{ height:8px; background:#E6E8EE; border-radius:999px; overflow:hidden; }}
.bar i {{ display:block; height:100%; background:{BLUE}; border-radius:999px; }}
.pc .ch {{ font-size:13px; color:#4A4F5E; }}
.pc .why {{ font-size:13px; color:#6B7080; line-height:1.45; border-top:1px solid #EEF0F4; padding-top:8px; }}
.dn {{ display:grid; grid-template-columns:repeat(auto-fill, minmax(420px, 1fr)); gap:10px; }}
.dr {{ background:#FFFFFF; border-left:5px solid {ORANGE}; border-radius:10px; padding:12px 16px; }}
.dr .a {{ font-size:15px; font-weight:700; color:{INK}; }}
.dr .b {{ font-size:13px; color:#4A4F5E; margin-top:3px; line-height:1.45; }}
.dr .f {{ font-size:13px; font-weight:700; color:{RUST}; margin-top:4px; }}
.ins {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(280px, 1fr)); gap:14px; }}
.in {{ background:#FFFFFF; border:1px solid #E6E8EE; border-radius:16px; padding:20px 22px; }}
.in .n {{ font-family:'Onest', Arial, sans-serif; font-size:30px; font-weight:700; color:{RUST}; }}
.in .t {{ font-size:15px; font-weight:700; color:{INK}; margin:6px 0 4px; }}
.in .d {{ font-size:14px; color:#4A4F5E; line-height:1.5; }}
.vs {{ display:grid; grid-template-columns:1fr 1fr; gap:14px; }}
.vs .c {{ border-radius:16px; padding:22px 24px; background:{SAND}; }}
.vs .c.win {{ background:{BLUE}; }}
.vs .c .h {{ font-size:13px; font-weight:700;  color:#6B7080; }}
.vs .c.win .h {{ color:#DCE2FF; }}
.vs .row {{ display:flex; justify-content:space-between; font-size:16px; padding:8px 0; border-bottom:1px solid rgba(94,102,114,.25); color:#4A4F5E; }}
.vs .c.win .row {{ color:#DCE2FF; border-bottom-color:rgba(255,255,255,.25); }}
.vs .row b {{ color:{INK}; }} .vs .c.win .row b {{ color:{PAPER}; }}
.lad {{ display:flex; flex-direction:column; gap:8px; }}
.lad .r {{ display:grid; grid-template-columns:150px 1fr 110px; gap:12px; align-items:center; font-size:14px; color:#4A4F5E; }}
.lad .r b {{ color:{INK}; }}
.lad .t2 {{ height:22px; background:#E6E8EE; border-radius:6px; overflow:hidden; }}
.lad .t2 i {{ display:block; height:100%; background:{BLUE}; }}
.lad .t2 i.ka {{ background:{INK}; }}
.brand {{ font-family:'Onest', Arial, sans-serif; font-size:21px; font-weight:800; color:{INK}; margin:4px 0 2px; }}
.brand-s {{ font-size:13px; color:#6B7080; margin-bottom:8px; }}
</style>""", unsafe_allow_html=True)


@st.cache_data(show_spinner="Загружаю данные…")
def load():
    outlets = pd.read_csv(DATA / "outlets.csv")
    skus = pd.read_csv(DATA / "skus.csv")
    reps = pd.read_csv(DATA / "reps.csv")
    pairs = pd.read_csv(DATA / "pairs.csv.gz")
    plan = pd.read_csv(DATA / "plan.csv.gz")
    port = pd.read_csv(DATA / "portraits.csv")
    part = pd.read_csv(DATA / "partners.csv")
    bp = pd.read_csv(DATA / "bundles_plan.csv")
    bo = pd.read_csv(DATA / "bundle_opps.csv")
    meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
    plan = (plan.merge(skus[["sku_id", "name", "group"]], on="sku_id")
                .merge(outlets[["outlet_id", "type", "district", "locality"]], on="outlet_id")
                .merge(reps, on="rep_id"))
    return outlets, skus, reps, pairs, plan, port, part, bp, bo, meta


outlets, skus, reps, pairs, plan, port, part, bp, bo, meta = load()
names = skus.set_index("sku_id")["name"]
otype = outlets.set_index("outlet_id")["type"]
rep_label = {r.rep_id: f"{r.rep_name} ({r.rep_id})" for r in reps.itertuples()}
sku_label = {s.sku_id: f"{s.name} ({s.sku_id})" for s in skus.itertuples()}


# ---------------- помощники ----------------
def E(x):
    return html.escape(str(x))


def money(x):
    return f"{x:,.0f} ₸".replace(",", " ")


def sp(x):
    return f"{x:,.0f}".replace(",", " ")


def mln(x):
    return f"{x / 1e6:,.1f} млн ₸".replace(",", " ").replace(".", ",")


def tys(x):
    return f"{x / 1e3:,.0f} тыс. ₸".replace(",", " ")


def show(markup):
    st.markdown(f'<div class="mx">{markup}</div>', unsafe_allow_html=True)


def hero(eyebrow, title, sub=""):
    show(f'<div class="hero"><div class="eb">{E(eyebrow)}</div><p class="tt mx-h">{E(title)}</p>'
         + (f'<div class="sb">{E(sub)}</div>' if sub else "") + "</div>")


def kpis(items):
    show('<div class="kpis">' + "".join(
        f'<div class="kpi {tone}"><div class="kl">{E(l)}</div><div class="kv">{E(v)}</div><div class="ks">{E(s)}</div></div>'
        for l, v, s, tone in items) + "</div>")


def section(title, sub=""):
    show(f'<div class="sec"><span class="st">{E(title)}</span><span class="ss">{E(sub)}</span></div>')


def table(df, cols, **kw):
    out = df[cols].rename(columns=COLS)
    fmt = {c: "{:,.0f}" for c in ["₸/мес"] if c in out}
    fmt.update({c: "{:.1f}" for c in ["шт/мес", "кг/мес"] if c in out})
    fmt.update({c: "{:.0%}" for c in ["шанс продать партию"] if c in out})
    st.dataframe(out.style.format(fmt, thousands=" "), hide_index=True, width="stretch", **kw)


def bundle_table(df):
    if df.empty:
        st.caption("Нет пакетов.")
        return
    d = df.copy()
    d["точка"] = d["outlet_id"] + " · " + d["outlet_id"].map(otype)
    d["товар 1"] = d["sku_a"].map(names)
    d["товар 2"] = d["sku_b"].map(names)
    d = d.rename(columns={"link": "связь", "units": "шт/мес", "amount_kzt": "₸/мес"})
    cols = ["точка", "товар 1", "товар 2", "шт/мес", "₸/мес"] + (["p_both"] if "p_both" in d else [])
    st.dataframe(d[cols].rename(columns={"p_both": "шанс окупить оба"})
                 .style.format({"₸/мес": "{:,.0f}", "шт/мес": "{:.0f}", "связь": "{:.2f}",
                                "шанс окупить оба": "{:.0%}"}, thousands=" "),
                 hide_index=True, width="stretch")


def why_short(reason):
    """«Категория KA: похожие точки продают ~56 шт/мес; уже берёт похожий «…»; прогноз …» → категория и короткое «почему»."""
    m = re.match(r"Категория (\w+):\s*(.*)", str(reason))
    cat, rest = (m.group(1), m.group(2)) if m else ("", str(reason))
    parts = [p.strip() for p in rest.split(";") if p.strip() and not p.strip().startswith("прогноз")]
    return cat, " · ".join(parts)


def placement_cards(df):
    cards = []
    for r in df.itertuples():
        cat, why = why_short(r.reason)
        p = 0 if pd.isna(r.p_ok) else int(round(r.p_ok * 100))
        cat_html = f'<span class="cat{" ka" if cat == "KA" else ""}">{"сеть" if cat == "KA" else "категория " + E(cat)}</span>' if cat else ""
        cards.append(
            f'<div class="pc"><div class="top"><span class="where">{E(r.outlet_id)} · {E(r.type)}</span>{cat_html}</div>'
            f'<div class="nm">{E(r.name)}</div>'
            f'<div class="mo">+{E(tys(r.amount_kzt))}<span> в месяц · {sp(r.units)} шт</span></div>'
            f'<div class="bar"><i style="width:{p}%"></i></div>'
            f'<div class="ch">Шанс продать партию за 2 месяца: <b>{p}%</b></div>'
            f'<div class="why">{E(why)}</div></div>')
    show('<div class="grid">' + "".join(cards) + "</div>")


def dns_rows(df):
    rows = []
    for r in df.itertuples():
        f = f'<div class="f">Заморожено {E(money(r.frozen_kzt))}</div>' if pd.notna(r.frozen_kzt) and r.frozen_kzt > 0 else ""
        rows.append(f'<div class="dr"><div class="a">{E(r.name)} → {E(r.outlet_id)} · {E(r.type)}</div>'
                    f'<div class="b">{E(r.reason)}</div>{f}</div>')
    show('<div class="dn">' + "".join(rows) + "</div>")


def rep_sheet(rep_id):
    """Лист ТП на одну страницу A4: открыть в браузере и напечатать (Cmd/Ctrl + P)."""
    p = plan[plan.rep_id == rep_id]
    r = reps.set_index("rep_id").loc[rep_id]
    cur, new, dns = p[p.action == "current"], p[p.action == "new"], p[p.action == "do_not_sell"]
    stale = dns[dns.reason.str.startswith("Завезли")].sort_values("frozen_kzt", ascending=False)
    rows_new = "".join(
        f"<tr><td>☐</td><td>{E(x.outlet_id)}<br><small>{E(x.type)}</small></td><td>{E(x.name)}</td>"
        f"<td class=n>{sp(x.units)}</td><td class=n>{sp(x.amount_kzt)}</td><td class=n>{0 if pd.isna(x.p_ok) else round(x.p_ok * 100)}%</td></tr>"
        for x in new.sort_values("amount_kzt", ascending=False).itertuples())
    rows_dns = "".join(
        f"<tr><td>{E(x.outlet_id)}<br><small>{E(x.type)}</small></td><td>{E(x.name)}</td><td>{E(x.reason)}</td></tr>"
        for x in stale.head(12).itertuples())
    return f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8"><title>План ТП {E(r.rep_name)}</title>
<style>
body{{font-family:Inter,Arial,sans-serif;color:{INK};margin:28px;font-size:12px}}
h1{{font-size:22px;margin:0}} h2{{font-size:14px;margin:18px 0 6px;color:{RUST};text-transform:uppercase;letter-spacing:.06em}}
.k{{display:flex;gap:10px;margin:12px 0}} .k div{{flex:1;background:{SAND};border-radius:8px;padding:8px 10px}}
.k b{{display:block;font-size:16px}} table{{border-collapse:collapse;width:100%}}
th{{text-align:left;border-bottom:2px solid {INK};padding:4px 6px}} td{{border-bottom:1px solid #D8D0C0;padding:4px 6px;vertical-align:top}}
.n{{text-align:right;white-space:nowrap}} small{{color:#5E6672}} @page{{size:A4;margin:12mm}}
</style></head><body>
<h1>План на месяц · {E(r.rep_name)} ({E(rep_id)}), супервайзер {E(r.supervisor_id)}</h1>
<div class="k"><div>Уже берут<b>{E(money(cur.amount_kzt.sum()))}</b>{sp(cur.units.sum())} шт · {sp(cur.kg.sum())} кг</div>
<div>Новые постановки<b>+{E(money(new.amount_kzt.sum()))}</b>{len(new)} постановок · {sp(new.units.sum())} шт</div>
<div>Не довозить<b>{len(stale)} пар</b>заморожено {E(money(stale.frozen_kzt.sum()))}</div></div>
<h2>Поставить</h2><table><tr><th></th><th>Точка</th><th>Товар</th><th class=n>шт/мес</th><th class=n>₸/мес</th><th class=n>шанс</th></tr>{rows_new}</table>
<h2>Не довозить — товар лежит</h2><table><tr><th>Точка</th><th>Товар</th><th>Почему</th></tr>{rows_dns}</table>
<p><small>metrix · прогноз на январь–февраль; «шанс» — вероятность продать минимальную партию за 2 месяца.</small></p>
</body></html>"""


# ---------------- План ТП ----------------
def page_rep():
    rep_id = st.selectbox("Торговый представитель", reps.rep_id, format_func=rep_label.get, key="rep")
    p = plan[plan.rep_id == rep_id]
    r0 = reps.set_index("rep_id").loc[rep_id]
    cur, new, dns = p[p.action == "current"], p[p.action == "new"], p[p.action == "do_not_sell"]
    stale = dns[dns.reason.str.startswith("Завезли")]
    nb = int((bp.rep_id == rep_id).sum())
    hero(f"План на следующий месяц · супервайзер {r0.supervisor_id}",
         f"{r0.rep_name}: +{mln(new.amount_kzt.sum())} в месяц от {len(new)} новых постановок",
         f"{int((outlets.rep_id == rep_id).sum())} точек. Ниже — что поставить, куда не довозить и что точки уже берут.")
    kpis([("Уже берут", mln(cur.amount_kzt.sum()), f"{sp(cur.units.sum())} шт · {sp(cur.kg.sum())} кг в месяц", ""),
          ("Новые постановки", "+" + mln(new.amount_kzt.sum()), f"{len(new)} постановок · +{sp(new.units.sum())} шт", "go"),
          ("Не довозить", f"{len(stale)} пар", f"заморожено {money(stale.frozen_kzt.sum())}", "stop"),
          ("Пакеты из двух товаров", str(nb), "предложить одним визитом", "")])

    t1, t2, t3, t4 = st.tabs([f"Поставить · {len(new)}", f"Не довозить · {len(dns)}", f"Пакеты · {nb}",
                              f"Уже берут · {len(cur)}"])
    with t1:
        section(f"Поставить — {len(new)} из 15", "по ожидаемой выручке; шанс — продать минимальную партию за 2 месяца")
        placement_cards(new.sort_values("amount_kzt", ascending=False))
    with t2:
        section("Товар лежит без движения", "завезли один раз, повторного заказа нет больше 45 дней")
        dns_rows(stale.sort_values("frozen_kzt", ascending=False).head(8))
        section(f"Весь список «сюда не продавать» — {len(dns)} строк")
        kind = np.where(dns.reason.str.startswith("Завезли"), "товар без движения", "не ставить")
        f = st.radio("Показать", ["все", "товар без движения", "не ставить"], horizontal=True, key="dnsf")
        d = dns if f == "все" else dns[kind == f]
        table(d, ["outlet_id", "type", "name", "reason"], height=320)
    with t3:
        section("Два товара из одной пары в одну точку", "эти товары точки продают вместе — предлагайте одним визитом")
        bundle_table(bp[bp.rep_id == rep_id])
        section("Ещё пакеты, которые окупятся", "вне 15 постановок")
        bundle_table(bo[bo.rep_id == rep_id])
    with t4:
        section("Что точки уже берут", "по точкам, в месяц")
        by_outlet = (cur.groupby(["outlet_id", "type"]).agg(товаров=("sku_id", "size"), шт=("units", "sum"),
                     тенге=("amount_kzt", "sum"), кг=("kg", "sum")).sort_values("тенге", ascending=False).reset_index())
        st.dataframe(by_outlet.rename(columns={"outlet_id": "точка", "type": "тип"})
                     .style.format({"шт": "{:,.0f}", "тенге": "{:,.0f}", "кг": "{:,.0f}"}, thousands=" "),
                     hide_index=True, width="stretch")

    st.write("")
    c1, c2, _ = st.columns([1, 1, 2])
    c1.download_button("🖨️ Лист ТП для печати", rep_sheet(rep_id).encode("utf-8"), file_name=f"list_{rep_id}.html",
                       mime="text/html", help="Откройте файл в браузере и нажмите Cmd/Ctrl + P", width="stretch")
    c2.download_button("⬇️ План ТП, CSV",
                       p[["rep_id", "outlet_id", "type", "sku_id", "name", "action", "units", "amount_kzt", "kg", "reason"]]
                       .to_csv(index=False).encode("utf-8-sig"), file_name=f"plan_{rep_id}.csv", mime="text/csv",
                       width="stretch")

# ---------------- Супервайзер ----------------
def page_sv():
    sv_id = st.selectbox("Супервайзер", sorted(reps.supervisor_id.unique()), key="sv")
    sv = plan[plan.supervisor_id == sv_id]
    stale_sv = sv[(sv.action == "do_not_sell") & sv.reason.str.startswith("Завезли")]
    sv_reps = reps[reps.supervisor_id == sv_id]
    new_sv = sv[sv.action == "new"]
    hero(f"Супервайзер {sv_id} · {len(sv_reps)} ТП",
         f"+{mln(new_sv.amount_kzt.sum())} в месяц от новых постановок группы",
         "ТП: " + ", ".join(sv_reps.rep_name))
    kpis([("Уже берут", mln(sv[sv.action == "current"].amount_kzt.sum()), "в месяц", ""),
          ("Новые постановки", "+" + mln(new_sv.amount_kzt.sum()), f"{len(new_sv)} постановок", "go"),
          ("Лежит без движения", mln(stale_sv.frozen_kzt.sum()), f"{len(stale_sv)} пар — не довозить", "stop"),
          ("Пакетов в плане", str(int(bp.rep_id.isin(sv_reps.rep_id).sum())), "два товара из пары", "")])

    section("По торговым представителям")
    t = sv.pivot_table(index="rep_name", columns="action", values="amount_kzt", aggfunc="sum").fillna(0)
    t["не продавать"] = sv[sv.action == "do_not_sell"].groupby("rep_name").size()
    t = (t.rename(columns={"current": "уже берут, ₸", "new": "новые, ₸"})[["уже берут, ₸", "новые, ₸", "не продавать"]]
          .sort_values("новые, ₸", ascending=False).reset_index().rename(columns={"rep_name": "ТП"}))
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "уже берут, ₸": st.column_config.NumberColumn(format="%.0f"),
        "новые, ₸": st.column_config.ProgressColumn(format="%.0f ₸", min_value=0, max_value=float(t["новые, ₸"].max())),
        "не продавать": st.column_config.NumberColumn("строк «не продавать»")})

    section("Главные постановки группы")
    placement_cards(new_sv.sort_values("amount_kzt", ascending=False).head(6))
    section("Главные риски — товар без движения", "какой товар чаще всего лежит и сколько денег заморожено")
    risk = (stale_sv.groupby("name").agg(пар=("outlet_id", "size"), заморожено=("frozen_kzt", "sum"))
            .sort_values("заморожено", ascending=False).head(10).reset_index().rename(columns={"name": "товар"}))
    st.dataframe(risk, hide_index=True, width="stretch", column_config={
        "заморожено": st.column_config.ProgressColumn(format="%.0f ₸", min_value=0, max_value=float(risk["заморожено"].max()))})

# ---------------- Весь дистрибьютор ----------------
def page_overview():
    cur, new, dns = plan[plan.action == "current"], plan[plan.action == "new"], plan[plan.action == "do_not_sell"]
    stale = dns[dns.reason.str.startswith("Завезли")]
    hero("Весь дистрибьютор · 30 ТП · 3 000 точек",
         f"+{mln(new.amount_kzt.sum())} в месяц от {len(new)} новых постановок",
         f"Это +{new.amount_kzt.sum() / cur.amount_kzt.sum():.1%} к тому, что точки уже берут. "
         f"И {mln(stale.frozen_kzt.sum())} лежит без движения — туда не довозить.")
    kpis([("Уже берут", mln(cur.amount_kzt.sum()), f"{sp(len(cur))} пар «точка × товар»", ""),
          ("Новые постановки", "+" + mln(new.amount_kzt.sum()), f"{len(new)} постановок", "go"),
          ("Лежит без движения", mln(stale.frozen_kzt.sum()), f"{sp(len(stale))} пар — не довозить", "stop"),
          ("Пакеты из двух товаров", str(len(bp)), "товары одной пары в одну точку", "")])

    section("Почему плану можно верить", "проверка на настоящих новых постановках: модель не видела ответ")
    sel = meta["selection"]
    base = sel["Стартовый ноутбук целиком"]
    ours = next(v for k, v in sel.items() if "выбран" in k)

    def vs_card(title, d, cls):
        return (f'<div class="c {cls}"><div class="h">{E(title)}</div>'
                f'<div class="row"><span>Постановок</span><b>{d["постановок"]}</b></div>'
                f'<div class="row"><span>Реальная выручка</span><b>{E(mln(d["реальные тенге"]))}</b></div>'
                f'<div class="row"><span>Провалов: партия не продалась</span><b>{d["провалов"]}</b></div>'
                f'<div class="row"><span>Заморожено денег магазинов</span><b>{E(mln(d["заморожено тенге"]))}</b></div></div>')
    show('<div class="vs">' + vs_card("Стартовое решение", base, "") + vs_card("Наш выбор", ours, "win") + "</div>")
    with st.expander("Все варианты выбора"):
        s = pd.DataFrame(sel).T
        s["реальные тенге"] = s["реальные тенге"].map(mln)
        s["заморожено тенге"] = s["заморожено тенге"].map(mln)
        st.dataframe(s, width="stretch")

    left, right = st.columns(2)
    with left:
        section("Новые постановки по супервайзерам", "₸ в месяц")
        st.bar_chart(new.groupby("supervisor_id").amount_kzt.sum(), horizontal=True, height=240, color=BLUE)
    with right:
        section("По группам товаров", "₸ в месяц")
        st.bar_chart(new.groupby("group").amount_kzt.sum(), horizontal=True, height=240, color=BLUE)

    section("Главные выводы")
    a = meta["pairs_audience"]
    ins = [
        (f"×{meta['bias_single']:.1f}", "Перекос выбора",
         f"Там, где товар уже стоит, его продают в {meta['bias_single']:.1f} раза лучше, чем он продастся в новой точке: "
         f"ТП ставил туда, где ждал продаж. У сетей перекоса нет ({meta['bias_ka']:.2f})."),
        (f"×{meta['pets_err']:.2f}", "Для кормов похожесть точек не работает",
         f"Ошибка прогноза ×{meta['pets_err']:.2f} против ×{meta['other_err']:.2f} у остальных групп: "
         "спрос зависит от владельцев животных рядом, этого нет в данных."),
        (f"×{a['partner_x']}", "Пара товаров — сигнал аудитории",
         f"Если пара уже стоит, новая постановка продаётся в {a['partner_x']} раза лучше (случайный товар — {a['random_x']}). "
         f"Прямой прирост от соседства на полке маленький: ×{meta['pairs_halo']['halo_x']}."),
        (str(meta['dns']['ours']), "Ложных срабатываний «сюда не продавать»",
         f"Правило «завезли один раз, повтора нет 45+ дней». У правила «10 недель без отгрузки» — {meta['dns']['starter']}."),
    ]
    show('<div class="ins">' + "".join(
        f'<div class="in"><div class="n">{E(n)}</div><div class="t">{E(t)}</div><div class="d">{E(d)}</div></div>'
        for n, t, d in ins) + "</div>")

# ---------------- Товар и категории ----------------
def page_sku():
    sku_id = st.selectbox("Товар", skus.sku_id, format_func=sku_label.get, key="sku",
                          index=int(np.flatnonzero(skus.sku_id == "S19")[0]))
    s = skus.set_index("sku_id").loc[sku_id]
    pt = port[port.sku_id == sku_id]
    hero(f"{s.group} · цена {money(s.price_kzt)} · партия {s.min_pack} шт",
         f"Категории точек для товара «{s['name']}»",
         "Категория — по потенциалу точки именно для этого товара. Одна и та же точка бывает A для энергетика "
         "и E для корма: важна не площадь, а кто туда ходит.")
    section("Сколько продаёт точка каждой категории", "медиана, шт в месяц")
    mx = float(pt.median_units.max()) or 1.0
    show('<div class="lad">' + "".join(
        f'<div class="r"><b>{E(CAT_NAMES.get(x.letter, x.letter))}</b>'
        f'<div class="t2"><i class="{"ka" if x.letter == "KA" else ""}" style="width:{100 * x.median_units / mx:.0f}%"></i></div>'
        f'<span><b>{x.median_units:.1f}</b> шт · {sp(x.outlets)} точек</span></div>'
        for x in pt.itertuples()) + "</div>")
    section("Портреты категорий", "кто там — одной фразой, и точка-пример")
    t = pt[["letter", "outlets", "median_units", "median_amount_kzt", "example_outlet", "portrait"]]
    t = t.assign(letter=t.letter.map(CAT_NAMES)).rename(columns={
        "letter": "категория", "outlets": "точек", "median_units": "шт/мес (медиана)",
        "median_amount_kzt": "₸/мес (медиана)", "example_outlet": "пример", "portrait": "портрет"})
    st.dataframe(t.style.format({"₸/мес (медиана)": "{:,.0f}", "шт/мес (медиана)": "{:.1f}"}, thousands=" "),
                 hide_index=True, width="stretch")
    e = pairs[pairs.sku_id == sku_id].merge(outlets[["outlet_id", "type"]], on="outlet_id")
    section("Из каких типов точек состоит каждая категория")
    mix = pd.crosstab(e.category.map(CAT_NAMES), e.type, normalize="index")
    st.bar_chart(mix, horizontal=True, stack="normalize", height=300)

# ---------------- Пары товаров ----------------
def page_pairs():
    a = meta["pairs_audience"]; h = meta["pairs_halo"]
    hero("Пары товаров", "Товары, которые точки продают вместе",
         "Если точка продаёт один товар выше нормы своего типа, она и второй продаёт выше нормы. Значит, у них общий покупатель.")
    kpis([("Пара уже стоит → новая постановка", f"×{a['partner_x']}", f"случайный товар: ×{a['random_x']}", "go"),
          ("Две-три пары уже стоят", f"×{a['by_n_partners'].get('2', a['by_n_partners'].get(2, 1))}",
           f"ни одной: ×{a['by_n_partners'].get('0', a['by_n_partners'].get(0, 1))}", ""),
          ("Поставили X → вырос уже стоящий Y", f"×{h['halo_x']}", f"случайный X: ×{h['halo_random_x']}", "")])
    st.caption("Первая цифра — с поправкой на силу и ширину ассортимента точки, проверено на val_pairs. "
               "Вторая — сырое сравнение. Третья — разность разностей на истории: 3 месяца до и после постановки пары, "
               + sp(h["halo_n"]) + " случаев. Вывод: пара — это сигнал «здесь моя аудитория», а не прирост от соседства на полке.")

    sku_id = st.selectbox("Товар", skus.sku_id, format_func=sku_label.get, key="pairsku",
                          index=int(np.flatnonzero(skus.sku_id == "S02")[0]))
    pr = part[part.sku_id == sku_id][["rank", "partner", "link"]].rename(
        columns={"rank": "№", "partner": "пара", "link": "связь (0–1)"})
    left, right = st.columns([2, 3])
    with left:
        section("Его пары")
        st.dataframe(pr, hide_index=True, width="stretch")
        ev = pd.DataFrame(meta["pairs_by_sku"])
        e = ev[ev.sku_id == sku_id]
        if len(e):
            r = e.iloc[0]
            st.info(f"На val: новая постановка «{names[sku_id]}» продаётся в **{r.times_better} раза** лучше там, где уже стоит "
                    f"«{names[r.partner_id]}» ({r.n_with} точек с парой против {r.n_without} без, тот же тип точки).")
    with right:
        section("Где поставить пакетом")
        bundle_table(bo[(bo.sku_a == sku_id) | (bo.sku_b == sku_id)].head(15))

    section("Сила эффекта по группам товаров", "на val, без поправки")
    st.bar_chart(pd.Series(a["by_group"], name="во сколько раз лучше, если пара стоит"), horizontal=True, height=220,
                 color=BLUE)

# ---------------- Прогноз для пары ----------------
def page_forecast():
    hero("Прогноз для любой пары", "Сколько продаст товар в точке, если его туда поставить",
         "Выберите точку и товар: прогноз, категория и шанс продать минимальную партию за 2 месяца.")
    c1, c2 = st.columns(2)
    o_id = c1.selectbox("Точка", outlets.outlet_id, key="po", format_func=lambda i: f"{i} · {otype[i]}")
    s_id = c2.selectbox("Товар", skus.sku_id, format_func=sku_label.get, key="ps")
    r = pairs[(pairs.outlet_id == o_id) & (pairs.sku_id == s_id)].iloc[0]
    o = outlets.set_index("outlet_id").loc[o_id]; s = skus.set_index("sku_id").loc[s_id]
    st.caption(f"{o.type} · район {o.district} · {o.locality} · площадь {o.area_m2 if pd.notna(o.area_m2) else '—'} м² · "
               f"ТП {rep_label[o.rep_id]}" + (" · новая точка" if pd.notna(o.opened_at) else ""))
    cat = CAT_NAMES.get(r.category, r.category)
    if r.status == "стоит":
        kpis([("Категория точки", cat, "для этого товара", ""),
              ("Товар уже стоит: темп", f"{r.potential:.1f} шт", "в месяц, с сезоном января–февраля", "go"),
              ("В деньгах", money(r.potential * s.price_kzt), "в месяц", "")])
    elif r.status == "завезли и не пошло":
        kpis([("Категория точки", cat, "для этого товара", ""), ("Темп", f"{r.potential:.1f} шт", "в месяц", "stop")])
        st.error("Товар завозили один раз, повторного заказа не было — сюда не довозить.")
    elif r.status == "val":
        kpis([("Категория точки", cat, "для этого товара", ""),
              ("Известный ответ (val_pairs)", f"{r.potential:.1f} шт", "в месяц", "")])
        st.info("Эта пара — из проверочного набора организаторов: показан настоящий ответ, в план она не попадает.")
    else:
        items = [("Категория точки", cat, "для этого товара", ""),
                 ("Прогноз после постановки", f"{r.forecast:.1f} шт", money(r.forecast * s.price_kzt) + " в месяц", "go")]
        if pd.notna(r.p_ok):
            items.append(("Шанс продать партию", f"{r.p_ok:.0%}", f"партия {s.min_pack} шт за 2 месяца",
                          "stop" if r.p_ok < 0.6 else ""))
        kpis(items)
        if pd.notna(r.p_ok):
            if r.p_ok < 0.25:
                st.error(f"Не ставить: партия {s.min_pack} шт скорее всего не продастся за 2 месяца — "
                         f"заморозим {money(s.min_pack * s.price_kzt)} магазина.")
            elif r.p_ok < 0.6:
                st.warning("Рискованно: шанс продать партию за 2 месяца ниже 60%.")
            else:
                st.success(f"Можно ставить: ожидаемо ~{money(r.forecast * s.price_kzt)} в месяц.")
    have = set(pairs[(pairs.outlet_id == o_id) & (pairs.status == "стоит")].sku_id)
    pp = part[part.sku_id == s_id]
    st.caption("Пары этого товара в точке: " + " · ".join(
        f"{'✅' if x.partner_id in have else '—'} {x.partner}" for x in pp.itertuples()))

# ---------------- О решении ----------------
def page_about():
    cl = meta["clean"]
    hero("О решении", "Как это работает и где мы ошибаемся")
    ta, tb, tc = st.tabs(["Метод", "Точность и ошибки", "Устойчивость категорий"])
    with ta:
        st.markdown(f"""
1. **Очистка отгрузок.** Удалено {sp(cl['dup'])} дублей; {sp(cl['big'] + cl['small'] + cl['zero'])} строк с ошибкой количества
   (лишняя или потерянная цифра, ноль) восстановлены по сумме в тенге. Возвраты считаем отдельно.
2. **Сезон.** Прогноз — на январь–февраль, поэтому учли прошлую зиму: напитки зимой продаются на ~25% меньше среднего.
3. **Прогноз в две ступени.** Ступень 1 учится на ~40 тыс. пар, где товар уже стоит (норма типа точки, сила точки,
   пары товаров, матричная факторизация). Ступень 2 учится на 2 000 настоящих новых постановках и снимает перекос выбора.
4. **Категории.** Для каждого товара 5 ступеней по потенциалу точки (A–E) и отдельно сети (KA).
5. **План.** До 15 постановок на ТП по ожидаемой пользе в тенге с учётом риска; ставим, только если шанс продать партию
   за 2 месяца не ниже 60%. «Сюда не продавать» — проверенные на истории правила.
""")
    with tb:
        section("Точность прогноза", "проверка на val_pairs")
        st.dataframe(pd.DataFrame(meta["overall"]), hide_index=True, width="stretch")
        st.caption("Три решения команды на одной проверке: " + " · ".join(f"{k} ×{v}" for k, v in meta["team_models"].items()))
        section("Где ошибаемся")
        st.dataframe(pd.DataFrame(meta["breakdown"]), hide_index=True, width="stretch")
        st.markdown("**Три самых больших промаха:**\n" + "\n".join(meta["misses"]))
    with tc:
        if "stability" in meta:
            sb = meta["stability"]
            section("Устойчивость категорий", "пересчитали всё по истории до 31.10 и сравнили с полной историей")
            kpis([("Сменили категорию", f"{sb['changed_share']:.0%}", f"{sp(sb['changed'])} из {sp(sb['pairs'])} пар", ""),
                  ("Из них на одну ступень", f"{sb['one_step_share_of_changed']:.0%}", "точки у границы соседних ступеней", "go"),
                  ("Скачок A–B ↔ D–E", f"{sb['ab_to_de'] / sb['pairs']:.1%}".replace(".", ","), f"{sp(sb['ab_to_de'])} пар", "")])
            st.dataframe(pd.DataFrame(meta["stability_reasons"]), hide_index=True, width="stretch",
                         column_config={"доля": st.column_config.NumberColumn(format="percent")})


# ---------------- навигация ----------------
st.logo(str(HERE / "logo.svg"), size="large")
pg = st.navigation({
    "Обзор": [st.Page(page_overview, title="Весь дистрибьютор", icon=":material/dashboard:", url_path="overview",
                      default=True)],
    "Планы": [st.Page(page_rep, title="План ТП", icon=":material/person:", url_path="rep"),
              st.Page(page_sv, title="Супервайзер", icon=":material/groups:", url_path="supervisor")],
    "Аналитика": [st.Page(page_sku, title="Товар и категории", icon=":material/category:", url_path="categories"),
                  st.Page(page_pairs, title="Пары товаров", icon=":material/link:", url_path="pairs"),
                  st.Page(page_forecast, title="Прогноз для пары", icon=":material/query_stats:", url_path="forecast")],
    "О решении": [st.Page(page_about, title="Как это работает", icon=":material/info:", url_path="about")],
})
with st.sidebar:
    st.caption("Прототип для хакатона XCELERATE 2026, кейс metrix. Данные синтетические. «Уже берут» — ожидание "
               "на декабрь с учётом сезона; новые постановки — ожидаемые продажи после запуска (январь–февраль).")
pg.run()
