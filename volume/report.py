"""기간 리포트 자료 만들기: 고른 날들의 30분 봉, 판정, 그리고 그날 채점에 쓴 HDC 기준(그 전날까지의 정수 프로토타입).

브라우저 리포트(docs/report.html)가 이 자료만으로 HDC 계산을 처음부터 다시 해, 파이썬이 낸 점수와 맞춰 본다.

실행: python -m volume.report --from 2026-12-15 --to 2026-12-17 [--stock 045510.KQ]
결과: docs/data/volume/<종목>/reports/<from>_<to>.json, 화면 docs/report/<시작일 YYYYMMDD>/index.html

자동: python -m volume.report --auto
  채점이 끝난 날들에서 '이상'이 하나라도 있는 날을 찾고, 그 앞뒤로 이상·주의가 있는 장날이 이어지면 한 묶음으로 본다.
  묶음마다 리포트를 만든다(이미 있고 바뀐 것이 없으면 건너뛴다). 묶음이 이어지면 같은 주소의 리포트를 늘린다.
"""

import glob

import argparse
import json
import os

from hdc.trace import REPO_ROOT
from volume import train

PAGE = """<!doctype html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<link rel="icon" href="{base}favicon.svg" type="image/svg+xml">
<link rel="apple-touch-icon" href="{base}apple-touch-icon.png">
<link rel="stylesheet" href="{base}css/site.css">
</head>
<body>
<header class="rep-head">
  <a class="back" href="{back}">{back_text}</a>
  <h1 id="title">{title}</h1>
  <p class="hint" id="sub"></p>
</header>
<main id="report"><section class="panel"><p class="hint">불러오는 중...</p></section></main>
<footer class="foot">HDC 학습용 실험이며 투자 판단 자료가 아님</footer>
<script>window.REPORT = {cfg};</script>
<script type="module" src="{base}js/report.js"></script>
</body>
</html>
"""


def write_page(rel_dir, title, base, back, back_text, cfg):
    path = os.path.join(REPO_ROOT, "docs", rel_dir, "index.html")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(PAGE.format(title=title, base=base, back=back, back_text=back_text, cfg=json.dumps(cfg, ensure_ascii=False)))


def daily_ohlcv(stock_id, dates):
    """야후 일봉(진짜 시가·종가·하루 거래량). 30분 봉은 15:00에 끝나 장 마감 동시호가가 빠져 있어서 따로 받는다."""
    try:
        import yfinance as yf
        d = yf.Ticker(stock_id).history(period="3mo", interval="1d", auto_adjust=False)
        rows = {ts.strftime("%Y-%m-%d"): r for ts, r in zip(d.index, d.itertuples())}
        return {x: {"open": float(rows[x].Open), "high": float(rows[x].High), "low": float(rows[x].Low),
                    "close": float(rows[x].Close), "volume": int(rows[x].Volume)} for x in dates if x in rows}
    except Exception as e:  # 받지 못해도 리포트는 만든다
        print("일봉 받기 실패:", e)
        return {}


def make(stock_id, start, end):
    cfg, vc, window, min_days = train.settings()
    stock = next(s for s in cfg["stocks"] if s["id"] == stock_id)
    store = train.load_store(stock_id)
    days = sorted({b["date"] for b in store})
    pick = [d for d in days if start <= d <= end]
    before = days[days.index(pick[0]) - 1]
    daily = daily_ohlcv(stock_id, [before] + pick)
    # 일봉을 못 받으면, 같은 묶음의 이전 리포트에 있던 값을 쓴다
    for x in glob.glob(os.path.join(train.stock_dir(stock_id), "reports", f"{pick[0]}_*.json")):
        old = json.load(open(x, encoding="utf-8"))
        for od in old["days"] + [old["before"]]:
            if od.get("daily") and od["date"] not in daily:
                daily[od["date"]] = od["daily"]
    out_days = []
    for d in pick:
        prev = days[days.index(d) - 1]
        m, used, _ = train.build(stock_id, asof=prev, store=store, write=False, with_bin=False)
        live = json.load(open(os.path.join(train.stock_dir(stock_id), "live", f"{d}.json"), encoding="utf-8"))
        bars = [{k: b.get(k) for k in ("slot", "volume", "n5", "status", "open", "close", "median", "ratio", "level",
                                       "score", "verdict", "similar", "same_level")} for b in live["bars"]]
        out_days.append({"date": d, "weekday": live["bars"][0]["weekday"], "model_asof": prev,
                         "window": [m["dates"][0], m["dates"][-1]], "window_days": len(m["dates"]),
                         "thresholds": m["thresholds"], "memory": m["memory"], "daily": daily.get(d), "bars": bars})
    rep = {"stock": stock_id, "name": stock["name"], "code": stock["code"], "from": pick[0], "to": pick[-1],
           "dim": m["dim"], "levels": m["levels"], "ladder": m["ladder"], "sessions": m["sessions"],
           "edges": m["edges"], "window_days": window, "big": 8,
           "before": {"date": before, "daily": daily.get(before)}, "days": out_days}
    rid = pick[0].replace("-", "")
    path = os.path.join(train.stock_dir(stock_id), "reports", f"{pick[0]}_{pick[-1]}.json")
    old = os.path.join(train.stock_dir(stock_id), "reports", "index.json")
    for x in (json.load(open(old, encoding="utf-8")) if os.path.exists(old) else []):
        if x.get("id", x["from"].replace("-", "")) == rid and x["file"] != os.path.basename(path):
            try:
                os.remove(os.path.join(os.path.dirname(old), x["file"]))  # 묶음이 늘어나 이름이 바뀐 옛 자료
            except FileNotFoundError:
                pass
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, separators=(",", ":"))
    idx_path = os.path.join(train.stock_dir(stock_id), "reports", "index.json")
    idx = json.load(open(idx_path, encoding="utf-8")) if os.path.exists(idx_path) else []
    verdicts = [b["verdict"] for d in out_days for b in d["bars"]]
    idx = [x for x in idx if x.get("id", x["from"].replace("-", "")) != rid] + [
        {"id": rid, "from": pick[0], "to": pick[-1], "file": os.path.basename(path), "name": stock["name"],
         "alert": verdicts.count("이상"), "watch": verdicts.count("주의")}]
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(sorted(idx, key=lambda x: x["from"]), f, ensure_ascii=False)
    md = lambda d: f"{int(d[5:7])}/{int(d[8:10])}"
    write_page(f"report/{rid}", f"{stock['name']} 거래량 리포트 {md(pick[0])}-{md(pick[-1])}", "../../", "../",
               "← 리포트 목록", {"base": "../../", "id": rid})
    write_page("report", "거래량 리포트", "../", "../", "← 김태의 HDC 공부 페이지", {"base": "../", "list": True})
    return path, rep


def episodes(stock_id):
    """이상이 하나라도 있는 날을 중심으로, 이상·주의가 있는 장날이 이어진 구간들."""
    days = []
    for f in sorted(glob.glob(os.path.join(train.stock_dir(stock_id), "live", "*.json"))):
        L = json.load(open(f, encoding="utf-8"))
        v = [b.get("verdict") for b in L["bars"]]
        days.append((os.path.basename(f)[:-5], v.count("이상"), v.count("주의")))
    out, cur = [], []
    for d, a, w in days + [(None, 0, 0)]:
        if a or w:
            cur.append((d, a))
            continue
        if cur and any(a_ for _, a_ in cur):
            out.append((cur[0][0], cur[-1][0]))
        cur = []
    return out


def auto(stock_id):
    """묶음마다 리포트를 만들거나 늘린다. 이미 같은 구간 리포트가 있으면 최근 10일 안에 끝난 것만 다시 만든다(자료 고침 반영)."""
    idx_path = os.path.join(train.stock_dir(stock_id), "reports", "index.json")
    have = {(x["from"], x["to"]) for x in (json.load(open(idx_path, encoding="utf-8")) if os.path.exists(idx_path) else [])}
    made = []
    eps = episodes(stock_id)
    recent = sorted({os.path.basename(f)[:-5] for f in glob.glob(os.path.join(train.stock_dir(stock_id), "live", "*.json"))})[-10:]
    for a, b in eps:
        if (a, b) in have and b not in recent:
            continue
        make(stock_id, a, b)
        made.append(f"{a}_{b}")
    return made


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default="045510.KQ")
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--auto", action="store_true")
    a = ap.parse_args()
    if a.auto:
        print("리포트:", auto(a.stock))
        return
    path, rep = make(a.stock, a.start, a.end)
    print(path, [(d["date"], d["daily"]) for d in rep["days"]])


if __name__ == "__main__":
    main()
