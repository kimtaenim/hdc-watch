"""기간 리포트 자료 만들기: 고른 날들의 30분 봉, 판정, 그리고 그날 채점에 쓴 HDC 기준(그 전날까지의 정수 프로토타입).

브라우저 리포트(docs/report.html)가 이 자료만으로 HDC 계산을 처음부터 다시 해, 파이썬이 낸 점수와 맞춰 본다.

실행: python -m volume.report --from 2026-12-15 --to 2026-12-17 [--stock 045510.KQ]
결과: docs/data/volume/<종목>/reports/<from>_<to>.json
"""

import argparse
import json
import os

import numpy as np

from volume import train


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
    path = os.path.join(train.stock_dir(stock_id), "reports", f"{pick[0]}_{pick[-1]}.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(rep, f, ensure_ascii=False, separators=(",", ":"))
    idx_path = os.path.join(train.stock_dir(stock_id), "reports", "index.json")
    idx = json.load(open(idx_path, encoding="utf-8")) if os.path.exists(idx_path) else []
    idx = [x for x in idx if x["file"] != os.path.basename(path)] + [{"from": pick[0], "to": pick[-1], "file": os.path.basename(path)}]
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(sorted(idx, key=lambda x: x["from"]), f, ensure_ascii=False)
    return path, rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default="045510.KQ")
    ap.add_argument("--from", dest="start", required=True)
    ap.add_argument("--to", dest="end", required=True)
    a = ap.parse_args()
    path, rep = make(a.stock, a.start, a.end)
    print(path, [(d["date"], d["daily"]) for d in rep["days"]])


if __name__ == "__main__":
    main()
