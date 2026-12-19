"""장중 채점과 장 마감 갱신.

장중(30분마다): 오늘 5분봉을 30분 칸으로 합쳐, 끝난 칸은 '확정', 진행 중인 칸은 '잠정'으로 채점한다.
장 마감 뒤: 오늘 칸을 모두 확정 채점하고, 오늘 봉을 쌓은 뒤 최근 60거래일로 기준을 다시 세운다(volume/train.py).

실행: python -m volume.live [--stock 045510.KQ] [--at 2026-11-11T11:05:00+09:00] [--raw 저장된5분봉.json]
  --at: 그 시각에 실행한 것처럼 계산한다(그 시각 이후 5분봉은 쓰지 않는다). 확인용.
"""

import argparse
import datetime as dt
import json
import os
import traceback

import numpy as np

from hdc import Memory
from hdc.trace import Trace, check, vec_info, why
from volume import data, model
from volume import train
from volume.train import CONFIG, append_run, rel, stock_dir

SLOT_MIN = 30
CLOSE_AFTER = dt.time(15, 30)   # 이 시각 이후 실행은 '장 마감 뒤'로 본다
CRON_MINUTES = (5, 35)          # 워크플로 예약 시각(매시 5분, 35분)


def slot_status(slot: str, now: dt.datetime) -> str:
    """30분 칸의 상태: 끝났으면 '확정', 진행 중이면 '잠정', 아직 시작 전이면 '아직'."""
    h, m = map(int, slot.split(":"))
    start = now.replace(hour=h, minute=m, second=0, microsecond=0)
    end = start + dt.timedelta(minutes=SLOT_MIN)
    if now >= end:
        return "확정"
    return "잠정" if now >= start else "아직"


def scheduled_delay(now: dt.datetime) -> int:
    """가장 가까운 앞선 예약 시각(매시 5분, 35분)에서 몇 분 늦었나."""
    cands = []
    for back in range(0, 2):
        base = (now - dt.timedelta(hours=back)).replace(second=0, microsecond=0)
        for m in CRON_MINUTES:
            c = base.replace(minute=m)
            if c <= now:
                cands.append(c)
    return int((now - max(cands)).total_seconds() // 60)


def fetch_today(ticker: str):
    import yfinance as yf

    m = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
    return [{"date": ts.strftime("%Y-%m-%d"), "time": ts.strftime("%H:%M"), "volume": int(r.Volume),
             "open": float(r.Open), "high": float(r.High), "low": float(r.Low), "close": float(r.Close)}
            for ts, r in zip(m.index.tz_convert("Asia/Seoul"), m.itertuples())]


def run(stock_id: str, at: dt.datetime | None = None, raw_path: str | None = None, catchup: bool = False):
    """catchup=True: 예약 실행이 빠져 못 한 지난 날의 마감 갱신을 뒤늦게 한다(at = 그날 16:00)."""
    cfg = json.load(open(CONFIG, encoding="utf-8"))
    stock = next(s for s in cfg["stocks"] if s["id"] == stock_id)
    out = stock_dir(stock_id)
    mpath = os.path.join(out, "model.json")
    mj = json.load(open(mpath, encoding="utf-8"))
    sessions, levels, dim = mj["sessions"], mj["levels"], mj["dim"]
    edges = np.array(mj["edges"])
    real_now = dt.datetime.now(data.KST)
    now = at or real_now
    simulated = at is not None and not catchup
    today = now.strftime("%Y-%m-%d")
    closing = now.time() >= CLOSE_AFTER
    kind = "volume.close" if closing else "volume.live"
    stamp = real_now.strftime("%Y%m%d-%H%M%S")
    trace_path = os.path.join(out, "traces", f"{'close' if closing else 'live'}-{stamp}.json")
    t = Trace(kind, subject={"type": "stock", "id": stock_id, "code": stock["code"], "name": stock["name"]},
              params={"D": dim, "as_of": now.isoformat(timespec="minutes"), "simulated": simulated, "catchup": catchup})
    delay = None if at else scheduled_delay(real_now)
    if catchup:
        t.note(f"따라잡기: {today} 장 마감 갱신 예약 실행이 빠져 {real_now.strftime('%m-%d %H:%M')}에 뒤늦게 한다.")

    # 같은 날 앞선 실행과의 간격: 빠진 실행 추정
    runs_path = os.path.join(os.path.dirname(os.path.dirname(out)), "runs.json")
    prev = [r for r in (json.load(open(runs_path, encoding="utf-8")) if os.path.exists(runs_path) else [])
            if r.get("subject") == stock_id and r.get("kind") in ("volume.live", "volume.close") and r["at"][:10] == today]
    gap_note = None
    if prev and not at:
        last = dt.datetime.fromisoformat(prev[-1]["at"])
        gap = (real_now - last).total_seconds() / 60
        if gap > 45:
            gap_note = f"앞선 실행({prev[-1]['at'][11:16]})과 {gap:.0f}분 간격: 사이 실행 {int(gap // 30) - 1}번이 빠졌거나 밀린 것으로 보인다"
            t.failure("예약 실행", gap_note)

    if today in set(mj.get("dates", [])):
        print(f"{today}은 이미 마감 갱신까지 했다.")
        return None

    t.section("오늘 자료", f"{today} {now.strftime('%H:%M')} 기준" + (" (모의 시각)" if at else ""))
    try:
        five = json.load(open(raw_path, encoding="utf-8"))["fivemin"] if raw_path else fetch_today(stock_id)
    except Exception as e:
        t.failure("yfinance 5분봉 수집", f"{type(e).__name__}: {e}")
        t.save(trace_path)
        append_run({"at": real_now.isoformat(timespec="seconds"), "kind": kind, "subject": stock_id, "fetched": {},
                    "failures": [f"수집 실패: {e}"], "trace": rel(trace_path), "delay_min": delay})
        raise
    five = [r for r in five if r["date"] == today and r["time"] <= (now - dt.timedelta(minutes=5)).strftime("%H:%M")]
    t.fetched("오늘 5분봉", len(five))
    if not five:
        note = "오늘 5분봉이 없다(휴장일이거나 아직 장 전이거나 야후 지연)."
        t.note(note)
        t.save(trace_path)
        append_run({"at": real_now.isoformat(timespec="seconds"), "kind": kind, "subject": stock_id,
                    "fetched": t.data["log"]["fetched"], "failures": [x["what"] + ": " + x["detail"] for x in t.data["log"]["failures"]],
                    "trace": rel(trace_path), "delay_min": delay, "note": note})
        return None

    slotted = {r["slot"]: r for r in data.slots_from_5m(five, SLOT_MIN)}
    wd = data.WEEKDAYS[now.weekday()]
    bars = []
    for s in sessions:
        st = "확정" if closing else slot_status(s, now)
        r = slotted.get(s)
        if st == "잠정" and r is None:
            st = "아직"  # 진행 중인데 5분봉이 아직 안 왔다(야후는 15분쯤 늦게 준다)
        if st == "확정" and r is None:
            st = "자료 없음"  # 5분봉이 하나도 없다: 거래 없음과 자료 누락을 구분할 수 없어 채점·갱신에서 뺀다
        vol = r["volume"] if r else 0
        med = mj["medians"][s]["median"]
        ratio = vol / med if med else None
        bars.append({"date": today, "weekday": wd, "slot": s, "volume": vol, "n5": r["n5"] if r else 0, "status": st, "median": med,
                     "open": r["open"] if r else None, "close": r["close"] if r else None,
                     "ratio": ratio, "level": data.level_of(ratio, edges) if ratio is not None and st in ("확정", "잠정") else None})
    t.step("오늘 5분봉을 30분 칸으로", "일반 계산", [
        why("설계 선택", "끝난 30분 칸은 '확정', 지금 진행 중인 칸은 '잠정'(거래량이 아직 다 안 찼다), 시작 전 칸은 '아직'. "
                       "끝났는데 5분봉이 하나도 없는 칸은 '자료 없음'으로 두고 채점과 갱신에서 뺀다."),
        why("설계 선택", f"평소 거래량은 앞선 {mj.get('window_days', 60)}거래일의 같은 시간대 중앙값이다(지난 장 마감 때 정한 값)."),
    ], outputs=[{"type": "table", "name": "오늘 봉", "columns": ["시간", "거래량", "5분봉 수", "상태", "배율", "단계"],
                 "rows": [[b["slot"], b["volume"], b["n5"], b["status"], round(b["ratio"], 2) if b["ratio"] is not None else None,
                           b["level"]] for b in bars]}],
       source=data.slots_from_5m)

    # 채점: 오늘 봉은 아직 프로토타입에 없다
    cb = model.Codebook(sessions, levels, dim)
    mem = Memory.from_json(mj["memory"])
    th = mj["thresholds"]
    _, vc_, window_, min_days_ = train.settings()
    ref, _ = train.leveled(train.load_store(stock_id), sessions, edges, window_, min_days_)
    ref = [b for b in ref if b["date"] in set(mj["dates"]) and b["level"] is not None]
    train.score_bars(cb, mem, bars, th, ref=ref)
    scored = [b for b in bars if b["score"] is not None]
    t.section("채점")
    t.step("봉 벡터를 만들어 프로토타입과 비교", "비교", [
        why("설계 선택", f"봉 벡터 = 시간대 ⊕ 단계. 프로토타입은 최근 {mj.get('window_days', 60)}거래일 봉의 합이다. 정수 점수(본)와 이진 점수(비교용)를 잰다."),
        why("설계 선택", "판정은 평소보다 많은 봉(배율 > 1)에만 준다. 거래가 마른 봉은 점수가 낮아도 '평소'다."),
        why("설계 선택", "'잠정' 칸은 거래량이 덜 찬 상태라 단계가 낮게 나오기 쉽다. 판정을 확정으로 읽지 않는다."),
    ], outputs=[{"type": "table", "name": "오늘 점수", "columns": ["시간", "상태", "배율", "단계", "정수 점수", "이진 점수", "판정"],
                 "rows": [[b["slot"], b["status"], round(b["ratio"], 2), b["level"], b["score"], b["score_bin"], b["verdict"]] for b in scored]},
                {"type": "value", "name": "이상 경계", "value": th["alert"]},
                {"type": "value", "name": "주의 경계", "value": th["watch"]}],
       source=model.counter_score)

    # 장 마감 뒤: 오늘 봉을 쌓고 기준을 다시 세운다(오늘 더하기, 60일에서 밀려난 날 빼기)
    added = 0
    if closing:
        store = train.add_day(train.load_store(stock_id), bars)
        train.save_store(stock_id, store)
        m2, _, _ = train.build(stock_id, store=store, prev_model=mj, now=real_now)
        added = len(scored)
        last = m2["history"][-1]
        t.section("장 마감 갱신")
        t.step("오늘 봉을 쌓고 기준 다시 세우기", "더하기", [
            why("설계 선택", "오늘 봉을 쌓인 봉에 넣고, 최근 60거래일로 정수 프로토타입, 다음 날 중앙값, 판정 경계를 다시 정한다."),
            why("수학적 사실", "프로토타입은 새 날 봉을 더하고 밀려난 날 봉을 빼면 된다. 자세한 계산은 기준 다시 세우기 기록에 있다."),
        ], outputs=[{"type": "value", "name": "더한 날", "value": ", ".join(last["added"]) if isinstance(last["added"], list) else last["added"]},
                    {"type": "value", "name": "뺀 날(잊기)", "value": ", ".join(last["removed"]) or "없음"},
                    {"type": "value", "name": "프로토타입 봉 수", "value": m2["memory"]["n"]},
                    {"type": "value", "name": "새 이상 경계", "value": m2["thresholds"]["alert"]},
                    {"type": "value", "name": "새 주의 경계", "value": m2["thresholds"]["watch"]}],
           source=train.build)

    # 저장
    live_dir = os.path.join(out, "live")
    os.makedirs(live_dir, exist_ok=True)
    day = {"stock": stock_id, "date": today, "as_of": now.isoformat(timespec="minutes"), "closing": closing,
           "simulated": simulated, "catchup": catchup, "bars": bars, "trace": rel(trace_path)}
    with open(os.path.join(live_dir, f"{today}.json"), "w", encoding="utf-8") as f:
        json.dump(day, f, ensure_ascii=False)
    with open(os.path.join(out, "live.json"), "w", encoding="utf-8") as f:
        json.dump(day, f, ensure_ascii=False)
    train.write_days_index(stock_id)
    t.save(trace_path)
    append_run({"at": real_now.isoformat(timespec="seconds"), "kind": kind, "subject": stock_id,
                "fetched": t.data["log"]["fetched"],
                "failures": [f"{x['what']}: {x['detail']}" for x in t.data["log"]["failures"]],
                "trace": rel(trace_path), "delay_min": delay,
                "note": ("모의 시각 " + now.isoformat(timespec="minutes")) if simulated else
                ((f"따라잡기 {today}: " if catchup else "") + (f"오늘 봉 {added}개 더하고 기준 다시 세움" if added else "더한 봉 없음"))
                if (added or catchup) else None})
    return day


FIXED = False  # 이번 실행에서 야후가 고친 지난 봉을 반영했나


def catch_up(stock_id: str) -> str | None:
    """최근 5일 5분봉을 한 번 받아, 프로토타입에 아직 안 들어간 지난 장날을 날짜 순서로 마감 갱신한다.

    GitHub 예약 실행은 자주 빠지므로, 어느 실행이든 돌기만 하면 빠진 날을 채운다.
    받은 5분봉은 파일로 남겨 오늘 채점에도 그대로 쓴다(두 번 받지 않는다). 그 파일 경로를 돌려준다.
    """
    five = fetch_today(stock_id)
    out = stock_dir(stock_id)
    import tempfile
    path = os.path.join(tempfile.gettempdir(), f"hdc-5d-{stock_id}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"fivemin": five}, f, ensure_ascii=False)
    today = dt.datetime.now(data.KST).strftime("%Y-%m-%d")
    store, changes = train.refresh_store(train.load_store(stock_id), five, today)
    global FIXED
    if changes:
        FIXED = True
        # 야후가 지난 봉을 고쳤다: 쌓인 봉을 고치고, 지난 날 판정과 기준을 처음부터 다시 계산한다
        print("야후가 고친 봉:", changes)
        train.save_store(stock_id, store)
        train.replay(stock_id)
        append_run({"at": dt.datetime.now(data.KST).isoformat(timespec="seconds"), "kind": "volume.fix", "subject": stock_id,
                    "fetched": {}, "failures": [],
                    "note": "야후가 나중에 고친 30분 거래량으로 쌓인 봉을 바꾸고 지난 판정을 다시 계산함: "
                            + ", ".join(f"{d[5:]} {s} {a:,}→{b:,}주" for d, s, a, b in changes)})
    mj = json.load(open(os.path.join(out, "model.json"), encoding="utf-8"))
    last = max(mj.get("dates", [""]))  # 기준에 들어간 마지막 날. 그 뒤 지난 장날은 마감 갱신이 빠진 날이다
    today = dt.datetime.now(data.KST).strftime("%Y-%m-%d")
    for d in sorted({r["date"] for r in five}):
        if last < d < today:
            print(f"따라잡기: {d} 마감 갱신")
            run(stock_id, dt.datetime.fromisoformat(d + "T16:00:00+09:00"), path, catchup=True)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default=None)
    ap.add_argument("--at", default=None)
    ap.add_argument("--raw", default=None)
    a = ap.parse_args()
    cfg = json.load(open(CONFIG, encoding="utf-8"))
    at = dt.datetime.fromisoformat(a.at) if a.at else None
    for sid in ([a.stock] if a.stock else [s["id"] for s in cfg["stocks"]]):
        try:
            raw = a.raw
            if not at and not raw:
                raw = catch_up(sid)
            day = run(sid, at, raw)
            if not at and (FIXED or dt.datetime.now(data.KST).time() >= CLOSE_AFTER):
                # 장 마감 갱신이나 지난 판정 고침 뒤: 이상이 난 묶음마다 리포트를 만들거나 늘린다
                from volume import report
                print("리포트:", report.auto(sid))
            if day:
                for b in day["bars"]:
                    if b["status"] != "아직":
                        print(f"  {b['slot']} {b['status']} {b['volume']:>8,}주 단계 {b['level']} 점수 {b['score']} {b['verdict']}")
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
