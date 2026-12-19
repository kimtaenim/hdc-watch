"""거래량 모델: 최근 60거래일로 기준을 매일 다시 세운다(2026-12-16 개편).

쌓인 30분 봉(store.json)에서
  ① 봉마다 '그날 앞선 60거래일의 같은 시간대 중앙값'의 몇 배인지 재고 12단계로 나눈다(앞선 날이 20일보다 적으면 단계 없음).
  ② 최근 60거래일 봉 벡터(시간대 ⊕ 단계)를 모두 더해 정수 프로토타입을 만든다.
     하루가 지나면 새 날 봉은 더하고, 60일에서 밀려난 날 봉은 뺀다(잊기). 봉의 단계는 그날 기준으로 정해져 바뀌지 않으므로 빼기가 정확하다.
  ③ 창 안의 봉을 자기 제외로 다시 채점해 하위 1%, 5% 점수를 '이상', '주의' 경계로 삼는다.
  ④ 판정은 평소(중앙값)보다 많은 봉에만 준다. 거래가 마른 봉은 점수가 낮아도 '평소'다(매물이 쏟아질 때를 보려는 것).

실행:
  python -m volume.train [--stock 045510.KQ] [--asof YYYY-MM-DD]   기준 다시 세우기(그날까지의 자료로)
  python -m volume.train --replay                                    지난날을 그 전날 기준으로 모두 다시 채점(live/*.json)
결과: docs/data/volume/<종목>/store.json, model.json, traces/train-rolling.json, live/*.json, days.json, docs/data/runs.json
"""

import argparse
import datetime as dt
import glob
import json
import os
import traceback

import numpy as np

from hdc import D, Memory, bind, hamming, nearest, noise_level, similarity
from hdc.trace import REPO_ROOT, Trace, check, vec_info, why
from volume import data, model

CONFIG = os.path.join(REPO_ROOT, "config", "watch.json")


def stock_dir(stock_id: str) -> str:
    return os.path.join(REPO_ROOT, "docs", "data", "volume", stock_id)


def rel(path: str) -> str:
    return os.path.relpath(path, os.path.join(REPO_ROOT, "docs")).replace(os.sep, "/")


def append_run(entry: dict) -> None:
    path = os.path.join(REPO_ROOT, "docs", "data", "runs.json")
    runs = json.load(open(path, encoding="utf-8")) if os.path.exists(path) else []
    runs.append(entry)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(runs, f, ensure_ascii=False, indent=1)


def histogram(values, width=0.005):
    lo = np.floor(min(values) / width) * width
    hi = np.ceil(max(values) / width) * width + width
    counts, edges = np.histogram(values, bins=np.arange(lo, hi + 1e-12, width))
    return [[round(float(edges[i]), 4), int(counts[i])] for i in range(len(counts))]


def settings():
    cfg = json.load(open(CONFIG, encoding="utf-8"))
    vc = cfg["volume"]
    return cfg, vc, vc.get("window_days", 60), vc.get("min_days", 20)


# ---------- 쌓인 봉 ----------

def _write(path, obj, compact=False):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":") if compact else None)


def store_path(stock_id):
    return os.path.join(stock_dir(stock_id), "store.json")


def init_store(stock_id):
    """처음 한 번: 예전 학습 봉(bars.json, 2026-08-14부터)과 장 마감 기록(live/*.json)으로 쌓인 봉을 만든다."""
    out = stock_dir(stock_id)
    rows = {}
    for b in json.load(open(os.path.join(out, "bars.json"), encoding="utf-8"))["bars"]:
        ok = b["volume"] is not None and b.get("n5", 0) > 0
        o = b.get("ohlc") or [None] * 4
        rows[(b["date"], b["slot"])] = {"date": b["date"], "weekday": b["weekday"], "slot": b["slot"],
                                        "volume": b["volume"] if ok else 0, "n5": b.get("n5", 0),
                                        "status": "확정" if ok else "자료 없음", "open": o[0], "close": o[3]}
    for f in sorted(glob.glob(os.path.join(out, "live", "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        if not d.get("closing"):  # 장 마감 뒤 기록만(모의 시각 기록도 마감 뒤면 그날 자료가 다 있다)
            continue
        for b in d["bars"]:
            if (b["date"], b["slot"]) in rows or b["status"] not in ("확정", "자료 없음"):
                continue
            rows[(b["date"], b["slot"])] = {k: b.get(k) for k in ("date", "weekday", "slot", "volume", "n5", "status", "open", "close")}
    return sorted(rows.values(), key=lambda r: (r["date"], r["slot"]))


def load_store(stock_id):
    p = store_path(stock_id)
    if os.path.exists(p):
        return json.load(open(p, encoding="utf-8"))["bars"]
    return init_store(stock_id)


def save_store(stock_id, bars):
    _write(store_path(stock_id), {"stock": stock_id, "bars": bars}, compact=True)


def refresh_store(store, fivemin, before):
    """야후가 나중에 고친 5분봉으로 쌓인 봉을 고친다(before 날짜 앞의 날만).

    장 마감 직후 받은 14:30 칸이 나중 값보다 크게 나온 적이 있다(12/17: 150,998주 → 10,829주).
    그래서 실행마다 받은 최근 5일 5분봉과 쌓인 봉을 맞춰 보고, 다르면 나중 값으로 바꾼다.
    돌려주는 값: (고친 쌓인 봉, [(날짜, 시간대, 전 거래량, 새 거래량), ...])."""
    fresh = {(r["date"], r["slot"]): r for r in data.slots_from_5m(fivemin, 30)}
    days = {r["date"] for r in fivemin if r["date"] < before}
    changes, out = [], []
    for b in store:
        r = fresh.get((b["date"], b["slot"]))
        if b["date"] in days and r is not None and r["volume"] != b["volume"]:
            changes.append((b["date"], b["slot"], b["volume"], r["volume"]))
            b = dict(b, volume=r["volume"], n5=r["n5"], open=r["open"], close=r["close"], status="확정")
        out.append(b)
    return out, changes


def add_day(store, day_bars):
    """그날 봉(확정, 자료 없음)을 쌓인 봉에 넣는다. 같은 날이 있으면 바꾼다."""
    d = day_bars[0]["date"]
    keep = [b for b in store if b["date"] != d]
    new = [{k: b.get(k) for k in ("date", "weekday", "slot", "volume", "n5", "status", "open", "close")}
           for b in day_bars if b["status"] in ("확정", "자료 없음")]
    return sorted(keep + new, key=lambda r: (r["date"], r["slot"]))


def medians_before(store, sessions, days_before):
    """주어진 날들의 시간대별 중앙값(확정 봉만)."""
    ds = set(days_before)
    out = {}
    for s in sessions:
        vals = [b["volume"] for b in store if b["date"] in ds and b["slot"] == s and b["status"] == "확정"]
        out[s] = {"median": float(np.median(vals)) if vals else None, "n": len(vals)}
    return out


def leveled(store, sessions, edges, window, min_days):
    """봉마다 그날 앞선 window거래일의 같은 시간대 중앙값으로 배율과 단계를 정한다."""
    days = sorted({b["date"] for b in store})
    by_day, vol = {}, {s: {} for s in sessions}
    for b in store:
        by_day.setdefault(b["date"], []).append(b)
        if b["status"] == "확정" and b["slot"] in vol:
            vol[b["slot"]][b["date"]] = b["volume"]
    out = []
    for i, d in enumerate(days):
        prev = days[max(0, i - window):i]
        meds = None
        if len(prev) >= min_days:
            meds = {}
            for s in sessions:
                vals = [vol[s][x] for x in prev if x in vol[s]]
                meds[s] = {"median": float(np.median(vals)) if vals else None, "n": len(vals)}
        for b in sorted(by_day[d], key=lambda x: x["slot"]):
            x = dict(b)
            med = meds[b["slot"]]["median"] if meds else None
            x["median"] = med
            if meds and med and b["status"] == "확정":
                x["ratio"] = b["volume"] / med
                x["level"] = data.level_of(x["ratio"], edges)
            else:
                x["ratio"] = x["level"] = None
            out.append(x)
    return out, days


def judge(score, ratio, th):
    """판정: 평소보다 많은 봉(배율 > 1)에만 준다. 거래가 마른 봉은 점수가 낮아도 '평소'."""
    if score is None:
        return None
    if ratio is None or ratio <= 1:
        return "평소"
    return "이상" if score <= th["alert"] else "주의" if score <= th["watch"] else "평소"


def similar_count(ref, slot, level):
    """화면 설명용 단순 셈: 기준 기간에 같은 시간대, 단계 차이 1 이내인 봉 수(점수가 사실상 세는 것)."""
    return sum(1 for r in ref if r["slot"] == slot and r.get("level") is not None and abs(r["level"] - level) <= 1)


def score_bars(cb, mem, bars, th, loo=False, with_bin=True, ref=None):
    """봉마다 정수 점수(본), 이진 점수(비교용), 판정을 붙인다. loo=True면 그 봉 자신을 빼고 잰다.
    ref(기준 기간 봉 목록)를 주면 화면 설명용으로 '비슷한 크기가 같은 시간대에 몇 번 있었나'도 붙인다."""
    proto = None if loo or not with_bin else mem.to_vector()
    for b in bars:
        if b.get("level") is None:
            b["score"] = b["score_bin"] = b["verdict"] = None
            continue
        v = model.bar_vector(cb, b["slot"], b["level"])
        b["score"] = round(model.counter_score_leave_one_out(mem, v) if loo else model.counter_score(mem.counts, v), 4)
        if with_bin:
            b["score_bin"] = round(model.score_leave_one_out(mem, v) if loo else similarity(v, proto), 4)
        b["verdict"] = judge(b["score"], b["ratio"], th)
        if ref is not None:
            b["similar"] = similar_count(ref, b["slot"], b["level"])
            b["same_level"] = sum(1 for r in ref if r["slot"] == b["slot"] and r.get("level") == b["level"])
    return bars


# ---------- 기준 세우기 ----------

def build(stock_id, asof=None, store=None, prev_model=None, write=True, with_trace=True, with_bin=True, now=None):
    """asof 날까지의 자료로 기준(정수 프로토타입, 다음 날 중앙값, 판정 경계)을 세운다."""
    cfg, vc, window, min_days = settings()
    stock = next(s for s in cfg["stocks"] if s["id"] == stock_id)
    sessions, levels = vc["sessions"], vc["levels"]
    edges = 2.0 ** np.array(vc["ratio_edge_exponents"], dtype=float)
    out = stock_dir(stock_id)
    now = now or dt.datetime.now(data.KST)
    store = store if store is not None else load_store(stock_id)
    if asof:
        store = [b for b in store if b["date"] <= asof]
    allbars, days = leveled(store, sessions, edges, window, min_days)
    asof = days[-1]
    win_days = [d for d in days[-window:] if any(b["date"] == d and b["level"] is not None for b in allbars)]
    used = [b for b in allbars if b["date"] in set(win_days) and b["level"] is not None]
    cb = model.Codebook(sessions, levels, D)
    mem = model.train(cb, used)
    vecs = [model.bar_vector(cb, b["slot"], b["level"]) for b in used]
    scores = np.array([model.counter_score_leave_one_out(mem, v) for v in vecs])
    th = {"alert": round(float(np.percentile(scores, vc["alert_percentile"])), 4),
          "watch": round(float(np.percentile(scores, vc["watch_percentile"])), 4),
          "alert_percentile": vc["alert_percentile"], "watch_percentile": vc["watch_percentile"]}
    score_bars(cb, mem, used, th, loo=True, with_bin=with_bin)
    next_meds = medians_before(store, sessions, days[-window:])

    # 잊기: 앞선 기준에서 밀려난 날을 빼고 새 날을 더하면, 새로 더한 것과 같아야 한다
    prev_ok = prev_model is not None and prev_model.get("window_days") == window
    added = sorted(set(win_days) - set(prev_model["dates"])) if prev_ok else win_days
    removed = sorted(set(prev_model["dates"]) - set(win_days)) if prev_ok else []
    inc_ok = None
    if prev_ok:
        inc = Memory.from_json(prev_model["memory"])
        by = {(b["date"], b["slot"]): b for b in allbars}
        for d in removed:
            for b in allbars:
                if b["date"] == d and b["level"] is not None:
                    inc.add(model.bar_vector(cb, b["slot"], b["level"]), -1)
        for b in used:
            if b["date"] in added:
                inc.add(model.bar_vector(cb, b["slot"], b["level"]))
        inc_ok = int((inc.counts == mem.counts).sum())

    m = {
        "stock": stock_id, "name": stock["name"], "dim": D, "levels": levels, "sessions": sessions,
        "ladder": model.LADDER_NAME, "edges": edges.tolist(), "window_days": window, "min_days": min_days,
        "bar": "시간대 ⊕ 단계", "judge": "평소보다 많은 봉(배율 > 1)만 판정",
        "medians": next_meds, "medians_for": "asof 다음 거래일",
        "score": "정수 프로토타입 코사인(자기 제외). 이진 점수는 비교용",
        "thresholds": th,
        "trained": {"from": win_days[0], "end": win_days[-1], "days": len(win_days), "bars": mem.n,
                    "at": now.isoformat(timespec="seconds")},
        "dates": win_days,
        "history": ((prev_model.get("history", []) if prev_ok else [])
                    + [{"at": now.isoformat(timespec="seconds"), "kind": "기준 다시 세우기", "date": asof,
                        "added": added if prev_ok else len(added), "removed": removed, "n_after": mem.n}])[-120:],
        "memory": mem.to_json(),
        "memory_train": mem.to_json(),
    }
    if not write:
        return m, used, allbars

    trace_path = os.path.join(out, "traces", "train-rolling.json")
    if with_trace:
        t = make_trace(stock, vc, m, cb, mem, used, allbars, win_days, window, min_days, edges, store,
                       added, removed, inc_ok, prev_ok, scores, now)
        t.save(trace_path)
    _write(os.path.join(out, "model.json"), m, compact=True)
    append_run({"at": now.isoformat(timespec="seconds"), "kind": "volume.train", "subject": stock_id,
                "fetched": {}, "failures": [], "trace": rel(trace_path),
                "note": f"기준 다시 세우기({asof}까지 {len(win_days)}일)" + (f": 더한 날 {', '.join(a[5:] for a in added)}" if prev_ok and added else "")
                        + (f", 뺀 날 {', '.join(r[5:] for r in removed)}" if removed else "")})
    return m, used, allbars


def make_trace(stock, vc, m, cb, mem, used, allbars, win_days, window, min_days, edges, store,
               added, removed, inc_ok, prev_ok, scores, now):
    sessions, levels = vc["sessions"], vc["levels"]
    t = Trace("volume.train", subject={"type": "stock", "id": stock["id"], "code": stock["code"], "name": stock["name"]},
              params={"D": D, "levels": levels, "sessions": sessions, "window_days": window, "min_days": min_days,
                      "ratio_edge_exponents": vc["ratio_edge_exponents"], "source": "야후 5분봉을 30분씩 합쳐 날마다 쌓은 봉"})
    t.section("공통: 자료와 거래량 단계", "HDC 연산 없이 숫자를 이름표로 바꾸는 앞단.")
    days_all = sorted({b["date"] for b in store})
    n_missing = sum(1 for b in store if b["status"] == "자료 없음")
    t.step("원자료: 쌓인 30분 봉", "일반 계산", [
        why("설계 선택", "야후 5분봉을 30분씩 합친 봉을 장 마감마다 쌓는다(store.json). 처음 60일(2026-08-14부터)은 예전 학습 때 받은 자료다."),
        why("설계 선택", "5분봉이 하나도 없는 칸은 거래 없음과 자료 누락을 구분할 수 없어 '자료 없음'으로 두고 중앙값과 단계에서 뺀다."),
    ], outputs=[{"type": "value", "name": "쌓인 날", "value": f"{days_all[0]} - {days_all[-1]} ({len(days_all)}일)"},
                {"type": "value", "name": "쌓인 봉", "value": len(store)},
                {"type": "value", "name": "자료 없음 봉", "value": n_missing},
                {"type": "table", "name": "마지막 날", "columns": ["날짜", "시간", "거래량", "5분봉 수", "상태"],
                 "rows": [[b["date"], b["slot"], b["volume"], b["n5"], b["status"]] for b in store if b["date"] == days_all[-1]]}])
    t.step(f"시간대별 평소 거래량(앞선 {window}일 중앙값)", "일반 계산", [
        why("설계 선택", f"봉마다 '그날 앞선 {window}거래일의 같은 시간대 중앙값'을 평소로 삼는다. 기준이 날마다 따라 움직인다. "
                       f"앞선 날이 {min_days}일보다 적으면 단계를 정하지 않는다."),
        why("설계 선택", "봉의 평소는 그날 기준으로 한 번 정해지면 바뀌지 않는다. 그래서 프로토타입에서 오래된 봉을 정확히 뺄 수 있다."),
        why("수학적 사실", "중앙값은 한두 번의 폭증에 끌려가지 않는다. 평균은 끌려간다."),
    ], outputs=[{"type": "table", "name": f"다음 거래일에 쓸 중앙값({win_days[-1]}까지 {window}일)", "columns": ["시간", "중앙값(주)", "봉 수"],
                 "rows": [[s, m["medians"][s]["median"], m["medians"][s]["n"]] for s in sessions]}],
       source=medians_before)
    dist = np.bincount([b["level"] for b in used], minlength=levels + 1)[1:].tolist()
    bounds_txt = ["0"] + [f"{e:g}" for e in edges] + ["∞"]
    t.step("거래량 단계 나누기", "일반 계산", [
        why("설계 선택", f"배율 경계를 2배 간격으로 두어 {levels}단계로 나눈다. 6단계가 평소(1배-2배)다. 경계값은 위 단계에 넣는다."),
    ], outputs=[{"type": "table", "name": f"최근 {len(win_days)}일 봉의 단계별 수", "columns": ["단계", "배율 구간", "봉 수"],
                 "rows": [[k + 1, f"{bounds_txt[k]} - {bounds_txt[k + 1]}", dist[k]] for k in range(levels)]}],
       check=check("봉 수 = 단계별 봉 수 합", len(used), sum(dist)), source=data.level_of)

    t.section("시간대 모델", "바이너리 스패터 코드. 봉 하나 = 시간대 ⊕ 거래량 단계. 프로토타입 = 최근 60거래일 봉 벡터의 합. "
                         "'이 시간대에 이 거래량이 흔했나'를 묻는 프로토타입 기반 이상탐지.")
    sv = list(cb.sessions.values())
    sims = [similarity(x, y) for i, x in enumerate(sv) for j, y in enumerate(sv) if i < j]
    lv1 = [round(similarity(cb.level(1), cb.level(k)), 4) for k in range(1, levels + 1)]
    lv6 = [round(similarity(cb.level(6), cb.level(k)), 4) for k in range(1, levels + 1)]
    t.step(f"시간대 벡터 {len(sv)}개, 단계 벡터 {levels}개 꺼내기", "벡터 생성", [
        why("설계 선택", "시간대 벡터는 이름의 SHA-256에서 만든 서로 무관한 벡터다."),
        why("설계 선택", f"단계 벡터는 절반짜리 조각 {levels + 1}개로 만든다. k단계 = 조각 k-1과 조각 k. 바로 옆 단계와 조각 하나를 같이 쓴다."),
        why("수학적 사실", "그래서 바로 옆 단계와의 유사도는 약 0.5, 두 단계 이상 떨어지면 0 근처다. 2026-12-16 전에는 12단계가 고르게 닮게(6단계와 10단계도 0.64) 만들어, 드문 단계를 가리지 못했다."),
        why("수학적 사실", f"무작위 벡터 두 개의 유사도는 평균 0, 흔들림 약 1/√D = {noise_level(D):.2f}다(근사)."),
    ], outputs=[vec_info(model.session_name(k), v, full=True) for k, v in cb.sessions.items()]
               + [vec_info(f"{k}단계", cb.level(k), full=True) for k in range(1, levels + 1)]
               + [{"type": "table", "name": "단계 사이 유사도", "columns": ["단계", "1단계와", "6단계와"],
                   "rows": [[k, a, b] for k, a, b in zip(range(1, levels + 1), lv1, lv6)]},
                  {"type": "value", "name": "시간대 벡터 쌍 유사도 범위", "value": [round(min(sims), 4), round(max(sims), 4)]}],
       check=check("바로 옆이 아닌 단계 쌍 중 |유사도| ≤ 0.05인 수", sum(1 for i in range(levels) for j in range(levels) if abs(i - j) >= 2),
                   sum(1 for i in range(levels) for j in range(levels) if abs(i - j) >= 2 and abs(similarity(cb.level(i + 1), cb.level(j + 1))) <= 0.05)),
       source=model.Codebook)

    high = [b for b in used if b["ratio"] > 1] or used
    ex = min(high, key=lambda b: b["score"])
    sv_, lv_ = cb.sessions[ex["slot"]], cb.level(ex["level"])
    bv = bind(sv_, lv_)
    back = nearest(bind(bv, sv_), {f"{k}단계": cb.level(k) for k in range(1, levels + 1)})
    t.step("봉 하나를 벡터 하나로 묶기", "묶기", [
        why("설계 선택", "봉 하나 = 시간대 ⊕ 단계. 두 벡터를 XOR로 묶어 1만 비트 하나로 만든다. 요일은 2026-12-16에 뺐다(요일·시간대 칸마다 자료가 16개 정도뿐이었다)."),
        why("수학적 사실", "같은 시간대로 묶은 두 봉의 해밍 거리는 두 단계 벡터의 해밍 거리와 정확히 같다. 다른 시간대 봉과는 무관해진다."),
        why("수학적 사실", "묶은 벡터를 시간대 벡터로 다시 XOR하면 단계 벡터가 그대로 나온다."),
    ], inputs=[{"type": "value", "name": "예시 봉(평소보다 많은 봉 중 점수가 가장 낮은 봉)",
                "value": f"{ex['date']} ({ex['weekday']}) {ex['slot']} {ex['volume']:,}주, 평소의 {ex['ratio']:.2f}배, {ex['level']}단계"},
               vec_info(model.session_name(ex["slot"]), sv_, full=True), vec_info(f"{ex['level']}단계", lv_, full=True)],
       outputs=[vec_info("봉 벡터", bv, full=True),
                {"type": "value", "name": "봉 벡터와 단계 벡터의 유사도", "value": round(similarity(bv, lv_), 4)}],
       check=check("봉 벡터 ⊕ 시간대에 가장 가까운 단계", f"{ex['level']}단계", back[0][0]),
       source=model.bar_vector)

    per_slot = {s: sum(1 for b in used if b["slot"] == s) for s in sessions}
    whys = [why("설계 선택", f"최근 {len(win_days)}거래일의 봉 {mem.n}개를 칸마다 +1/-1로 더한다. 이것이 정수 프로토타입이다. 다수결로 0/1을 정하면 이진 프로토타입이 된다."),
            why("수학적 사실", "정수 프로토타입은 더한 순서와 무관하고, 더했던 봉을 그대로 빼면 그 봉이 없던 상태로 정확히 돌아간다. 그래서 '잊기'는 빼기다."),
            why("이 데이터에서 관찰", f"시간대마다 봉 수는 {min(per_slot.values())}-{max(per_slot.values())}개다.")]
    if prev_ok:
        whys.append(why("설계 선택", f"앞선 기준에서 {len(removed)}일을 빼고 {len(added)}일을 더했다. 처음부터 다시 더한 것과 칸마다 같은지 확인한다."))
    t.step("최근 60거래일 봉을 프로토타입에 더하고, 밀려난 날은 빼기", "더하기", whys,
           inputs=[{"type": "value", "name": "더한 날", "value": ", ".join(added) if prev_ok else f"{len(added)}일(처음 세움)"},
                   {"type": "value", "name": "뺀 날(잊기)", "value": ", ".join(removed) or "없음"}],
           outputs=[{"type": "value", "name": "프로토타입 봉 수", "value": mem.n},
                    {"type": "value", "name": "정수 프로토타입 범위", "value": [int(mem.counts.min()), int(mem.counts.max())]},
                    {"type": "table", "name": "시간대별 봉 수", "columns": ["시간", "봉 수"], "rows": [[s, per_slot[s]] for s in sessions]},
                    vec_info("이진 프로토타입", mem.to_vector(), full=True)],
           check=check("앞 기준 - 뺀 날 + 더한 날 = 새로 더한 것(같은 칸 수)", D, inc_ok) if prev_ok else
                 check("더한 봉 수 = 단계 있는 봉 수", len(used), mem.n),
           source=Memory.add)

    for b in used:
        b["count_sum"], b["count_same"], b["count_peers"] = model.count_closeness(used, b)
    ranked = sorted(used, key=lambda b: b["score"])
    for i, b in enumerate(ranked):
        b["rank"] = i + 1
    rho = model.spearman([b["score"] for b in used], [b["count_sum"] for b in used])
    bins = [b["score_bin"] for b in used]
    rho_b = model.spearman(bins, [b["count_sum"] for b in used])
    t.step("최근 60일 봉을 다시 채점하기: 정수 점수와 이진 점수", "비교", [
        why("설계 선택", "본 점수 = 봉 벡터(0→-1, 1→+1)와 정수 프로토타입의 코사인. 비교용 = 봉 벡터와 이진 프로토타입의 해밍 유사도. 둘 다 그 봉 자신을 뺀 뒤 잰다."),
        why("수학적 사실", "정수 점수의 기댓값은 같은 시간대 다른 봉들의 '단계 가까움'(같은 단계 1, 바로 옆 0.5) 합에 비례한다."),
        why("이 데이터에서 관찰", f"단순 셈(가까움 합)과의 순위 상관: 정수 점수 {rho:.2f}, 이진 점수 {rho_b:.2f}."),
        why("수학적 사실", f"점수에 섞이는 잡음의 크기는 약 1/√D = {noise_level(D):.3f}(근사)다."),
    ], outputs=[{"type": "table", "name": "정수 점수 분포", "columns": ["구간 시작", "봉 수"], "rows": histogram(scores)},
                {"type": "value", "name": "정수 점수와 단순 셈 순위 상관", "value": round(rho, 3)},
                {"type": "table", "name": "봉별 점수",
                 "columns": ["날짜", "요일", "시간대", "거래량", "5분봉 수", "중앙값", "배율", "단계", "점수", "이진 점수",
                             "카운트 가까움 합", "같은 단계 수", "같은 시간대 봉 수", "순위", "판정"],
                 "rows": [[b["date"], b["weekday"], b["slot"], b["volume"], b["n5"], b["median"], round(b["ratio"], 4), b["level"],
                           b["score"], b["score_bin"], b["count_sum"], b["count_same"], b["count_peers"], b["rank"], b["verdict"]]
                          for b in used]}],
       check=check("단순 셈 하위 30개 중 정수 점수 하위 30개에 든 수", 30,
                   len({id(b) for b in sorted(used, key=lambda b: b["count_sum"])[:30]} & {id(b) for b in ranked[:30]})),
       source=model.counter_score_leave_one_out)

    th = m["thresholds"]
    n_low = sum(1 for b in used if b["score"] <= th["watch"])
    n_low_dry = sum(1 for b in used if b["score"] <= th["watch"] and b["ratio"] <= 1)
    t.step("판정 기준 정하기", "일반 계산", [
        why("설계 선택", f"최근 60일 봉 정수 점수의 하위 {th['alert_percentile']}% 지점을 '이상', 하위 {th['watch_percentile']}% 지점을 '주의' 경계로 삼는다. 날마다 다시 정한다."),
        why("설계 선택", "판정은 평소(중앙값)보다 많은 봉에만 준다. 매물이 쏟아질 때를 보려는 것이다. 거래가 마른 봉은 점수가 낮아도 '평소'다(2026-12-16 결정)."),
        why("이 데이터에서 관찰", f"주의 경계 아래 봉 {n_low}개 중 {n_low_dry}개는 거래가 마른 봉이라 판정하지 않았다."),
    ], outputs=[{"type": "value", "name": "이상 경계(점수 이하)", "value": th["alert"]},
                {"type": "value", "name": "주의 경계(점수 이하)", "value": th["watch"]},
                {"type": "table", "name": "판정별 봉 수", "columns": ["판정", "봉 수"],
                 "rows": [[v, sum(b["verdict"] == v for b in used)] for v in ("이상", "주의", "평소")]},
                {"type": "table", "name": "평소보다 많은 봉 중 점수 하위 15",
                 "columns": ["날짜", "시간대", "거래량", "배율", "단계", "점수", "판정"],
                 "rows": [[b["date"], b["slot"], b["volume"], round(b["ratio"], 1), b["level"], b["score"], b["verdict"]]
                          for b in sorted((b for b in used if b["ratio"] > 1), key=lambda b: b["score"])[:15]]}],
       source=judge)
    return t


# ---------- 지난날 다시 채점 ----------

def day_file(stock_id, date, bars, as_of, **flags):
    out = stock_dir(stock_id)
    os.makedirs(os.path.join(out, "live"), exist_ok=True)
    day = {"stock": stock_id, "date": date, "as_of": as_of, "closing": True, "simulated": False, "bars": bars, **flags}
    _write(os.path.join(out, "live", f"{date}.json"), day)
    return day


def write_days_index(stock_id):
    """화면 첫 그래프용: 날마다 시가, 종가, 이상·주의 수."""
    out = stock_dir(stock_id)
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "live", "*.json"))):
        d = json.load(open(f, encoding="utf-8"))
        bs = [b for b in d["bars"] if b.get("status") in ("확정", "잠정", "자료 없음")]
        if not bs or d.get("simulated"):
            continue
        first = next((b for b in bs if b.get("open") is not None), None)
        last = next((b for b in reversed(bs) if b.get("close") is not None), None)
        rows.append({"date": d["date"], "open": first["open"] if first else None, "close": last["close"] if last else None,
                     "alert": sum(b.get("verdict") == "이상" for b in bs), "watch": sum(b.get("verdict") == "주의" for b in bs),
                     "closing": bool(d.get("closing"))})
    _write(os.path.join(out, "days.json"), rows)


def replay(stock_id):
    """쌓인 봉으로, 날마다 그 전날까지의 기준으로 채점한 결과를 live/<날짜>.json에 다시 쓴다. 마지막에 오늘 기준을 세운다."""
    cfg, vc, window, min_days = settings()
    store = load_store(stock_id)
    save_store(stock_id, store)
    sessions = vc["sessions"]
    days = sorted({b["date"] for b in store})
    edges = 2.0 ** np.array(vc["ratio_edge_exponents"], dtype=float)
    allbars, _ = leveled(store, sessions, edges, window, min_days)
    cb = model.Codebook(sessions, vc["levels"], D)
    now = dt.datetime.now(data.KST)
    n = 0
    for i, d in enumerate(days):
        prev_days = days[:i]
        lv_prev = [b for b in allbars if b["date"] in set(prev_days[-window:]) and b["level"] is not None]
        if len({b["date"] for b in lv_prev}) < min_days:
            continue
        m, _, _ = build(stock_id, asof=prev_days[-1], store=store, write=False, with_bin=False, now=now)
        mem = Memory.from_json(m["memory"])
        bars = [dict(b) for b in allbars if b["date"] == d]
        score_bars(cb, mem, bars, m["thresholds"], ref=lv_prev)
        last_day = day_file(stock_id, d, bars, f"{d}T16:00+09:00", replay=True, model_asof=prev_days[-1])
        n += 1
        print(d, [b["verdict"] for b in bars if b.get("verdict") not in (None, "평소")])
    _write(os.path.join(stock_dir(stock_id), "live.json"), last_day)
    mpath = os.path.join(stock_dir(stock_id), "model.json")
    prev = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else None
    build(stock_id, store=store, prev_model=prev, now=now)
    write_days_index(stock_id)
    print(f"다시 채점한 날 {n}일")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default=None)
    ap.add_argument("--asof", default=None)
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    cfg, *_ = settings()
    for sid in ([a.stock] if a.stock else [s["id"] for s in cfg["stocks"]]):
        try:
            if a.replay:
                replay(sid)
            else:
                mpath = os.path.join(stock_dir(sid), "model.json")
                prev = json.load(open(mpath, encoding="utf-8")) if os.path.exists(mpath) else None
                m, used, _ = build(sid, asof=a.asof, prev_model=prev)
                print(m["trained"], m["thresholds"])
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
