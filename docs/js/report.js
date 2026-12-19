// 거래량 리포트: 며칠을 골라 그래프, HDC 계산 과정, 브라우저 재계산 확인을 한 화면에.
import * as H from "./hdc.js";
import { dayCharts, dayTable, shown, why, BIG } from "./volchart.js";

const el = (tag, attrs = {}, ...kids) => {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k instanceof Node ? k : document.createTextNode(String(k)));
  return e;
};
const num = (v) => (v == null ? "-" : Math.round(v).toLocaleString("ko-KR"));
const won = (v) => (v == null ? "-" : `${num(v)}원`);
const DAILY0 = { open: null, close: null, volume: null };
const pct = (a, b) => (a && b ? `${b >= a ? "+" : ""}${(((b - a) / a) * 100).toFixed(1)}%` : "-");
const md = (d) => `${+d.slice(5, 7)}/${+d.slice(8, 10)}`;
const CFG = window.REPORT || {};
const BASE = CFG.base || "";
const DIR = BASE + "data/volume/045510.KQ/reports/";

function bitRows(rows, dim, n = 4, tail = 4) {
  const cols = [...Array(n).keys(), null, ...Array.from({ length: tail }, (_, i) => dim - tail + i)];
  const head = el("tr", {}, el("th", {}, "칸"), cols.map((c) => el("th", { class: "pos" }, c === null ? "" : c + 1)));
  const body = rows.map((r) => el("tr", { class: r.line ? "result" : "" }, el("th", { class: "rname" }, r.name),
    cols.map((c) => c === null ? el("td", { class: "dots" }, "···")
      : el("td", {}, r.vals ? (r.vals[c] > 0 ? `+${r.vals[c]}` : `${r.vals[c]}`) : r.bits[c]))));
  return el("div", { class: "bitrows" }, el("table", {}, el("thead", {}, head), el("tbody", {}, body)));
}

function table(cols, rows) {
  return el("div", { class: "table-wrap" }, el("table", { class: "coltable" },
    el("thead", {}, el("tr", {}, cols.map((c) => el("th", {}, c)))),
    el("tbody", {}, rows.map((r) => el("tr", {}, r.map((c) => el("td", {}, c)))))));
}

const panel = (title, ...kids) => el("section", { class: "panel" }, el("h2", {}, title), ...kids);
const p = (text, cls = "lead") => el("p", { class: cls }, text);
// 계산 부분은 접어 두고, 누르면 펼친다.
const fold = (title, label, ...kids) => el("section", { class: "panel" }, el("h2", {}, title),
  el("details", { class: "more" }, el("summary", {}, label), ...kids));

// 정수 점수: 봉 벡터(1→+1, 0→-1)와 정수 프로토타입의 코사인.
function score(counts, v) {
  let dot = 0, sq = 0;
  for (let i = 0; i < counts.length; i++) { dot += (v[i] ? 1 : -1) * counts[i]; sq += counts[i] * counts[i]; }
  return { dot, norm: Math.sqrt(sq), s: sq ? dot / (Math.sqrt(counts.length) * Math.sqrt(sq)) : 0 };
}
function judge(s, ratio, th) {
  if (ratio == null || ratio <= 1) return "평소";
  return s <= th.alert ? "이상" : s <= th.watch ? "주의" : "평소";
}

async function list(idx) {
  const root = document.getElementById("report");
  document.getElementById("title").textContent = "거래량 리포트";
  document.getElementById("sub").textContent = "HDC가 '이상'을 낸 날과, 그 앞뒤로 이상·주의가 이어진 날을 묶어 자동으로 만든 리포트입니다.";
  root.replaceChildren(panel("리포트 목록", el("ul", { class: "rep-list lead" },
    [...idx].reverse().map((r) => el("li", {}, el("a", { href: `${r.id}/` }, `${md(r.from)}-${md(r.to)}`),
      ` ${r.name ?? ""} 이상 ${r.alert ?? "-"}, 주의 ${r.watch ?? "-"}`)))));
}

async function main() {
  const idx = await (await fetch(DIR + "index.json", { cache: "no-cache" })).json();
  if (CFG.list) return list(idx);
  const want = CFG.id || new URLSearchParams(location.search).get("r");
  const pick = idx.find((x) => x.id === want || x.file === want) || idx[idx.length - 1];
  const R = await (await fetch(DIR + pick.file, { cache: "no-cache" })).json();
  R.before.daily ||= DAILY0;
  for (const d of R.days) d.daily ||= DAILY0;
  const root = document.getElementById("report");
  root.textContent = "";

  document.getElementById("title").textContent = `${R.name}(${R.code}) 거래량 리포트: ${md(R.from)}-${md(R.to)}`;
  document.getElementById("sub").textContent =
    `30분 봉마다 "이 시간대에 이만한 거래량이 드물었나"를 초차원 벡터(HDC, ${num(R.dim)}칸)로 판정했습니다.`;

  // ---------- ① 요약 ----------
  let prev = R.before.daily.close;
  const sumRows = R.days.map((d) => {
    const c = { 이상: 0, 주의: 0, "큼·흔함": 0 };
    for (const b of d.bars) if (c[shown(b)] != null) c[shown(b)]++;
    const row = [`${md(d.date)}(${d.weekday})`, won(d.daily.close), pct(prev, d.daily.close), num(d.daily.volume), c.이상, c.주의, c["큼·흔함"]];
    prev = d.daily.close;
    return row;
  });
  const flagged = R.days.flatMap((d) => d.bars.filter((b) => b.verdict !== "평소"));
  const bigs = R.days.flatMap((d) => d.bars.filter((b) => b.ratio != null && b.ratio >= BIG));
  root.append(panel("① 요약",
    p(`${md(R.before.date)} 종가 ${won(R.before.daily.close)}, 하루 거래량 ${num(R.before.daily.volume)}주였던 종목이 사흘 동안 ${pct(R.before.daily.close, R.days[R.days.length - 1].daily.close)} 올랐습니다. 사흘 36개의 30분 중 평소의 ${BIG}배 이상이 ${bigs.length}개였고, HDC는 그중 ${flagged.length}개를 '드물다'(이상·주의)로 골랐습니다.`),
    table(["날", "종가", "전날 대비", "하루 거래량", "이상", "주의", "큼·흔함"], sumRows),
    p("종가와 하루 거래량은 야후 일봉 값입니다. 이상·주의·큼·흔함은 30분 봉 개수입니다.", "hint")));

  // ---------- ② 그래프 ----------
  const g = panel("② 날마다 30분 거래량",
    p(`막대 높이는 30분 동안 거래된 주식 수, 색은 판정입니다. 회색은 평소, 주황은 주의, 빨강은 이상, 파랑은 평소의 ${BIG}배 이상이지만 그 시간대에 흔했던 크기입니다. 점선은 그 시간의 평소 거래량(앞선 ${R.window_days}거래일 중앙값)입니다.`));
  for (const d of R.days) {
    const medians = Object.fromEntries(d.bars.map((b) => [b.slot, b.median]));
    g.append(el("h3", {}, `${md(d.date)}(${d.weekday}) 종가 ${won(d.daily.close)}`),
      dayCharts(d.bars, medians), dayTable(d.bars, medians, true));
  }
  root.append(g);

  // ---------- ③ HDC 계산 ----------
  const pieces = await H.localLevels(R.ladder, R.levels, R.dim);
  const slotVec = {};
  for (const s of R.sessions) slotVec[s] = await H.makeVector(`시간대:${s}`, R.dim);
  const all = R.days.flatMap((d) => d.bars.filter((b) => b.level != null).map((b) => ({ d, b })));
  const rare = all.filter((x) => x.b.verdict === "이상").sort((a, b) => a.b.score - b.b.score)[0];
  const common = all.filter((x) => shown(x.b) === "큼·흔함").sort((a, b) => b.b.ratio - a.b.ratio)[0];

  const steps = fold("③ HDC로 어떻게 판정했나", "계산 과정 펼쳐 보기",
    p(`모든 계산은 ${num(R.dim)}개의 0과 1로 된 벡터로 합니다. 같은 이름은 언제 어디서 만들어도 같은 벡터가 나옵니다(이름을 해시 함수에 넣어 만듦). 아래 숫자는 이 브라우저가 지금 직접 다시 계산한 것입니다.`),
    el("ol", { class: "lead" }, el("li", {}, el("b", {}, "벡터 생성: "), `시간대 12개, 거래량 단계 ${R.levels}개에 벡터를 하나씩 만든다. 단계 벡터는 바로 옆 단계와만 절반이 같다.`), el("li", {}, el("b", {}, "묶기: "), "봉 하나 = 시간대 벡터와 단계 벡터를 칸마다 비교해 같으면 0, 다르면 1"), el("li", {}, el("b", {}, "더하기: "), `앞선 ${R.window_days}거래일의 봉 벡터를 모두 더해(1은 +1, 0은 -1) 정수 프로토타입 하나를 만든다`), el("li", {}, el("b", {}, "비교: "), "오늘 봉 벡터와 프로토타입의 코사인을 잰다. 흔했던 봉일수록 높다"), el("li", {}, el("b", {}, "판정: "), "점수가 앞선 기간 봉들의 하위 1% 이하면 이상, 5% 이하면 주의. 평소보다 많은 봉만 판정")));
  const ex = el("div", { class: "two" });
  for (const [title, x] of [["가장 드문 봉", rare], ["큰데 흔한 봉", common]]) {
    if (!x) continue;
    const { d, b } = x;
    const sv = slotVec[b.slot], lv = pieces.vectors[b.level - 1];
    const bar = H.bind(sv, lv);
    const r = score(d.memory.counts, bar);
    const v = judge(r.s, b.ratio, d.thresholds);
    const near = [b.level - 1, b.level + 1].filter((k) => k >= 1 && k <= R.levels)
      .map((k) => `${k}단계와 ${H.similarity(lv, pieces.vectors[k - 1]).toFixed(2)}`).join(", ");
    const far = b.level > 3 ? `, ${b.level - 3}단계와 ${Math.abs(H.similarity(lv, pieces.vectors[b.level - 4])).toFixed(2)}` : "";
    ex.append(el("div", { class: "ex" },
      el("h3", {}, `${title}: ${md(d.date)} ${b.slot}`),
      p(`거래량 ${num(b.volume)}주, 평소(${num(b.median)}주)의 ${b.ratio.toFixed(1)}배라서 ${b.level}단계입니다.`, "hint"),
      el("div", {}, el("span", { class: "step-no" }, "1·2"), `시간대 ⊕ 단계 = 봉 벡터 (닮음: ${near}${far})`),
      bitRows([
        { name: `시간대 ${b.slot}`, bits: sv },
        { name: `${b.level}단계`, bits: lv },
        { name: "봉 벡터", bits: bar, line: true },
      ], R.dim),
      el("div", {}, el("span", { class: "step-no" }, "3"), `프로토타입: ${md(d.window[0])}-${md(d.window[1])} 봉 ${num(d.memory.n)}개를 더한 정수`),
      bitRows([{ name: "프로토타입", vals: d.memory.counts }], R.dim),
      el("div", {}, el("span", { class: "step-no" }, "4"),
        `점수 = 내적 ${num(r.dot)} ÷ (√${num(R.dim)} × ${num(r.norm)}) = ${r.s.toFixed(4)}`),
      el("div", {}, el("span", { class: "step-no" }, "5"),
        `기준: 이상 ${d.thresholds.alert} 이하, 주의 ${d.thresholds.watch} 이하 → `, el("b", {}, shown({ ...b, verdict: v }))),
      p(why(b), "hint")));
  }
  steps.querySelector("details").append(ex);
  root.append(steps);

  // ---------- ④ 확인 ----------
  let maxDiff = 0, verdictOk = 0;
  for (const { d, b } of all) {
    const s = score(d.memory.counts, H.bind(slotVec[b.slot], pieces.vectors[b.level - 1])).s;
    maxDiff = Math.max(maxDiff, Math.abs(s - b.score));
    if (judge(s, b.ratio, d.thresholds) === b.verdict) verdictOk++;
  }
  const ok = maxDiff < 1e-4 && verdictOk === all.length;
  root.append(fold("④ 브라우저에서 다시 계산해 맞춰 보기", `결과: ${ok ? "모두 일치" : "어긋난 곳이 있습니다"} (펼쳐 보기)`,
    p(`서버(파이썬)가 GitHub에서 계산해 둔 ${all.length}개 봉의 점수와 판정을, 이 브라우저가 벡터를 처음부터 다시 만들어 계산한 값과 비교했습니다.`),
    table(["비교", "결과", "기준"], [
      ["점수 최대 차이", maxDiff.toExponential(1), "0.0001 미만"],
      ["판정 일치", `${verdictOk}/${all.length}`, `${all.length}/${all.length}`],
    ]),
    el("p", { class: ok ? "ok" : "bad" }, ok ? "모두 일치" : "어긋난 곳이 있습니다")));

  // ---------- ⑤ 한계 ----------
  const sums = R.days.map((d) => [`${md(d.date)}`, num(d.daily.volume), num(d.bars.reduce((a, b) => a + (b.volume || 0), 0))]);
  root.append(panel("⑤ 알아 둘 점",
    el("ul", {},
      el("li", {}, "30분 봉은 09:00-15:00만 씁니다. 15:00-15:30(장 마감 동시호가 포함)은 빠져서 하루 거래량과 차이가 납니다."),
      el("li", {}, "판정은 평소보다 많은 쪽만 합니다. 거래가 말라 버린 봉은 늘 평소입니다."),
      el("li", {}, `'큼·흔함'은 평소의 ${BIG}배 이상이지만 앞선 ${R.window_days}거래일 같은 시간대에 비슷한 크기가 여러 번 있었던 봉입니다. HDC는 크기가 아니라 드묾을 봅니다.`),
      el("li", {}, "야후는 장 마감 직후 준 5분봉을 나중에 고치기도 합니다. 12/17 14:30 칸은 처음에 150,998주로 받았다가 다음 날 10,829주로 고쳐졌습니다. 지금은 실행마다 지난 5일 자료를 다시 받아 고친 값으로 판정을 다시 계산합니다."),
      el("li", {}, "몇 개 계좌가 거래했는지는 이 자료로 알 수 없습니다."),
      el("li", {}, "날마다 그 전날까지의 자료로만 판정했습니다. 그날 자료는 그날 판정에 쓰지 않았습니다.")),
    table(["날", "야후 일봉 거래량", "30분 봉 합"], sums)));
}

main().catch((e) => {
  document.getElementById("report").textContent = `불러오지 못했습니다: ${e.message}`;
});
