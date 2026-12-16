"""거래량 HDC 모델 (Binary Spatter Code). 2026-12-16 개편.

봉 하나 = 시간대 ⊕ 단계 (두 벡터를 XOR로 binding). 요일은 뺐다: 요일·시간대 칸마다 자료가 16개 정도뿐이라 드묾을 가리지 못했다.
단계 벡터는 이웃 단계만 닮는다(바로 옆 0.5, 두 단계 이상 0). 예전에는 12단계가 고르게 닮아 거의 모든 봉이 비슷한 점수를 받았다.
정수 프로토타입 = 최근 60거래일 봉 벡터의 합. 새 날은 더하고, 60일에서 밀려난 날은 뺀다(잊기).
채점 두 가지:
  정수 점수(본 점수): 봉 벡터(±1)와 정수 프로토타입의 코사인.
  이진 점수(비교용): 봉 벡터와 다수결로 만든 0/1 프로토타입의 해밍 유사도.
"""

import numpy as np

from hdc import Memory, bind, local_level_vectors, make_vector, similarity

LADDER_NAME = "거래량단계(이웃만 닮음)"


def session_name(slot: str) -> str:
    return f"시간대:{slot}"


class Codebook:
    """이 모델이 쓰는 모든 기본 벡터. 이름만 알면 어디서든 다시 만들 수 있다."""

    def __init__(self, sessions, levels: int, dim: int, salt: str = ""):
        """salt: 이름 앞에 붙일 글자. 이름을 바꿔 다시 만들면 점수가 얼마나 달라지는지 볼 때만 쓴다."""
        self.dim = dim
        self.sessions = {s: make_vector(salt + session_name(s), dim) for s in sessions}
        self.levels, self.pieces = local_level_vectors(salt + LADDER_NAME, levels, dim)

    def level(self, k: int) -> np.ndarray:  # k는 1부터
        return self.levels[k - 1]


def bar_vector(cb: Codebook, slot: str, level: int) -> np.ndarray:
    """봉 하나를 벡터 하나로: 시간대 ⊕ 단계."""
    return bind(cb.sessions[slot], cb.level(level))


def bip(v: np.ndarray) -> np.ndarray:
    return 2 * v.astype(np.int64) - 1


def train(cb: Codebook, bars) -> Memory:
    """단계가 있는 봉 벡터를 모두 더한다."""
    m = Memory(cb.dim)
    for b in bars:
        if b.get("level") is not None:
            m.add(bar_vector(cb, b["slot"], b["level"]))
    return m


def score(memory_vec: np.ndarray, v: np.ndarray) -> float:
    return similarity(v, memory_vec)


def without(memory: Memory, v: np.ndarray) -> Memory:
    """정수 프로토타입에서 봉 하나를 뺀 것."""
    return Memory(memory.dim, memory.counts - bip(v), memory.n - 1)


def counter_score(counts: np.ndarray, v: np.ndarray) -> float:
    """정수 점수 = 봉 벡터(0→-1, 1→+1)와 정수 프로토타입의 코사인. 범위 -1-1."""
    norm = float(np.sqrt((counts.astype(np.float64) ** 2).sum()))
    return float((bip(v) * counts).sum()) / (np.sqrt(len(v)) * norm) if norm else 0.0


def counter_score_leave_one_out(memory: Memory, v: np.ndarray) -> float:
    return counter_score(without(memory, v).counts, v)


def score_leave_one_out(memory: Memory, v: np.ndarray) -> float:
    """이진 점수(자기 제외): 다수결로 만든 0/1 프로토타입과의 해밍 유사도."""
    return similarity(v, without(memory, v).to_vector())


def closeness(a: int, b: int) -> float:
    """단순 셈의 가까움: 같은 단계 1, 바로 옆 0.5, 그 밖 0. 단계 벡터 유사도와 같은 꼴이다."""
    d = abs(a - b)
    return 1.0 if d == 0 else 0.5 if d == 1 else 0.0


def count_closeness(bars, target):
    """같은 질문을 단순 카운트로: 같은 시간대 다른 봉들과 단계가 얼마나 가까운가.
    돌려주는 값: (가까움 합, 같은 단계 수, 같은 시간대 봉 수)
    정수 점수의 기댓값은 '가까움 합'에 비례한다(다른 시간대 봉은 기댓값 0)."""
    peers = [b["level"] for b in bars
             if b is not target and b.get("level") is not None and b["slot"] == target["slot"]]
    lv = target["level"]
    return float(sum(closeness(p, lv) for p in peers)), sum(p == lv for p in peers), len(peers)


def ranks(x) -> np.ndarray:
    """순위(1부터). 같은 값은 평균 순위를 준다."""
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="stable")
    r = np.empty(len(x))
    r[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        same = x == v
        r[same] = r[same].mean()
    return r


def spearman(x, y) -> float:
    """두 줄 세우기가 얼마나 같은가(순위 상관). 1이면 순서가 완전히 같다."""
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])
