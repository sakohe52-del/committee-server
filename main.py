import os
import time
from typing import List, Optional, Tuple

from fastapi import FastAPI
from pydantic import BaseModel
from openai import OpenAI
from dotenv import load_dotenv
load_dotenv()


# =========================================================
# Config
# =========================================================
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")


# ★ 404で死んでた google/gemma-2-9b-it:free は完全排除済み
# 合議体は OpenRouter中心（6名） + 議長(OpenAI)で7人
DEFAULT_COMMITTEE_MODELS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "google/gemma-3-27b-it:free",
    "qwen/qwen-2.5-14b-instruct:free",
    "qwen/qwen-2.5-7b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
    "meta-llama/llama-3.1-8b-instruct:free",
]

# 投票モデル（OpenRouter側 2名） + OpenAI(1) = 3票
DEFAULT_VOTE_MODELS = [
    "meta-llama/llama-3.3-70b-instruct:free",
    "mistralai/mistral-7b-instruct:free",
]

# 429回避のため「投票用予備候補」を少し広めに持つ（順番に試す）
VOTE_FALLBACK_MODELS = [
    "qwen/qwen-2.5-7b-instruct:free",
    "qwen/qwen-2.5-14b-instruct:free",
    "meta-llama/llama-3.1-8b-instruct:free",
]

COMMITTEE_MODELS = DEFAULT_COMMITTEE_MODELS
VOTE_MODELS = DEFAULT_VOTE_MODELS


# =========================================================
# App / Clients
# =========================================================
app = FastAPI(title="Committee Server", version="0.1.0")
@app.get("/")
def root():
    return {"ok": True, "message": "committee_server running", "docs": "/docs"}

@app.get("/health")
def health():
    return {
        "ok": True,
        "openai_key": bool(OPENAI_API_KEY),
        "openrouter_key": bool(OPENROUTER_API_KEY),
        "openai_model": OPENAI_MODEL,
    }


chair_client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None
router_client = OpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL) if OPENROUTER_API_KEY else None


# =========================================================
# Pydantic (API)
# =========================================================
class ChatRequest(BaseModel):
    message: str
    conversation_id: Optional[str] = None


class MagiVote(BaseModel):
    enabled: bool
    lines: List[str]
    result: str


class ChatResponse(BaseModel):
    answer: str
    magi_vote: MagiVote
    debug_models: List[str] = []
    errors: List[str] = []


# =========================================================
# Error helpers
# =========================================================
def _status_code(e: Exception) -> Optional[int]:
    sc = getattr(e, "status_code", None)
    if isinstance(sc, int):
        return sc
    resp = getattr(e, "response", None)
    if resp is not None:
        sc2 = getattr(resp, "status_code", None)
        if isinstance(sc2, int):
            return sc2
    return None


def _headers(e: Exception) -> dict:
    resp = getattr(e, "response", None)
    if resp is None:
        return {}
    h = getattr(resp, "headers", None)
    return dict(h) if h else {}


def _is_rate_limit(e: Exception) -> bool:
    return (_status_code(e) == 429) or (e.__class__.__name__ in ("RateLimitError",))


def _is_not_found(e: Exception) -> bool:
    return (_status_code(e) == 404) or (e.__class__.__name__ in ("NotFoundError",))


def _retry_sleep_seconds(e: Exception, default_seconds: float) -> float:
    """
    OpenRouter 429 のとき:
      - Retry-After
      - X-RateLimit-Reset (epoch ms)
    を見て待つ。読めなければ default_seconds。
    """
    h = _headers(e)
    ra = h.get("Retry-After") or h.get("retry-after")
    if ra:
        try:
            return max(1.0, float(ra))
        except:
            pass

    xrr = h.get("X-RateLimit-Reset") or h.get("x-ratelimit-reset")
    if xrr:
        try:
            reset_ms = int(xrr)
            now_ms = int(time.time() * 1000)
            wait_s = (reset_ms - now_ms) / 1000.0
            return max(1.0, wait_s + 0.5)
        except:
            pass

    return default_seconds


# =========================================================
# LLM wrappers
# =========================================================
def chair_llm(system: str, user: str, temperature: float = 0.35) -> str:
    if not chair_client:
        raise RuntimeError("OPENAI_API_KEY is not set (chair_llm).")
    resp = chair_client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def router_llm(model: str, system: str, user: str, temperature: float = 0.5) -> str:
    if not router_client:
        raise RuntimeError("OPENROUTER_API_KEY is not set (router_llm).")
    resp = router_client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=temperature,
    )
    return resp.choices[0].message.content.strip()


def router_llm_with_fallback(
    primary_model: str,
    system: str,
    user: str,
    temperature: float = 0.5,
    max_tries_per_model: int = 3,
    backoff_base: float = 1.5,
    candidates: Optional[List[str]] = None,
) -> Tuple[str, str]:
    """
    primary_modelを優先 → candidates（またはCOMMITTEE_MODELS）へフォールバック。
    429: 待って再試行 / 404: 即スキップ。
    戻り値: (text, used_model)
    """
    base_list = candidates if candidates else COMMITTEE_MODELS
    all_candidates = [primary_model] + [m for m in base_list if m != primary_model]

    last_err: Optional[Exception] = None
    for m in all_candidates:
        for attempt in range(1, max_tries_per_model + 1):
            try:
                text = router_llm(m, system=system, user=user, temperature=temperature)
                return text, m
            except Exception as e:
                last_err = e

                if _is_not_found(e):
                    break

                if _is_rate_limit(e):
                    sleep_s = _retry_sleep_seconds(e, default_seconds=backoff_base ** attempt)
                    time.sleep(sleep_s)
                    continue

                time.sleep(min(6.0, backoff_base ** attempt))

    if last_err:
        raise last_err
    raise RuntimeError("router_llm_with_fallback: no candidates available.")


# =========================================================
# MAGI: vote eligibility
# =========================================================
def should_vote(q: str) -> bool:
    s = (q or "").strip()
    if not s:
        return False

    triggers = [
        "べき", "すべき", "したほうがいい", "やるべき", "導入すべき",
        "賛成", "反対", "可決", "否決", "問題ない", "いい", "あり", "なし",
    ]
    if "？" in s or "?" in s:
        return True
    return any(t in s for t in triggers)


# =========================================================
# Committee (7) + Chair integration
# =========================================================
def committee_7_answer(q: str) -> Tuple[str, List[str], List[str]]:
    """
    合議体 7人:
      - 6名: OpenRouter（COMMITTEE_MODELS）
      - 1名: OpenAI（議長/統合）
    """
    errors: List[str] = []
    debug: List[str] = []

    memos: List[str] = []

    # 6人分メモを集める（OpenRouter）
    for i, model in enumerate(COMMITTEE_MODELS[:6], start=1):
        sys = f"あなたは合議体メンバー{i}。質問に対して、短いメモを作る。結論→理由→注意点を簡潔に。"
        try:
            memo, used_model = router_llm_with_fallback(
                primary_model=model,
                system=sys,
                user=f"質問:\n{q}\n\n短いメモで。",
                temperature=0.4,
                candidates=COMMITTEE_MODELS,  # 合議体内で回す
            )
            debug.append(used_model)
            memos.append(f"[Member{i} | {used_model}]\n{memo}")
        except Exception as e:
            errors.append(f"committee member {i} failed: {e.__class__.__name__}: {str(e)}")
            debug.append("FAILED")

    # 議長（OpenAI）が統合して最終回答
    chair_sys = (
        "あなたは議長（編集長）。合議体メモを統合して最終回答。\n"
        "- まず結論を1〜3行\n"
        "- 次に具体策（箇条書き）\n"
        "- 注意点（危険/不確実）は明確に\n"
        "- 追加で確認したい質問は最大2つ\n"
        "読みやすく、初心者に優しく。"
    )
    try:
        final = chair_llm(
            system=chair_sys,
            user=f"質問:\n{q}\n\n--- 合議体メモ ---\n" + "\n\n".join(memos) + "\n\n--- 最終回答 ---",
            temperature=0.35,
        )
        debug.insert(0, f"OpenAI:{OPENAI_MODEL}")
        return final, debug, errors
    except Exception as e:
        errors.append(f"chair integration failed: {e.__class__.__name__}: {str(e)}")
        # 議長が死んだときの最小フォールバック
        fallback = "（議長の統合に失敗しました。合議体メモのみ取得できています。ログを確認してください。）"
        debug.insert(0, f"OpenAI:{OPENAI_MODEL} FAILED")
        return fallback, debug, errors


# =========================================================
# MAGI (保留ゼロ版)
# =========================================================
VOTE_SYSTEM_STRICT = """あなたは投票者です。
質問に対して、必ず次のどちらか「1語だけ」で答えてください：
- 賛成
- 反対

ルール:
- 理由や説明は禁止。1語のみ。
- 「保留」「条件付き」「わからない」などは禁止。
- 迷っても必ずどちらかを選んでください。
"""


def _normalize_vote_strict(text: str) -> str:
    t = (text or "").strip()
    if ("賛成" in t) and ("反対" in t):
        return "INVALID"
    if "賛成" in t:
        return "賛成"
    if "反対" in t:
        return "反対"
    return "INVALID"


def _vote_openai_strict(q: str, retries: int = 2) -> Tuple[str, str]:
    last_err = ""
    for attempt in range(retries + 1):
        try:
            raw = chair_llm(
                system=VOTE_SYSTEM_STRICT,
                user=f"質問:\n{q}\n\n出力は1語のみ。",
                temperature=0.0 if attempt > 0 else 0.2,
            )
            v = _normalize_vote_strict(raw)
            if v != "INVALID":
                return v, ""
            last_err = f"invalid vote output: {raw!r}"
        except Exception as e:
            last_err = f"{e.__class__.__name__}: {str(e)}"
        time.sleep(0.4 + 0.6 * attempt)
    return "INVALID", last_err


def _vote_router_strict(q: str, model: str, retries: int = 2) -> Tuple[str, str]:
    last_err = ""
    for attempt in range(retries + 1):
        try:
            raw = router_llm(
                model=model,
                system=VOTE_SYSTEM_STRICT,
                user=f"質問:\n{q}\n\n出力は1語のみ。",
                temperature=0.0 if attempt > 0 else 0.2,
            )
            v = _normalize_vote_strict(raw)
            if v != "INVALID":
                return v, ""
            last_err = f"invalid vote output: {raw!r}"
        except Exception as e:
            last_err = f"{e.__class__.__name__}: {str(e)}"
        time.sleep(0.8 + 1.2 * attempt)
    return "INVALID", last_err


def magi_vote_3(q: str) -> Tuple[MagiVote, List[str], List[str]]:
    """
    投票3名（保留ゼロ版）:
      - OpenAI 1名
      - OpenRouter 2名（失敗したら別モデルへ差し替え）
      - 2名揃わなければ OpenAI が代理投票で埋める
      - 同数 → 議長決裁（賛成/反対の二択）
    """
    errors: List[str] = []
    used: List[str] = []
    lines: List[str] = []

    agree = 0
    disagree = 0

    # 1) OpenAI 1票（必ず作る）
    v_openai, err = _vote_openai_strict(q, retries=2)
    used.append(f"VOTER(OpenAI:{OPENAI_MODEL})")
    if v_openai == "INVALID":
        errors.append("vote openai failed: " + (err or "unknown"))
        v_openai = "賛成"  # 最終フォールバック
        lines.append("OpenAI（議長枠）: 賛成（強制フォールバック）")
        agree += 1
    else:
        lines.append(f"OpenAI（議長枠）: {v_openai}")
        agree += 1 if v_openai == "賛成" else 0
        disagree += 1 if v_openai == "反対" else 0

    # 2) OpenRouter 2票（候補を広めにして埋める）
    router_candidates = []
    for m in (VOTE_MODELS + VOTE_FALLBACK_MODELS):
        if m not in router_candidates:
            router_candidates.append(m)

    router_votes: List[Tuple[str, str]] = []
    for model in router_candidates:
        if len(router_votes) >= 2:
            break
        v, err = _vote_router_strict(q, model=model, retries=2)
        used.append(f"VOTER(OpenRouter:{model})" + (" FAILED" if v == "INVALID" else ""))
        if v == "INVALID":
            errors.append(f"vote router failed ({model}): " + (err or "unknown"))
            continue
        router_votes.append((model, v))

    # 2-2) 足りない分は OpenAI が代理投票で埋める（保留ゼロ）
    while len(router_votes) < 2:
        v_proxy, err = _vote_openai_strict(q, retries=2)
        used.append(f"VOTER(OpenAI-PROXY:{OPENAI_MODEL})" + (" FAILED" if v_proxy == "INVALID" else ""))
        if v_proxy == "INVALID":
            errors.append("vote openai proxy failed: " + (err or "unknown"))
            v_proxy = "賛成"  # 最終フォールバック
            router_votes.append(("OpenAI代理票", v_proxy))
            break
        router_votes.append(("OpenAI代理票", v_proxy))

    # 集計
    for model, v in router_votes:
        lines.append(f"{model}: {v}")
        agree += 1 if v == "賛成" else 0
        disagree += 1 if v == "反対" else 0

    # 判定
    if agree > disagree:
        result = f"結果：賛成{agree} / 反対{disagree} で可決"
        return MagiVote(enabled=True, lines=lines, result=result), used, errors
    if disagree > agree:
        result = f"結果：反対{disagree} / 賛成{agree} で否決"
        return MagiVote(enabled=True, lines=lines, result=result), used, errors

    # 同数 → 議長決裁（二択）
    try:
        tiebreak_raw = chair_llm(
            system="あなたは議長。投票が同数のとき、必ず「賛成」か「反対」の1語だけで最終決裁せよ。理由禁止。",
            user=f"質問:\n{q}\n\n投票は同数でした。最終決裁を1語で。",
            temperature=0.0,
        )
        tb = _normalize_vote_strict(tiebreak_raw)
        if tb == "INVALID":
            errors.append("tiebreak invalid output: " + repr(tiebreak_raw))
            tb = "賛成"
        lines.append(f"議長決裁: {tb}")
        if tb == "賛成":
            return MagiVote(enabled=True, lines=lines, result="結果：同数のため議長決裁 → 賛成（可決）"), used, errors
        return MagiVote(enabled=True, lines=lines, result="結果：同数のため議長決裁 → 反対（否決）"), used, errors
    except Exception as e:
        errors.append(f"tiebreak failed: {e.__class__.__name__}: {str(e)}")
        lines.append("議長決裁: 賛成（例外フォールバック）")
        return MagiVote(enabled=True, lines=lines, result="結果：同数だが議長決裁で例外 → 賛成（可決）"), used, errors


# =========================================================
# Health check (便利)
# =========================================================
@app.get("/health")
def health():
    return {
        "ok": True,
        "openai_key": bool(OPENAI_API_KEY),
        "openrouter_key": bool(OPENROUTER_API_KEY),
        "openai_model": OPENAI_MODEL,
        "committee_models": COMMITTEE_MODELS,
        "vote_models": VOTE_MODELS,
    }


# =========================================================
# Endpoint
# =========================================================
@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    q = (req.message or "").strip()
    all_errors: List[str] = []

    # 1) 合議体（7）→最終回答
    answer, committee_debug, committee_errors = committee_7_answer(q)
    all_errors.extend(committee_errors)

    # 2) 投票（条件付き）
    if should_vote(q):
        magi, vote_debug, vote_errors = magi_vote_3(q)
        all_errors.extend(vote_errors)
        debug = ["CHAIR(OpenAI)"] + committee_debug + vote_debug
    else:
        magi = MagiVote(enabled=False, lines=[], result="（この質問は多数決の対象外）")
        debug = ["CHAIR(OpenAI)"] + committee_debug

    return ChatResponse(
        answer=answer,
        magi_vote=magi,
        debug_models=debug,
        errors=all_errors,
    )
