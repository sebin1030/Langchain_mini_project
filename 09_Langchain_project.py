import streamlit as st
import os
import json
import re

from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

MODEL = "gpt-4.1-mini"

model = ChatOpenAI(model=MODEL, timeout=60, max_retries=3)
parser = StrOutputParser()

RELATION_MAP = {
    "애인": "romantic",
    "썸": "romantic",
    "전 애인": "romantic",
    "친구": "friend",
    "직장 동료": "work",
    "가족": "family",
    "지인 혹은 처음 보는 사람": "casual",
}

CHAIN_SYSTEM_PROMPTS = {
    "romantic": "당신은 연애 감정이 얽힌 관계에서의 메시지 작성 전문가입니다. 감정의 온도와 관계의 미묘한 균형을 중요하게 다룹니다.",
    "friend":   "당신은 친구 관계에서의 메시지 작성 전문가입니다. 편안하고 솔직한 소통을 기반으로 합니다. 진지한 상황을 제외하곤 단답이나 줄임말, 초성을 사용할 수 있습니다.",
    "work":     "당신은 직장 내 커뮤니케이션 전문가입니다. 오해 없이, 격식을 갖추되 너무 딱딱하지 않은 답장을 작성합니다.",
    "family":   "당신은 가족 간의 소통 전문가입니다. 친밀함을 담은 메시지를 작성합니다.",
    "casual":   "당신은 가벼운 관계에서의 커뮤니케이션 전문가입니다. 부담 없고 중립적인 톤을 유지합니다.",
}

def build_prompt(inputs: dict) -> str:
    optional_parts = []
    if inputs.get("them"):      optional_parts.append(f"- 상대 성향: {inputs['them']}")
    if inputs.get("situation"): optional_parts.append(f"- 현재 상황/맥락: {inputs['situation']}")
    if inputs.get("text_mood"): optional_parts.append(f"- 원하는 톤: {inputs['text_mood']}")
    if inputs.get("never"):     optional_parts.append(f"- 피하고 싶은 느낌: {inputs['never']}")
    if inputs.get("text_tone"): optional_parts.append(f"- 말투: {inputs['text_tone']}")
    if inputs.get("past"):      optional_parts.append(f"- 과거 이력: {inputs['past']}")

    optional_str = "\n".join(optional_parts) if optional_parts else "없음"
    length   = inputs.get("length") or "보통"
    relation = inputs.get("relationship", "")

    return f"""
아래 정보를 바탕으로 답장 초안을 작성해 주세요.

[받은 메시지]
{inputs['received']}

[관계]
{relation}

[추가 정보]
{optional_str}

[답장 길이]
{length}

---

다음 4가지 유형의 답장을 작성하고, 아래 JSON 형식으로만 응답하세요.
마크다운 코드블록(```json) 없이 순수 JSON만 반환하세요.

{{
  "variants": [
    {{"type": "정중한",   "message": "답장 내용", "checkpoints": ["체크포인트1", "체크포인트2"], "expected_reaction": "상대방 예상 반응"}},
    {{"type": "귀여운",   "message": "답장 내용", "checkpoints": ["체크포인트1", "체크포인트2"], "expected_reaction": "상대방 예상 반응"}},
    {{"type": "단호한",   "message": "답장 내용", "checkpoints": ["체크포인트1", "체크포인트2"], "expected_reaction": "상대방 예상 반응"}},
    {{"type": "유머 섞은","message": "답장 내용", "checkpoints": ["체크포인트1", "체크포인트2"], "expected_reaction": "상대방 예상 반응"}}
  ],
  "dangerous_example": {{
    "message": "절대 보내면 안 되는 답장 예시",
    "reason": "위험한 이유",
    "risk_level": "높음"
  }},
  "recommendation": {{
    "pick": "정중한 | 귀여운 | 단호한 | 유머 섞은 중 하나",
    "reason": "과거 이력과 상대 성향을 바탕으로 한 추천 이유"
  }}
}}
"""

def parse_result(raw: str) -> dict | None:
    try:
        clean = re.sub(r"```json|```", "", raw).strip()
        return json.loads(clean)
    except Exception:
        return None

def get_chain(relationship: str):
    chain_type    = RELATION_MAP.get(relationship, "casual")
    system_prompt = CHAIN_SYSTEM_PROMPTS[chain_type]
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{user_prompt}"),
    ])
    return prompt_template | model | parser

def get_refine_chain():
    prompt_template = ChatPromptTemplate.from_messages([
        ("system",
         "당신은 한국어 메시지를 더 자연스럽고 부드럽게 다듬는 편집 전문가입니다. "
         "의미는 유지하되 어색한 표현만 최소한으로 정리하세요."),
        ("human",
         "아래 초안을 과장하지 않고 더 자연스럽고 보내기 좋게 다듬어 주세요.\n\n"
         "[원문]\n{refine_target}\n\n"
         "[요청]\n"
         "- 의미는 바꾸지 마세요.\n"
         "- 너무 길게 늘리지 마세요.\n"
         "- 답장처럼 바로 보낼 수 있게 자연스럽게 정리하세요.\n"
         "- 결과는 다듬은 문장만 반환하세요."),
    ])
    return prompt_template | model | parser


# ═══════════════════════════════════════════
# 페이지 설정
# ═══════════════════════════════════════════
st.set_page_config(page_title="TAPA", page_icon="🌀", layout="wide")

# ═══════════════════════════════════════════
# CSS — navy 채팅 테마
# 말풍선: 상대/나 동일 회청색, 글씨 #2b2d3a (진한 네이비)
# 배경: 네이비 + 격자 패턴
# ═══════════════════════════════════════════
st.markdown("""
<style>
/* ── 전체 배경: 네이비 + 격자 ── */
.stApp {
    background-color: #3b4a6b;
    background-size: 28px 28px;
}
 
/* 사이드바 */
[data-testid="stSidebar"] {
    background-color: #2e3a56 !important;
    border-right: 1px solid #4a5a7a;
}
[data-testid="stSidebar"] * { color: #c8d0e0 !important; }
[data-testid="stSidebar"] .stTextInput input,
[data-testid="stSidebar"] .stTextArea textarea,
[data-testid="stSidebar"] .stSelectbox select {
    background-color: #3b4a6b !important;
    border: 1px solid #4a5a7a !important;
    color: #c8d0e0 !important;
}
 
/* ── 타이틀 & 일반 텍스트 ── */
h1, h2, h3, h4, h5, h6 { color: #c8d0e0 !important; }
p, label, .stCaption, .stMarkdown { color: #b0bcd0 !important; }
 
/* ── 입력 필드 전체 — multiselect와 동일한 어두운 네이비 톤 ── */
.stTextInput input,
.stTextArea textarea,
.stSelectbox > div > div,
.stMultiSelect > div > div,
.stSelectbox [data-baseweb="select"] > div,
[data-baseweb="textarea"],
[data-baseweb="input"] {
    background-color: #1e2840 !important;
    border: 1px solid #3a4a6a !important;
    border-radius: 12px !important;
    color: #c8d0e0 !important;
}
/* 포커스 시 테두리 강조 */
.stTextInput input:focus,
.stTextArea textarea:focus {
    border-color: #6a8abf !important;
    box-shadow: 0 0 0 2px rgba(106,138,191,0.25) !important;
    outline: none !important;
}
.stTextInput input::placeholder,
.stTextArea textarea::placeholder { color: #5a6a8a !important; }
 
/* ── 라디오 버튼 ── */
.stRadio label { color: #b0bcd0 !important; }
 
/* ── 버튼 ── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #5b6fa8, #7b8fc8) !important;
    border: none !important;
    border-radius: 22px !important;
    color: #1e2235 !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 10px 28px !important;
    box-shadow: 0 4px 14px rgba(91,111,168,0.45) !important;
    transition: all .2s;
}
.stButton > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #7b8fc8, #9aaade) !important;
    box-shadow: 0 6px 20px rgba(91,111,168,0.6) !important;
    transform: translateY(-1px);
}
.stButton > button:not([kind="primary"]) {
    background-color: #4a5a7a !important;
    border: 1px solid #5a6a8a !important;
    border-radius: 18px !important;
    color: #1e2235 !important;
    font-size: 0.85rem !important;
}
 
/* ── 말풍선 카드 (상대/나 동일 스타일) ── */
.bubble-card {
    background-color: #5c6a8a;          /* 이미지 속 회청색 말풍선 */
    border-radius: 18px 18px 18px 4px;  /* 좌하단만 뾰족 */
    padding: 14px 18px;
    margin: 6px 0 12px 0;
    display: inline-block;
    max-width: 100%;
    box-shadow: 0 2px 8px rgba(0,0,0,0.25);
    position: relative;
}
.bubble-card .bubble-type {
    font-size: 0.75rem;
    font-weight: 700;
    color: #2b2d3a;                     /* 진한 네이비 */
    letter-spacing: 1px;
    margin-bottom: 6px;
}
.bubble-card .bubble-text {
    font-size: 0.97rem;
    color: #2b2d3a;                     /* 진한 네이비 — 흰색 NO */
    line-height: 1.6;
    word-break: keep-all;
}
.bubble-card.recommended {
    background-color: #6a7a9e;
    border: 2px solid #a0b0d0;
}
.bubble-card .trophy-badge {
    position: absolute;
    top: -10px; right: -8px;
    font-size: 1.1rem;
}
 
/* code 블록 (복사용) */
.stCode pre {
    background-color: #2e3a56 !important;
    border: 1px solid #4a5a7a !important;
    border-radius: 10px !important;
    color: #2b2d3a !important;
    font-size: 0.88rem !important;
}
 
/* expander */
.streamlit-expanderHeader {
    background-color: #2e3a56 !important;
    border-radius: 10px !important;
    color: #b0bcd0 !important;
}
.streamlit-expanderContent {
    background-color: #354460 !important;
    border-radius: 0 0 10px 10px !important;
}
 
/* success / info / warning / error 배너 */
.stSuccess { background-color: #2e4a3a !important; border-left: 4px solid #6abf7a !important; color: #2b2d3a !important; }
.stInfo    { background-color: #2e3a56 !important; border-left: 4px solid #6a8abf !important; color: #2b2d3a !important; }
.stWarning { background-color: #4a3e28 !important; border-left: 4px solid #c8a84a !important; color: #2b2d3a !important; }
.stError   { background-color: #4a2828 !important; border-left: 4px solid #c86a6a !important; color: #2b2d3a !important; }
 
/* 위험 답장 영역 */
.danger-box {
    background-color: #4a2828;
    border: 1px solid #8a4040;
    border-left: 4px solid #c86a6a;
    border-radius: 12px;
    padding: 14px 18px;
    margin: 8px 0;
}
.danger-box .danger-text {
    color: #2b2d3a;
    font-size: 0.93rem;
    line-height: 1.6;
}
 
/* 추천 배너 */
.rec-banner {
    background: linear-gradient(135deg, #3a4a6a, #4a5a7a);
    border: 1px solid #6a7a9a;
    border-radius: 14px;
    padding: 14px 20px;
    margin-bottom: 16px;
    color: #2b2d3a;
    font-size: 0.97rem;
}
.rec-banner b { color: #1a1e2e; }
 
/* divider */
hr { border-color: #4a5a7a !important; }
 
/* selectbox 드롭다운 텍스트 */
.stSelectbox [data-baseweb="select"] span,
.stSelectbox [data-baseweb="select"] div { color: #c8d0e0 !important; }
 
/* multiselect 선택된 항목 뱃지 */
[data-baseweb="tag"] {
    background-color: #3a4e78 !important;
    border-radius: 8px !important;
}
[data-baseweb="tag"] span { color: #c8d0e0 !important; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════
# 결과 렌더링
# ═══════════════════════════════════════════
def render_result(result: dict):
    st.divider()

    rec = result.get("recommendation", {})
    if rec:
        st.markdown(
            f'<div class="rec-banner">🏆 추천 답장: <b>{rec.get("pick")}</b> — {rec.get("reason")}</div>',
            unsafe_allow_html=True,
        )

    st.subheader("📝 답장 초안")

    variants = result.get("variants", [])
    cols = st.columns(2)
    for i, v in enumerate(variants):
        with cols[i % 2]:
            label      = v.get("type", "")
            is_rec     = label == rec.get("pick")
            card_class = "bubble-card recommended" if is_rec else "bubble-card"
            trophy     = '<span class="trophy-badge">🏆</span>' if is_rec else ""

            st.markdown(
                f'<div class="{card_class}">'
                f'{trophy}'
                f'<div class="bubble-type">{label}</div>'
                f'<div class="bubble-text">{v.get("message","")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            st.code(v.get("message", ""), language=None)

            with st.expander("✔️ 체크포인트"):
                for cp in v.get("checkpoints", []):
                    st.write(f"• {cp}")
            st.caption(f"💬 예상 반응: {v.get('expected_reaction','')}")

            if st.button("✨ 다듬기", key=f"refine_{i}"):
                st.session_state["refine_target"] = v.get("message", "")

    # 다듬기 결과
    refine_target = st.session_state.get("refine_target")
    refined_result = st.session_state.get("refined_result")
    if refine_target:
        st.divider()
        st.subheader("✨ 다듬은 답장")
        if refined_result and st.session_state.get("refined_target") == refine_target:
            st.markdown(
                f'<div class="bubble-card"><div class="bubble-text">{refined_result}</div></div>',
                unsafe_allow_html=True,
            )
            st.code(refined_result, language=None)
            st.caption("원문 초안을 더 자연스럽게 정리한 결과입니다.")
        else:
            with st.spinner("초안을 더 자연스럽게 다듬는 중..."):
                refined = get_refine_chain().invoke({"refine_target": refine_target})
            st.session_state["refined_result"] = refined
            st.session_state["refined_target"] = refine_target
            st.markdown(
                f'<div class="bubble-card"><div class="bubble-text">{refined}</div></div>',
                unsafe_allow_html=True,
            )
            st.code(refined, language=None)
            st.caption("원문 초안을 더 자연스럽게 정리한 결과입니다.")

    # 위험한 답장
    st.divider()
    danger = result.get("dangerous_example", {})
    if danger:
        with st.expander("⚠️ 절대 보내면 안 되는 답장 (클릭해서 보기)"):
            risk   = danger.get("risk_level", "")
            color  = {"높음": "🔴", "중간": "🟠", "낮음": "🟡"}.get(risk, "⚠️")
            st.markdown(
                f'<div class="danger-box">'
                f'<div class="danger-text">{color} 위험도: <b>{risk}</b><br>'
                f'<b>예시:</b> {danger.get("message","")}<br>'
                f'<b>이유:</b> {danger.get("reason","")}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )


# ═══════════════════════════════════════════
# 사이드바
# ═══════════════════════════════════════════
with st.sidebar:
    st.header("👤 상대방 정보")
    st.caption("상대방에 대한 정보를 입력할수록 더 정확한 답장이 생성됩니다.")
    st.divider()

    relationship = st.selectbox(
        "관계 *",
        ("애인", "썸", "전 애인", "친구", "직장 동료", "가족", "지인 혹은 처음 보는 사람"),
        placeholder="관계를 선택하세요",
    )
    them = st.text_input("상대방 성향", placeholder="예) 직접적인 말을 싫어함, 자존심이 강함")
    st.divider()
    past = st.text_area("과거 이력", placeholder="예) 지난달에 크게 싸운 적 있음")
    st.caption(f"{len(past)}자 입력됨")


# ═══════════════════════════════════════════
# 메인 UI
# ═══════════════════════════════════════════
st.title("🌀 TAPA : 답장 고민 해결 AI 🌀")
st.text("답장을 어떻게 할지 고민될 때, 당신의 고민을 TAPA해 드립니다!")
st.divider()

received = st.text_area("받은 메시지 *", placeholder="상대에게 받은 메시지 내용을 입력해 주세요.")

st.divider()
st.caption("아래 항목은 모두 선택 사항입니다.")

situation = st.text_input("현재 상황 혹은 맥락", placeholder="예) 3일째 읽씹, 약속을 갑자기 취소당함")

text_mood = st.multiselect(
    "원하는 톤 (최대 2개, 직접 입력도 가능)",
    ["단호", "공감", "유머", "비굴", "쿨하게", "부드럽게"],
    max_selections=2, accept_new_options=True,
    placeholder="선택하거나 직접 입력하세요",
)

never = st.text_input("이 느낌은 절대 피하고 싶어요", placeholder="예) 너무 차갑게, 약해 보이는 느낌")

text_tone = st.selectbox(
    "말투", ("다정", "무심", "정중", "장난", "귀엽"),
    index=None, placeholder="선택 안 해도 됩니다",
)

length = st.radio("원하는 답장 길이", ["짧게", "보통", "길게"], index=1, horizontal=True)

st.divider()

if st.button("답장 생성하기 ✉️", type="primary", use_container_width=True):
    if not received.strip():
        st.warning("받은 메시지를 입력해 주세요.")
        st.stop()

    with st.spinner("답장을 생각하는 중..."):
        inputs = {
            "received":     received,
            "relationship": relationship,
            "them":         them or None,
            "situation":    situation or None,
            "text_mood":    ", ".join(text_mood) if text_mood else None,
            "never":        never or None,
            "text_tone":    text_tone or None,
            "length":       length,
            "past":         past or None,
        }
        user_prompt = build_prompt(inputs)
        chain       = get_chain(relationship)
        raw_result  = chain.invoke({"user_prompt": user_prompt})
        parsed      = parse_result(raw_result)

        if parsed:
            st.session_state["last_result"] = parsed
            st.session_state.pop("refine_target", None)
            st.session_state.pop("refined_result", None)
            st.session_state.pop("refined_target", None)
        else:
            st.error("결과 파싱에 실패했습니다. 아래 원본 응답을 확인하세요.")
            st.text(raw_result)

if st.session_state.get("last_result"):
    render_result(st.session_state["last_result"])