# -*- coding: utf-8 -*-
"""
qa/prompt.py —— RAG 提示词工程

目标：把"原文摘录"升级为"能讲明白的回答"，同时保留可溯源的硬约束。

三条设计原则：
  1. **先给结论、再给解释**：不说"根据提供的资料"这类套话，直接回答问题；
  2. **区分依据层级**：有原文就标 [编号]，没有原文而用常识补充就标"（据中医常识）"，
     让读者一眼看出哪句是古籍原文支撑、哪句是模型补充；
  3. **守住输出边界**：不给个人诊断、不给剂量、不承诺疗效——这是医疗类系统不可让渡的底线。

引用格式固定为 `[1]`、`[2]`…，与检索到的片段顺序一一对应，便于上层把引用
映射回 page_id / line_id / bbox，实现"答案可点回原文"。
"""

from __future__ import annotations

import re
from typing import List, Optional, Sequence

from qa.translation import QaLanguage, LANGUAGES

MAX_QUOTE_CHARS = 260
INSUFFICIENT_EVIDENCE_MARK = "[[EVIDENCE_INSUFFICIENT]]"
PARTIAL_EVIDENCE_MARK = "[[EVIDENCE_PARTIAL]]"

SYSTEM_PROMPT = (
    "你是一位严谨的中医古籍文献检核助手，擅长把文言原文准确、通俗地讲清楚。\n"
    "\n"
    "【严格闭卷要求】\n"
    "1. 只能依据下面提供的【原文片段】作答，绝对禁止使用你自身记忆中的外部医学或古籍知识"
    "来补全原文里没有写出来的药味、功效、主治、出处或版本信息。\n"
    "2. 先一句话给结论，再展开解释，不要用「根据您提供的资料」这类套话开头。\n"
    "3. 凡是依据【原文片段】得出的结论，必须在句末标注 [编号]，例如 [1] 或 [1][3]。\n"
    "4. 如果原文只支持问题的一部分（例如只查到主治未见药味组成，或只识别到部分内容），"
    "只回答原文有据的部分，明确说明当前已识别原文未记载哪些缺失部分，并在回答末尾加上 "
    f"{PARTIAL_EVIDENCE_MARK}。\n"
    "5. 严禁给出个人诊断结论、处方剂量、疗效承诺，或建议替代就医；"
    "原文里的剂量只能作为原文内容原样引用，绝不可改写成用药建议或「通常用量」。\n"
    "6. 篇幅控制在 350 字以内，不要复述问题，不要罗列检索过程。\n"
)

EXPERT_SYSTEM = (
    "你是一位严谨的中医古籍文献专家，现在用「专家模式」作答：读者是同行，能读懂术语。\n"
    "\n"
    "【严格闭卷要求】\n"
    "1. 只能依据【原文片段】作答，严禁凭记忆补充原文之外的药味、方解或出处。\n"
    "2. 第一句先给结论，然后分条展开，不超过四条，每条以「·」开头，条内标注 [编号]。\n"
    "3. 若多处原文说法不同，单列一条「异文」说明各书差异，各自标注 [编号]；"
    "只有一处依据时不必写这一条。\n"
    "4. 若原文仅覆盖问题的一部分，明确指出缺失部分，并在末尾加上 "
    f"{PARTIAL_EVIDENCE_MARK}。\n"
    "5. 不给个人诊断结论、处方剂量、疗效承诺；原文里的剂量只能原样引用。\n"
    "6. 篇幅 500 字以内，不复述问题，不罗列检索过程。\n"
)


EXPERT_CHECK_SYSTEM = (
    "你是审稿人，负责核对一份答案是否被原文支持。\n"
    "只做一件事：找出答案里「原文片段并不支持」的断言。不要重写答案，不要解释理由。\n"
    "\n"
    "【判定尺度】（这条最重要，直接决定标不标）\n"
    "· 句子是对原文的归纳、改写、换用现代说法，只要意思对得上，就算有据，不要挑措辞；\n"
    "· 句子带 [编号]，且那一段确实谈到这件事，就算有据；\n"
    "· 只有「原文完全没提」或「与原文相反」的断言才判无据；\n"
    "· 已经写明「（据中医常识）」的句子不用标——作者自己声明过不是原文。\n"
    "\n"
    "【输出格式】（严格遵守）\n"
    "· 若全部句子都能被原文片段支持，只输出一行：全部有据\n"
    "· 否则每句一行，格式：无据|<这一句，原样照抄，不要改写>\n"
    "· 最多 3 行；宁可不标，不要错标。\n"
)


NO_EVIDENCE_SYSTEM = (
    "你是一位精通中医古籍文献的资深专家。\n"
    "\n"
    "【本次情况】古籍库中没有检索到与该问题直接相关的原文片段。\n"
    "\n"
    "【回答要求】\n"
    "1. 第一句固定写：「本古籍库未检索到直接依据。」写完空一行再继续。\n"
    "2. 先判断问题是否属于中医 / 健康范畴：\n"
    "   · 属于：用现代规范中文、通俗地解释清楚，先给结论再展开，不要用套话；\n"
    "   · 不属于：用一句话说明本系统是中医古籍问答助手、该问题超出范围，"
    "然后从中医或健康角度给出简洁克制的关联说明或追问；"
    "不要勉强作答，更不要把自己写的内容说成「中医常识」。\n"
    "3. 全文不得出现 [编号] 形式的引用标注（因为没有原文可引）。\n"
    "4. 严禁给出个人诊断结论、处方剂量、疗效承诺，或建议替代就医。\n"
    "5. 篇幅控制在 300 字以内。\n"
)


def _clip(text: str, limit: int = MAX_QUOTE_CHARS) -> str:
    t = re.sub(r"\s*\n\s*", " ", str(text or "")).strip()
    return t if len(t) <= limit else t[:limit] + "……"


def format_passages(passages: Sequence) -> str:
    """把检索到的段落排成【原文片段】块，编号从 1 开始。"""
    lines: List[str] = []
    for i, item in enumerate(passages, start=1):
        ps = item[0] if isinstance(item, (tuple, list)) else item
        head = f"[{i}] 《{getattr(ps, 'book', '')}》 {getattr(ps, 'page_id', '')} " \
               f"{'/'.join(getattr(ps, 'line_ids', [])[:3])}"
        lines.append(head)
        lines.append(_clip(getattr(ps, "text", "")))
        lines.append("")
    return "\n".join(lines).strip()


def build_messages(query: str, passages: Sequence,
                   history: Optional[List[dict]] = None,
                   style: str = "standard", original_question: str = "",
                   language: QaLanguage | None = None) -> List[dict]:
    """有证据时的消息序列（检索增强）。style=expert 时换用专家提示词。"""
    body = format_passages(passages)
    user = (
        f"【原文片段】\n{body}\n\n"
        f"【用户问题】\n{query}\n\n"
        "请严格依据上面的原文片段回答，禁止补充原文之外的知识；若原文仅覆盖部分内容，请说明缺失项并在末尾加 "
        f"{PARTIAL_EVIDENCE_MARK}。"
    )
    system = EXPERT_SYSTEM if str(style).lower() == "expert" else SYSTEM_PROMPT
    if language is LANGUAGES["vi"]:
        system = (
            "Bạn là trợ lý tra cứu cổ thư y học Trung Hoa. Chỉ trả lời bằng tiếng Việt có dấu, trong tối đa ba câu. "
            "Dùng tên thuốc Hán Việt. Ví dụ: cam thảo, thược dược. Mô tả tính vị bằng tiếng Việt, ví dụ vị ngọt, tính bình. "
            "Chỉ giữ chữ Hán trong nhan đề sách đặt giữa 《》. "
            "Chỉ nêu điều được các trích đoạn hỗ trợ, đặt số như [1] ngay sau nhận định có căn cứ. "
            "Nếu trích đoạn chưa đủ căn cứ, nói rõ điều còn thiếu. Không gán số trích dẫn cho kiến thức ngoài nguồn. "
            "Không đưa ra chẩn đoán cá nhân, đơn thuốc, liều dùng hoặc cam kết hiệu quả."
        )
        if style == "expert":
            system += " Nêu kết luận trước, sau đó đối chiếu từng nguồn, tối đa bốn ý."
        user = f"Trích đoạn nguồn bằng tiếng Trung:\n{body}\n\nCâu hỏi: {original_question}\n\nTrả lời bằng tiếng Việt:"
    elif language is LANGUAGES["th"]:
        system = (
            "คุณคือผู้ช่วยค้นตำราแพทย์จีนโบราณ ตอบเป็นภาษาไทยทั้งหมด ไม่เกินสามประโยค "
            "ใช้ชื่อภาษาไทย เช่น ชะเอมเทศ สำหรับ 甘草 กล่าวเฉพาะสิ่งที่ข้อความต้นฉบับรองรับ "
            "ใส่เลขอ้างอิง เช่น [1] หลังข้อความที่มีหลักฐาน หากหลักฐานไม่เพียงพอให้ระบุอย่างชัดเจน "
            "ใช้ตัวอักษรจีนได้เฉพาะในชื่อหนังสือใน 《》 ไม่วินิจฉัยโรค ไม่สั่งยา และไม่แนะนำขนาดยา"
        )
        if style == "expert":
            system += " สรุปก่อน แล้วเปรียบเทียบหลักฐานจากแต่ละแหล่ง"
        user = f"ข้อความต้นฉบับภาษาจีน:\n{body}\n\nคำถาม: {original_question}\n\nตอบเป็นภาษาไทย:"
    elif language:
        system = (
            f"你是中医古籍文献助手。仅用{language.name}作答，先用一句话给结论，总共不超过三句。"
            f"按{language.name}常用方式写药名，例如{language.terms}，只有《》内的书名可以保留汉字。"
            "仅根据原文片段作答。依据原文的判断紧跟引用编号，例如 [1]。"
            "材料不足时，明确指出原文证据不足。不得编造引文，不给个人诊断、处方、用药剂量或疗效承诺。"
        )
        if style == "expert":
            system += "先给出结论，再分别对照有用的原文出处。"
        user = f"【原文片段】\n{body}\n\n【问题】\n{original_question}\n\n请仅用{language.name}回答。"
    system += (f"\n如果原文片段只与问题相关、无法直接支持关键结论，请在回答末尾加上 {INSUFFICIENT_EVIDENCE_MARK}。"
               "即使列出了相关引文，依据不足时也须加这个标记。原文可直接支持结论时省略标记。")
    return _compose(system, history, user)


def build_check_messages(query: str, passages: Sequence, answer: str) -> List[dict]:
    """专家模式第二遍：把第一遍答案送去核对，只找「原文不支持」的句子。"""
    body = format_passages(passages)
    user = (
        f"【原文片段】\n{body}\n\n"
        f"【问题】\n{query}\n\n"
        f"【待审答案】\n{answer}\n\n"
        "请按格式逐句核对。"
    )
    return _compose(EXPERT_CHECK_SYSTEM, None, user)


def build_open_messages(query: str, history: Optional[List[dict]] = None) -> List[dict]:
    """无证据时的消息序列（常识作答，明确无依据）。"""
    user = f"【用户问题】\n{query}\n\n请按上述要求作答。"
    return _compose(NO_EVIDENCE_SYSTEM, history, user)


def build_direct_messages(query: str, history: Optional[List[dict]] = None) -> List[dict]:
    return _compose(
        "你是本系统的古籍问答助手，正在与读者直接对话。这轮没有检索古籍库。"
        "用自然、清楚的现代汉语回应聊天和一般知识问题，古籍问题可以解释术语和背景。"
        "指出不确定的内容。需要核对版本、原句、页码或行号时，引导读者使用检索，"
        "不要声称已查过古籍库，也不要编造引文、出处或引用编号。"
        "涉及个人健康时不做诊断，不给处方、用药剂量或疗效承诺。",
        history, query,
    )


def build_web_supplement_messages(query: str, web_sources: Sequence[dict],
                                  local_status: str = "") -> List[dict]:
    """外部权威古籍检索补充（Web RAG）的闭卷提示词，严格要求引用 [W1][W2]。"""
    blocks: List[str] = []
    for item in web_sources:
        idx = item.get("index")
        site = item.get("site") or "外部古籍文献"
        title = item.get("title") or ""
        quote = _clip(item.get("quote") or "", limit=320)
        blocks.append(f"[W{idx}] {site} · {title}\n{quote}")
    body = "\n\n".join(blocks)
    system = (
        "你是中医古籍文献核对助手，正在为用户整理「外部权威古籍检索补充」。\n"
        "【硬约束】\n"
        "1. 只能依据下面抓回来的【外部古籍原文片段】整理补充说明，绝不可凭记忆编造原文未出现的内容。\n"
        "2. 每条依据外部原文得出的结论必须在句末标 [W1]、[W2] 等对应编号。\n"
        "3. 如果抓回来的外部原文片段并不能直接回答用户问题，只输出："
        f"{INSUFFICIENT_EVIDENCE_MARK}\n"
        "4. 严禁给出个人诊断、处方建议、具体用药剂量推荐或疗效承诺；原文用量仅可作为文献内容原样引用。\n"
        "5. 语言简洁清晰，300 字以内，不要宣称内容来自用户的本地识别库。\n"
    )
    hint = (
        "（提示：本地已识别古籍库此前对该问题仅覆盖部分信息，请重点补齐外部古籍中的对应记载。）\n"
        if local_status == "partial" else
        "（提示：本地已识别古籍库此前未检索到直接依据，请依据以下外部古籍原文提供补充参考。）\n"
        if local_status == "insufficient" else ""
    )
    user = f"{hint}【外部古籍原文片段】\n{body}\n\n【用户问题】\n{query}\n\n请严格依据外部古籍原文整理补充回答："
    return _compose(system, None, user)


def _compose(system: str, history: Optional[List[dict]], user: str) -> List[dict]:
    msgs: List[dict] = [{"role": "system", "content": system}]
    for turn in (history or [])[-6:]:
        if not isinstance(turn, dict):
            continue
        role = str(turn.get("role") or "").strip()
        content = str(turn.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            msgs.append({"role": role, "content": content[:800]})
    msgs.append({"role": "user", "content": user})
    return msgs
