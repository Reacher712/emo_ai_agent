"""Local conversation with an explicit creation gate."""

import json
import re
import sys

from pydantic import Field

from .emotion_support import (
    AssessmentError,
    model_reply,
    structured_reply,
)
from .painting_prompt import PaintingPromptError, compile_painting_prompt
from .schemas import AssessmentPreview, Brief, Contract, EmotionAssessment, SupportPlan

CHAT_PROMPT = """你是国画创作的中文对话助手。结合对话历史，帮助用户把想从画里获得的体验转成具体的画面要求。
1. 只交流有助于这次绘画的内容。用户表达情绪时可简短回应，再引导到希望画面带来的体验；遇到无关话题，简短说明并拉回当前创作。不要做心理诊断或承诺疗效。
2. 每轮最多澄清一个最有助于出图的未知点，例如期待的氛围、题材、色调、构图或需要避开的元素。已有明确偏好就保留，用户更新时以新要求为准。不要从情绪直接推断画风。
3. 用户拿不定主意或描述比较抽象时，结合上下文给出两到三个具体、不同的可选方向。每个选项独占一行，严格用“1. 选项文字”“2. 选项文字”的格式，并告诉用户可回复编号、自由描述或跳过。只在提供可选画面偏好时使用这个编号格式。用户说跳过时，尊重这个决定，不重复追问。
4. 偏好足够时简短复述，提示用户可以输入「开始创作」。用户下明确指令前，不输出评分或创作纲要，不声称作品已生成。"""

SUMMARY_PROMPT = """用户已明确启动创作。分析以下按时间从旧到新排列的用户原话，按 JSON schema 回答。
emotion_assessment 分析用户本人当下的感受，优先采用较新的表达。忽略已否定或过去的情绪以及他人的感受。当下不明就用 null。紧张归入焦虑，疲惫归入其他。每项 evidence 摘录某一轮的连续原话，明确自述用 user_reported，有依据的推断用 inferred。
support_plan.suggestion 用一句自然的回复承接用户的感受和已经开始的创作预览，不再要求用户确认开始。不作诊断或承诺疗效。
art_quotes 收集跨轮仍有效的题材、目标体验、画面偏好及禁忌。每项都原样摘自某一轮，跳过仅表示启动的命令和没有画面要求的情绪陈述。用户更正某项时只采用更正后的原话，保留没变的其他要求。禁止把用户当下的情绪变成画面偏好。没有可靠的画面要求时 art_quotes 用 []，scene 用 null。否则 scene 用可直接交给图像模型的中文画面描述汇总 art_quotes，保留题材、构图、色调、意境和禁忌等已确认的关键词与要求，不追加未确认的设定。
例：先说‘我想要明亮的竹林’，再说‘改成昏暗的竹林’，最后说‘开始创作’。emotion_assessment 为 null，art_quotes 只有 ["改成昏暗的竹林"]，scene 为‘昏暗的竹林’。"""

MAX_ROUNDS = 8
UNSPECIFIED_SCENE = "画面要求待确认"
START_COMMANDS = {
    "/create", "画画", "作画", "开始画画", "开始画吧", "开始创作", "开始创作吧",
    "可以开始创作了", "生成图片", "现在出图",
}
DIRECT_REQUEST = re.compile(
    r"^(?:现在[，, ]*)?(?:(?:请)?(?:帮我|给我)|请)?"
    r"(?:画(?:一[幅张]|[幅张]|个|国画|水墨画)|(?:创作|生成)(?:一[幅张])?(?:国画|水墨画|图片|画作))"
)
START_WITH_DETAILS = re.compile(r"^(?:/create\s+|(?:开始创作|开始画画|现在出图)[：:，,]\s*)\S", re.IGNORECASE)
HESITATION = re.compile(
    r"(?:(?:先|暂时|现在)?(?:别|不要)|不用)(?:帮我)?(?:画画|画|创作|出图|生成)(?=$|[，,。！？！；;\s]|了|吧)|还没决定"
)


class ConversationSummary(Contract):
    emotion_assessment: EmotionAssessment | None
    support_plan: SupportPlan
    art_quotes: list[str]
    scene: str | None = Field(min_length=1)


def is_creation_command(message: str) -> bool:
    text = message.strip().rstrip("。！! ").casefold()
    if text in START_COMMANDS:
        return True
    if text.endswith(("?", "？")) or HESITATION.search(text):
        return False
    return bool(START_WITH_DETAILS.match(text) or DIRECT_REQUEST.match(text))


def resolve_picture_choice(message: str, reply: str) -> str:
    """Turn a bare choice number into the picture preference the user selected."""
    if message.strip() not in {"1", "2", "3"}:
        return message
    options = dict(re.findall(r"(?m)^([1-3])\. +([^\n]+)$", reply))
    if len(options) < 2:
        return message
    return options.get(message.strip(), message).strip()


def preview_creation(user_messages: list[str]) -> AssessmentPreview:
    summary = structured_reply(ConversationSummary, SUMMARY_PROMPT, json.dumps(user_messages, ensure_ascii=False))
    quotes = list(dict.fromkeys(summary.art_quotes))
    quote_turns = {}
    for quote in quotes:
        if not quote or not any(quote in message for message in user_messages):
            raise AssessmentError("创作纲要包含对话中找不到的用户原话。")
        quote_turns[quote] = max(index for index, message in enumerate(user_messages) if quote in message)
    quotes.sort(key=quote_turns.__getitem__)
    emotion = summary.emotion_assessment or EmotionAssessment(feelings=[])
    emotion = EmotionAssessment(feelings=[
        feeling for feeling in emotion.feelings
        if any(feeling.evidence in message for message in user_messages)
        and not any(feeling.evidence in quote for quote in quotes)
    ])
    # A valid extraction can still omit the optional scene. Preserve the
    # verified user requirements rather than aborting or inventing a subject.
    scene = (summary.scene or "；".join(quotes)) if quotes else UNSPECIFIED_SCENE
    return AssessmentPreview(
        emotion_assessment=emotion,
        support_plan=summary.support_plan,
        brief=Brief(
            request=user_messages[-1],
            scene=scene,
        ),
    )


def run_chat() -> None:
    history: list[dict[str, str]] = []
    print("可以先聊聊。准备好时输入「开始创作」或 /create 查看创作纲要。/new 清空，/quit 退出。")
    while True:
        try:
            message = input("你：").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message == "/quit":
            return
        if message == "/new":
            history.clear()
            print("已清空对话。")
            continue
        if not message:
            continue

        preference = resolve_picture_choice(message, history[-1]["content"]) if history else message
        turn = {"role": "user", "content": preference}
        try:
            if is_creation_command(message):
                user_messages = [item["content"] for item in history if item["role"] == "user"]
                preview = preview_creation([*user_messages, message])
                print("创作纲要预览")
                print(preview.model_dump_json(indent=2))
                if preview.brief is not None and preview.brief.scene != UNSPECIFIED_SCENE:
                    try:
                        painting_prompt = compile_painting_prompt(preview.brief)
                    except PaintingPromptError as exc:
                        print(f"国画提示词暂未生成。{exc}")
                    else:
                        print("DeepSeek 国画提示词（Z-Image 请求 JSON）")
                        print(painting_prompt.model_dump_json(indent=2))
                else:
                    print("可以先补充想画的题材或氛围，再输入「开始创作」生成国画提示词。")
                reply = preview.support_plan.suggestion
            else:
                reply = model_reply([{"role": "system", "content": CHAT_PROMPT}, *history, turn])
                print(f"助手：{reply}")
        except (AssessmentError, ValueError) as exc:
            print(f"处理失败：{exc}", file=sys.stderr)
            continue
        history.extend([turn, {"role": "assistant", "content": reply}])
        history = history[-2 * MAX_ROUNDS:]
