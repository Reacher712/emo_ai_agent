"""Real local assessment-to-image workflow, driven by LangGraph."""

import json
from typing import Any, TypedDict
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command, interrupt

from .emotion_support import AssessmentError, MODEL, model_reply
from .conversation import CHAT_PROMPT, UNSPECIFIED_SCENE, is_creation_command, preview_creation, resolve_picture_choice


class LocalState(TypedDict, total=False):
    message: str
    history: list[dict[str, str]]
    reply: str
    preview: dict[str, Any]
    prompt: str
    image: dict[str, Any]
    status: str


def generate_image(prompt: str, seed: int) -> dict:
    # Release the assessment model before handing the GPU to image generation.
    unload = Request(
        "http://127.0.0.1:11434/api/generate",
        data=json.dumps({"model": MODEL, "keep_alive": 0}).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(unload, timeout=30) as response:
            response.read()
    except (URLError, OSError) as exc:
        raise AssessmentError("释放 Qwen 显存失败，请检查 Ollama 服务后重试。") from exc
    request = Request(
        "http://127.0.0.1:8001/generate",
        data=json.dumps(dict(prompt=prompt, width=768, height=768, seed=seed, steps=9)).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with build_opener(ProxyHandler({})).open(request, timeout=300) as response:
            result = json.load(response)
    except HTTPError as exc:
        raise AssessmentError(f"图像服务请求失败（HTTP {exc.code}）。请检查图像服务终端。") from exc
    except (URLError, OSError) as exc:
        raise AssessmentError("图像服务无法连接或响应超时，请检查本机 8001 端口。超时后先检查 outputs，避免重复提交。") from exc
    except ValueError as exc:
        raise AssessmentError("图像服务返回无效 JSON。") from exc
    if not isinstance(result, dict) or not isinstance(result.get("image_path"), str) or not result["image_path"]:
        raise AssessmentError("图像服务没有返回有效的图片路径。")
    return result


def run_local_creation(message: str, *, seed: int = 42, question_handler=None) -> dict:
    def chat(state):
        history = state["history"]
        reply = model_reply([{"role": "system", "content": CHAT_PROMPT}, *history])
        return {"history": [*history, {"role": "assistant", "content": reply}],
                "reply": reply, "status": "chatting"}

    def receive(state):
        answer = interrupt({"text": state["reply"], "options": {}})
        preference = resolve_picture_choice(answer, state["reply"])
        return {"message": answer,
                "history": [*state["history"], {"role": "user", "content": preference}]}

    def assessment(state):
        preview = preview_creation([turn["content"] for turn in state["history"]
                                    if turn["role"] == "user"])
        if preview.brief is None:
            raise AssessmentError("未能整理创作纲要。")
        if preview.brief.scene == UNSPECIFIED_SCENE:
            preview.brief = preview.brief.model_copy(update={
                "scene": "淡墨山水",
                "defaults_used": ["用户启动创作但未指定题材，采用淡墨山水"],
            })
        return {
            "preview": preview.model_dump(exclude_none=True),
            "prompt": f"中国水墨画，{preview.brief.scene}。",
            "status": "ready",
        }

    def generate(state):
        return {"image": generate_image(state["prompt"], seed), "status": "generated_unreviewed"}

    builder = StateGraph(LocalState)
    builder.add_node("assess", assessment)
    builder.add_node("generate", generate)
    builder.add_node("chat", chat)
    builder.add_node("receive", receive)
    def route(state):
        if state["message"].strip() == "/quit":
            return END
        return "assess" if is_creation_command(state["message"]) else "chat"
    builder.add_conditional_edges(START, route)
    builder.add_edge("chat", "receive")
    builder.add_conditional_edges("receive", route)
    builder.add_edge("assess", "generate")
    builder.add_edge("generate", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "local-creation"}, "recursion_limit": 10000}
    result = graph.invoke({"message": message, "history": [{"role": "user", "content": message}]}, config)
    while result.get("__interrupt__"):
        question = result["__interrupt__"][0].value
        if question_handler is None:
            return {"message": message, "history": result["history"],
                    "status": "waiting_answer", "question": question}
        answer = question_handler(question).strip()
        if not answer:
            raise ValueError("回复不能为空")
        result = graph.invoke(Command(resume=answer), config)
    return {**result, "status": "cancelled"} if result.get("message", "").strip() == "/quit" else result
