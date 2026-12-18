import argparse
import json
import sys
from uuid import uuid4

from .conversation import run_chat
from .emotion_support import AssessmentError, assess
from .service import AgentService
from .local_pipeline import run_local_creation


def ask_creation_question(question):
    print(question["text"], flush=True)
    for option_id, text in question["options"].items():
        print(f"  {option_id}. {text}", flush=True)
    try:
        answer = input("你的回答：")
    except (EOFError, KeyboardInterrupt) as exc:
        raise AssessmentError("问答已中止，本次任务结束。") from exc
    return answer


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="国画 Agent 命令行")
    parser.add_argument("--db-dir", default="runtime")
    sub = parser.add_subparsers(dest="command", required=True)
    assessment = sub.add_parser("assess", help="用本地 Qwen3.5-4B 评估情绪并预览创作纲要")
    assessment.add_argument("message")
    local_create = sub.add_parser("local-create", help="本地 Qwen 汇总画面要求并调用 Z-Image 出图")
    local_create.add_argument("message")
    local_create.add_argument("--seed", type=int, default=42)
    sub.add_parser("local-chat", help="用本地模型聊天，在明确创作后预览创作纲要")
    create = sub.add_parser("create", help="明确提交创作任务，不进行自动意图识别")
    create.add_argument("message")
    create.add_argument("--scenario", choices=["direct", "ask", "revise", "fallback", "retrieve"], default="direct")
    create.add_argument("--session", default="demo")
    create.add_argument("--parent")
    chat = sub.add_parser("chat")
    chat.add_argument("message")
    chat.add_argument("--session", default="demo")
    for name in ("status", "cancel", "recover"):
        sub.add_parser(name).add_argument("task_id")
    answer = sub.add_parser("answer")
    answer.add_argument("task_id")
    choices = answer.add_mutually_exclusive_group(required=True)
    choices.add_argument("--choice")
    choices.add_argument("--text")
    choices.add_argument("--skip", action="store_true")
    args = parser.parse_args()
    try:
        if args.command == "local-create":
            if not 0 <= args.seed < 2**63:
                raise ValueError("seed 必须在 0 到 2**63-1 之间")
            print("可以先自由交流；输入「开始创作」后出图，/quit 退出。", file=sys.stderr)
            result = run_local_creation(args.message, seed=args.seed, question_handler=ask_creation_question)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return
        if args.command == "local-chat":
            run_chat()
            return
        if args.command == "assess":
            preview = assess(args.message)
            exclude = {"target_experience_axes", "brief"} if preview.brief is None else None
            print(preview.model_dump_json(indent=2, exclude=exclude))
            return
        with AgentService(args.db_dir) as app:
            if args.command == "create":
                task = app.submit(args.message, session_id=args.session, scenario=args.scenario,
                                  parent_artifact_id=args.parent)
                result = app.wait(task)
            elif args.command == "chat":
                result = app.chat(args.message, session_id=args.session)
            elif args.command == "answer":
                current = app.status(args.task_id)
                if current["question"] is None:
                    raise ValueError("Task is not waiting for an answer")
                payload = dict(task_id=args.task_id, question_id=current["question"]["question_id"],
                               message_id=uuid4().hex,
                               answer_type="choice" if args.choice else "free_text" if args.text else "skip",
                               option_id=args.choice, text=args.text)
                result = app.answer(args.task_id, payload)
                if result["status"] == "resuming":
                    result = app.wait(args.task_id)
            else:
                result = getattr(app, args.command)(args.task_id)
                if result["status"] == "recovering":
                    result = app.wait(args.task_id)
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (AssessmentError, ValueError, KeyError) as exc:
        parser.exit(2, f"错误：{exc}\n")


if __name__ == "__main__":
    main()
