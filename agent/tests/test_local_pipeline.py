from ink_agent import local_pipeline
from ink_agent.schemas import AssessmentPreview, Brief, EmotionAssessment, SupportPlan


def preview(messages):
    return AssessmentPreview(
        emotion_assessment=EmotionAssessment(feelings=[]),
        support_plan=SupportPlan(suggestion="正在创作"),
        brief=Brief(request=messages[-1], scene="明亮的春日溪流"))


def test_explicit_command_generates(monkeypatch):
    monkeypatch.setattr(local_pipeline, "preview_creation", preview)
    calls = []
    monkeypatch.setattr(local_pipeline, "generate_image", lambda prompt, seed: calls.append((prompt, seed)) or {"image_path": "test.png"})
    result = local_pipeline.run_local_creation("开始创作", seed=7)
    assert result["status"] == "generated_unreviewed"
    assert calls[0][0] == "中国水墨画，明亮的春日溪流。"
    assert "target_experience_axes" not in result["preview"]["brief"]
    assert calls[0][1] == 7


def test_multiple_turns_only_generate_after_command(monkeypatch):
    replies = []
    summaries = []
    def chat(history):
        replies.append(history)
        return "想要哪种画面？\n1. 安静的竹林\n2. 明亮的溪流"
    def summary(messages):
        summaries.append(messages)
        return preview(messages)
    monkeypatch.setattr(local_pipeline, "model_reply", chat)
    monkeypatch.setattr(local_pipeline, "preview_creation", summary)
    calls = []
    monkeypatch.setattr(local_pipeline, "generate_image", lambda *args: calls.append(args) or {"image_path": "test.png"})
    answers = iter(["2", "暂时不要画", "开始创作"])
    def answer(question):
        assert not calls
        assert question["options"] == {}
        return next(answers)
    result = local_pipeline.run_local_creation("考试让我焦虑", question_handler=answer)
    assert len(replies) == 3
    assert summaries == [["考试让我焦虑", "明亮的溪流", "暂时不要画", "开始创作"]]
    assert len(calls) == 1
    assert result["status"] == "generated_unreviewed"
    assert any(turn["role"] == "assistant" for turn in replies[-1])


def test_waiting_and_quit_do_not_generate(monkeypatch):
    monkeypatch.setattr(local_pipeline, "model_reply", lambda history: "我在听。")
    monkeypatch.setattr(local_pipeline, "generate_image", lambda *args: (_ for _ in ()).throw(AssertionError()))
    result = local_pipeline.run_local_creation("有点累")
    assert result["status"] == "waiting_answer"
    assert result["question"]["text"] == "我在听。"
    result = local_pipeline.run_local_creation("有点累", question_handler=lambda question: "/quit")
    assert result["status"] == "cancelled"


def test_start_without_preferences_records_default(monkeypatch):
    def summary(messages):
        result = preview(messages)
        result.brief = Brief(request=messages[-1], scene=local_pipeline.UNSPECIFIED_SCENE)
        return result
    monkeypatch.setattr(local_pipeline, "preview_creation", summary)
    monkeypatch.setattr(local_pipeline, "generate_image", lambda *args: {"image_path": "test.png"})
    result = local_pipeline.run_local_creation("开始创作")
    assert result["prompt"] == "中国水墨画，淡墨山水。"
    assert result["preview"]["brief"]["defaults_used"]
