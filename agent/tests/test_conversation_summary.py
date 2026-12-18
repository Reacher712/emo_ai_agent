import pytest

from ink_agent import conversation
from ink_agent.schemas import SupportPlan


@pytest.mark.parametrize("scene", [None, "明亮的竹林"])
def test_summary_preserves_preferences_when_scene_missing(monkeypatch, scene):
    summary = conversation.ConversationSummary(
        emotion_assessment=None, support_plan=SupportPlan(suggestion="正在创作"),
        art_quotes=["竹林", "明亮一点"], scene=scene)
    monkeypatch.setattr(conversation, "structured_reply", lambda *args: summary)
    result = conversation.preview_creation(["想看竹林", "明亮一点", "开始创作"])
    assert result.brief.scene == (scene or "竹林；明亮一点")


def test_no_requirements_remains_unspecified(monkeypatch):
    summary = conversation.ConversationSummary(
        emotion_assessment=None, support_plan=SupportPlan(suggestion="正在创作"),
        art_quotes=[], scene=None)
    monkeypatch.setattr(conversation, "structured_reply", lambda *args: summary)
    assert conversation.preview_creation(["开始创作"]).brief.scene == conversation.UNSPECIFIED_SCENE


def test_fallback_does_not_accept_fabricated_quotes(monkeypatch):
    summary = conversation.ConversationSummary(
        emotion_assessment=None, support_plan=SupportPlan(suggestion="正在创作"),
        art_quotes=["红色竹林"], scene=None)
    monkeypatch.setattr(conversation, "structured_reply", lambda *args: summary)
    with pytest.raises(conversation.AssessmentError, match="找不到"):
        conversation.preview_creation(["开始创作"])
