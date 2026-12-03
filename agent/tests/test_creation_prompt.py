import pytest

from ink_agent.creation_prompt import build_generation_prompt
from ink_agent.schemas import Brief, TargetExperienceAxes


@pytest.mark.parametrize("axis,anchors", [
    ("brightness", ("暮色", "柔和日光", "通透晨光")),
    ("vitality", ("静水", "微风", "新生枝叶")),
    ("calmness", ("强对比", "自然过渡", "笔触平稳")),
    ("warmth", ("清冷月色", "中性的光色", "柔暖光线")),
    ("openness", ("近景庭院", "溪岸中景", "大片留白")),
    ("novelty", ("熟悉的山水意象", "熟悉场景中有新细节", "少见视角")),
])
def test_each_axis_has_five_distinct_levels(axis, anchors):
    prompts = []
    for score in range(5):
        brief = Brief(request="我现在很紧张", scene="山间竹林",
                      target_experience_axes=TargetExperienceAxes(**{axis: score}))
        prompt = build_generation_prompt(brief)
        assert prompt is not None
        assert prompt.startswith("中国水墨画，山间竹林")
        assert brief.request not in prompt
        assert build_generation_prompt(brief) == prompt
        prompts.append(prompt)
    assert len(set(prompts)) == 5
    for score, anchor in zip((0, 2, 4), anchors):
        assert anchor in prompts[score]


@pytest.mark.parametrize("axes", [None, TargetExperienceAxes()])
def test_unspecified_axes_preserve_legacy_behavior(axes):
    payload = {"request": "画山水", "scene": "远山"}
    if axes is not None:
        payload["target_experience_axes"] = axes.model_dump()
    brief = Brief.model_validate(payload)
    assert build_generation_prompt(brief) is None

