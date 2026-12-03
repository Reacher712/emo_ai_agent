from .schemas import Brief


# Each tuple is ordered from score 0 to score 4.
VISUAL_DESCRIPTIONS = {
    "brightness": (
        "暮色与深墨", "微明天光与偏深墨色", "柔和日光",
        "明净日光与清浅墨色", "通透晨光，亮部清晰",
    ),
    "vitality": (
        "静水与安静的枝叶", "平静水面带细微涟漪", "微风拂过枝叶，水流舒缓",
        "嫩叶轻摇，溪水轻快流动", "新生枝叶、飞鸟与流动的溪水",
    ),
    "calmness": (
        "强对比与鲜明的笔触节奏", "较鲜明的明暗与疏密变化", "明暗与笔触自然过渡",
        "较柔和的明暗与舒缓笔触", "柔和对比，笔触平稳",
    ),
    "warmth": (
        "清冷月色与疏离氛围", "偏冷的光线与淡青设色", "中性的光色",
        "略暖的光线与淡赭设色", "小屋灯火与柔暖光线",
    ),
    "openness": (
        "近景庭院构图", "近景为主，远处隐约可见", "溪岸中景",
        "中景向远山延展，水面留白", "远山与宽阔水面，大片留白",
    ),
    "novelty": (
        "熟悉的山水意象", "传统山水中点缀少量新细节", "熟悉场景中有新细节",
        "熟悉意象配以少见取景", "少见视角与富想象力的意象",
    ),
}


def build_generation_prompt(brief: Brief) -> str | None:
    """Translate specified experience scores into visual guidance for this attempt."""
    axes = brief.target_experience_axes
    if axes is None:
        return None

    visual_details = []
    for axis, descriptions in VISUAL_DESCRIPTIONS.items():
        score = getattr(axes, axis)
        if score is not None:
            visual_details.append(descriptions[score])
    if not visual_details:
        return None

    parts = [f"中国水墨画，{brief.scene}。", f"画面风格参考：{'；'.join(visual_details)}。"]
    changes = [change for change in brief.changes if change.strip()]
    if changes:
        parts.append(f"本轮修订要求：{'；'.join(changes)}。")
    parts.append("风格参考须服从场景和本轮修订要求。")
    return "\n".join(parts)
