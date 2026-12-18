# 国画情感陪伴与创作项目

## 项目目标与已确认约定

- 用户与同事共同开发。同事负责情感识别，用户负责图像生成。
- 当前真实端到端入口为 `local-create`：先由 Qwen 结合对话历史自然进行多轮交流，围绕国画创作交流，按需动态给出选择题，可选编号、自由描述或跳过，无固定轮数；收到明确的开始创作指令后，汇总用户确认的画面关键词和要求，直接交给 Z-Image 出图。画面偏好本身不触发出图；/quit 可退出。明确启动但未指定题材时记录默认淡墨山水。
- 当前情感、希望获得的体验、具体画面参数需要区分。用户明确表达的画面偏好优先，不根据焦虑等标签强制套用画风。
- 项目使用 LangGraph 编排。本地 Qwen3.5-4B 通过 Ollama 提供情感评估，原版 Z-Image-Turbo 提供图像生成。

## 当前实现与入口

- `agent/src/ink_agent/local_pipeline.py` 编排自然多轮对话、明确创作指令、情感与偏好汇总、提示词转换、图像请求。`cli.py` 提供命令行入口。
- `emotion_support.py` 提供情感评估及六轴评分，`schemas.py` 定义共享数据模型。
- 六轴评分与固定映射只用于旧入口和历史数据兼容，真实多轮创作不调用它们。
- 同事实现的 `conversation.py`、`painting_prompt.py` 另有本地多轮聊天及 DeepSeek 提示词路径。它们与 `local-create` 的调用路径不同，排查时先确认实际入口。
- `graph.py`、`service.py` 仍包含早期 mock 创作流程。不要把 mock 通过误报为真实模型联调通过。
- `image_service/server.py` 提供本机 HTTP 生成服务，`generate.py` 负责模型加载和推理。图片与同名元数据保存在 `image_service/outputs/`。

## 六轴标准与研究状态

- `TargetExperienceAxes` 表达目标体验，六轴为 brightness（明亮度）、vitality（活力度）、calmness（舒缓度）、warmth（温暖感）、openness（开阔感）、novelty（新奇感）。
- 分值为严格整数 0–4，None 表示未指定，0 是有效分值。标准包含版本与目标来源。
- 六轴是项目自定义的创作控制标准，尚未经过心理测量学验证。曾讨论 VA 情绪维度、调节目标与画面参数三层方案，但尚未批准替换现有六轴。不要把讨论建议写成已经实施的决定。
- 固定提示词测试不同 seed 后，图像细节变化，构图仍较相似。六轴对画面的控制效果、情感识别质量及体验收益仍需实验验证。

## 本地运行

从项目根目录使用 PowerShell。不同服务使用独立终端。

```powershell
# Ollama 服务（已运行时无需再次启动）
& 'D:\Software\Ollama\ollama.exe' serve

# 图像服务
powershell -ExecutionPolicy Bypass -File .\image_service\start.ps1

# 完整创作入口
.\agent\.venv\Scripts\python.exe -m ink_agent.cli local-create "我考试考砸了，感觉很焦虑" --seed 123

# 自动化测试
.\agent\.venv\Scripts\python.exe -m pytest -q agent/tests
```

- Ollama 地址为 `127.0.0.1:11434`，项目模型名为 `qwen3.5:4b`。图像服务地址为 `127.0.0.1:8001`。
- Agent 和图像服务分别使用 `agent/.venv` 与 `image_service/.venv`，依赖安装到对应环境。
- 机器为 RTX 5080 Laptop 16 GB 显存、32 GB 内存。真实创作路径在图像生成前请求卸载 Qwen，图像服务默认 staged 加载。尚无跨服务统一 GPU 锁，测试时避免并行运行多个模型推理任务。
- `local-create` 成功结果标记为 `generated_unreviewed`。真实视觉评审尚未接入，不能把出图成功称为通过视觉评审。

## 协作与记录

- 新任务先核对当前代码、Git 状态及相关测试，以当前文件为准。根目录项目方案和 README 可能包含旧流程描述，与代码不一致时说明差异。
- 工作通常在 `image` 分支，情感模块来源分支名为 `emotion-egent`。实际工作前检查分支状态，保留用户尚未提交的改动。
- 不将虚拟环境、模型权重、运行数据库、生成图片或密钥提交到 Git。提交和推送按用户本次授权范围进行。
- 用户确认新的流程或接口约定后，同步维护本文件相关条目。临时推测、待选建议和一次性运行状态不要写成长期要求。
