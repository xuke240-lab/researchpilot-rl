"""Build local and Notion-ready lessons from the original 84 rows plus authored explanations."""

import json
from pathlib import Path

from teaching.curriculum import records

ROOT = Path(__file__).resolve().parents[1]
REMOTE = (
    "https://github.com/xuke240-lab/researchpilot-rl/blob/codex/complete-researchpilot/"
)


def guide(day, source, lesson, notion=False):
    number = int(day[1:])
    read_lines = []
    for index, target in enumerate(lesson["files"], 1):
        filename, _, symbol = target.partition("#")
        link = REMOTE + filename if notion else "../../" + filename
        read_lines.append(
            f"{index}. [{filename}]({link})"
            + (
                f"：定位 `{symbol}`，先读接口和中文注释，再沿输入到输出追踪。"
                if symbol
                else "：核对内容与本日目标的对应关系。"
            )
        )
    hours = float(source[11])
    if hours <= 0.5:
        schedule = "5分钟闭卷回忆 → 10分钟看真实记录 → 10分钟写盲区/下一步 → 5分钟备份；保留休息。"
    elif hours == 4:
        schedule = "20分钟回顾 → 60分钟顺序读代码 → 40分钟手算/画图 → 50分钟小实验 → 40分钟口述与记录 → 30分钟原计划并行事项。"
    else:
        schedule = "15分钟回顾 → 45分钟顺序读代码 → 25分钟手算/画图 → 35分钟小实验 → 35分钟口述与记录 → 25分钟原计划并行事项。"
    external = number in {43, 48, 53, 75, 76, 82, 83}
    state_note = (
        "本页含报名/提交/求职/发布等外部事项：代码与材料已准备不代表这些动作已完成，实际凭证另记。"
        if external
        else "代码交付、实验运行和你的理解验收分开记录；本页不会替你勾选已掌握。"
    )
    questions = "\n".join(
        f"{index}. {qa['question']}" for index, qa in enumerate(lesson["questions"], 1)
    )
    answers = "\n\n".join(
        f"**{qa['question']}**\n\n{qa['answer']}" for qa in lesson["questions"]
    )
    if notion:
        answers = "<toggle>自测后再展开参考答案\n\n" + answers + "\n</toggle>"
    else:
        answers = (
            "<details>\n<summary>自测后再展开参考答案</summary>\n\n"
            + answers
            + "\n\n</details>"
        )
    title = (
        "## 当前生效的教学版理解计划"
        if notion
        else f"# {day}｜{source[5]}：读懂、验证、解释"
    )
    content = f"""{title}

教学方式：**助手实现代码，你负责预测、复现、解释与小幅迁移。** 本段取代下方历史内容中“从空文件手写”的执行方式；原始任务、目标与来源保留。原计划 `{source[2]}`、`{source[10]}`、预计{hours:g}小时，不自动重排日期。

### 今天我写了什么／你要理解什么

{lesson["written"]}

{state_note}

### 按这个顺序读

{chr(10).join(read_lines)}

### 核心讲解

{lesson["explanation"]}

读每个函数时做四个标记：输入的类型/形状；中间状态如何改变；输出代表什么；哪条测试能证伪它。函数旁的 `Dxx` 中文注释是阅读入口，不要求一次背完所有实现。

### 今天怎么学

{schedule}

1. 不运行，先在纸上预测一个输出或一条动作轨迹。
2. 按上面的顺序读代码，用自己的话写3–5句解释。
3. 完成下面的小实验，对照预测与实际差异。
4. 闭卷回答自测题，最后再展开答案；卡住就记具体位置。

### 小实验与运行入口

{lesson["experiment"]}

项目根目录、Conda `research-rl` 环境内：

```powershell
python -m teaching.lesson {day} --demo
```

这个入口运行轻量演示或读取已有真实报告，不会自动启动全量训练。若要复跑训练，先按 README 的配置、资源和输出目录说明操作。改变参数前写预测，完成后恢复或另存到 `data/study/`。

### 理解验收题

{questions}

3. 请用本日一个真实输出说明：它验证了什么，又没有验证什么？

{answers}

### 你需要提交什么

- [ ] 能指出今天最关键的函数，并解释输入→计算/状态变化→输出。
- [ ] 留下一条“我的预测→实际结果→为什么”的记录，而不是只粘贴成功截图。
- [ ] 闭卷回答以上两道概念题；第三题用真实实验或边界举例。
- [ ] 写出一个仍然不懂的问题；没有问题也需要说明验证方法。

在原有Notion学习日志提交，或填写本地 `teaching/submissions/{day}.md`。无需重新从零写整个模块。理解评分：0=未读；1=读过但解释不清；2=能复现并解释主要步骤；3=能预测小改动、解释失败与适用边界。达到2可提交理解验收，达到3再做迁移练习。未收到你的作答，不自动填分。

### 与原计划逐项对应

- 原任务：{source[5]}。
- 原行动：{source[6]}。
- 原产物：`{source[7]}`。
- 原工程验收：{source[8]}。
- 原竞赛／求职并行事项：{source[9]}。

工程验收继续靠代码、测试、配置和真实日志；学习验收新增你本人的解释。需要报名、提交、投递或公开发布的项目，保留本人确认与实际凭证，不从原表自动推断已完成。
"""
    return content


def build():
    source_rows = json.loads(
        (ROOT / "teaching/original_plan.json").read_text(encoding="utf-8")
    )[1:]
    authored = records()
    days_dir, submissions = ROOT / "teaching/days", ROOT / "teaching/submissions"
    days_dir.mkdir(parents=True, exist_ok=True)
    submissions.mkdir(parents=True, exist_ok=True)
    export, index = (
        [],
        [
            "# ResearchPilot-RL｜84天教学式理解计划",
            "",
            "沿用原84天顺序和目标。助手写代码并提供真实实验；你按天读懂、预测、运行轻量实验、口述和复盘。",
            "",
            "代码完成不等于个人已掌握。D01/D02保留既有工程验收，其余学习状态不自动推进。",
            "",
            "先运行 `conda activate research-rl`，在项目根目录使用 `python -m teaching.lesson D03 --demo`。",
            "",
            "每天提交用自己的话写的解释、预测与实测对照、小改动或反例、未解决问题。详见每日页；参考答案折叠在自测题后。",
            "",
            "| Day | 原任务 / 教学页 | 阅读入口 |",
            "| --- | --- | --- |",
        ],
    )
    for row in source_rows:
        day = row[0]
        lesson = authored[day]
        local, notion = guide(day, row, lesson), guide(day, row, lesson, notion=True)
        (days_dir / f"{day}.md").write_text(local, encoding="utf-8")
        path = submissions / f"{day}.md"
        if not path.exists():
            path.write_text(
                f"# {day} 理解提交（本人填写）\n\n状态：待本人学习\n\n- 实际日期/用时：\n- 阅读的函数与版本：\n- 我对计算/数据流的解释（3–5句）：\n- 运行前预测：\n- 实际命令与结果：\n- 预测差异及原因：\n- 两道概念题作答：\n- 本日结果验证了什么/未验证什么：\n- 一个小改动或反例：\n- 仍不理解的位置：\n- 自评0–3及证据：\n",
                encoding="utf-8",
            )
        export.append(
            dict(
                day=day,
                title=row[5],
                content=notion,
                local=f"teaching/days/{day}.md",
                files=lesson["files"],
            )
        )
        index.append(f"| {day} | [{row[5]}](days/{day}.md) | `{lesson['files'][0]}` |")
    (ROOT / "teaching/README.md").write_text("\n".join(index) + "\n", encoding="utf-8")
    (ROOT / "teaching/notion_lessons.json").write_text(
        json.dumps(export, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return dict(
        days=len(export), original_hours=sum(float(row[11]) for row in source_rows)
    )


if __name__ == "__main__":
    print(build())
