"""Create review/interview templates without impersonating the learner's answers."""

import json
from pathlib import Path

from teaching.curriculum import records

ROOT = Path(__file__).resolve().parents[1]


def build():
    rows = json.loads(
        (ROOT / "teaching/original_plan.json").read_text(encoding="utf-8")
    )[1:]
    evidence = {
        1: "gradcheck.json",
        2: "../tests/test_mini_llm.py",
        3: "mini_llm_report.md",
        4: "retrieval_ablation.md",
        5: "../docs/model_data_card.md",
        6: "../docs/architecture.md",
        7: "../experiments/ppo_run01/result.json",
        8: "trajectory_analysis.md",
        9: "technical_report.md",
        10: "validation.json",
        11: "mock_interview01.md",
        12: "final_portfolio.md",
    }
    for week in range(1, 13):
        path = ROOT / f"reports/week{week:02}.md"
        if path.exists():
            continue
        days = rows[(week - 1) * 7 : week * 7]
        topics = "\n".join(
            f"- [{row[0]} {row[5]}](../teaching/days/{row[0]}.md)" for row in days
        )
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            f"# W{week:02} 教学复盘\n\n状态：材料已准备，个人复盘待本人填写。不是已经完成一周学习的证明。\n\n## 本周原主题\n\n{topics}\n\n## 助手提供的工程证据\n\n[本周重点记录]({evidence[week]})。全局真实结果和限制见[技术报告](technical_report.md)，实际测试/部署见[验证记录](validation.json)。\n\n## 本人闭卷回忆\n\n- 我能讲清的两个计算/状态变化：\n- 不能解释的一个函数或公式：\n- 本周预测与实测最不一致的地方：\n- 一个反例/失败及原因：\n- 我实际投入的时间：\n- 下周唯一优先补的短板：\n\n## 恢复与备份\n\n确认日志保存、权重不误入Git、休息安排。不得自动填‘已掌握’、面试通过、比赛提交或投递成功。\n",
            encoding="utf-8",
        )
    lessons = records()
    for interview, days in [
        (1, [3, 6, 10, 19, 25, 29, 34, 38, 46, 64]),
        (2, [37, 39, 44, 45, 46, 50, 54, 59, 61, 72]),
    ]:
        body = f"# 第{interview}次模拟面试（45分钟，待本人作答）\n\n5分钟项目概述，25分钟技术题，10分钟追问与反例，5分钟复盘。每题0–2分：0解释错误/不会；1说出概念但无证据；2能结合实现、形状或轨迹解释并回答反例。参考材料不等于本人得分。\n"
        for index, day in enumerate(days, 1):
            lesson = lessons[f"D{day:02}"]
            body += f"\n## {index}. D{day:02}：{lesson['questions'][0]['question']}\n\n本人回答：\n\n追问：请举一个错误实现或适用边界，并说明哪条测试/日志能发现它。\n\n得分与依据：待作答。\n\n<details><summary>作答后查看参考</summary>\n\n{lesson['questions'][0]['answer']} 阅读：`{lesson['files'][0]}`。\n\n</details>\n"
        body += "\n## 面试后记录\n\n真实总分：待评；录音/口述证据：待本人提供；最不清楚的3题：待填。未自动向任何公司发送申请。\n"
        path = ROOT / f"reports/mock_interview{interview:02}.md"
        if not path.exists():
            path.write_text(body, encoding="utf-8")
    # Self-contained core notebook; no project package is assumed on Kaggle.
    import nbformat

    core = (
        (ROOT / "competition/baseline.py")
        .read_text(encoding="utf-8")
        .split('if __name__ == "__main__":')[0]
    )
    core = core.replace(
        "from researchpilot_rl.io import sha256, write_json",
        """import hashlib
def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write_json(path, value):
    import json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")""",
    )
    notebook = nbformat.v4.new_notebook(
        cells=[
            nbformat.v4.new_markdown_cell(
                "# Name That LLM 离线基线模板\n\n未用真实赛事数据或官方Notebook验证。先本人接受规则并挂载真实数据；按官方schema设置下方参数。没有安装/下载代码，依赖平台已有pandas/sklearn/pyarrow。合成smoke不是竞赛成绩。"
            ),
            nbformat.v4.new_code_cell(core),
            nbformat.v4.new_code_cell("""# 根据本人挂载的真实数据修改；保持None时明确停止，避免生成冒充提交的结果。
TRAIN_PATH = None
TEST_PATH = None
SAMPLE_PATH = None
TEXT_COL, TARGET_COL, GROUP_COL, ID_COL = "response", "model", "prompt_id", "id"
if not all([TRAIN_PATH, TEST_PATH, SAMPLE_PATH]):
    raise ValueError("请先配置真实train/test/sample路径，并核对官方列名")
result = train(TRAIN_PATH, output="/kaggle/working/run", text_col=TEXT_COL, target_col=TARGET_COL, group_col=GROUP_COL)
print(result)
prediction = predict("/kaggle/working/run", TEST_PATH, "/kaggle/working/submission.parquet", id_col=ID_COL, sample_path=SAMPLE_PATH)
print(prediction.head())"""),
        ],
        metadata={
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            }
        },
    )
    nbformat.validate(notebook)
    nbformat.write(notebook, ROOT / "kaggle/baseline.ipynb")
    return dict(
        weeks=12,
        interviews=2,
        notebook="template, schema validated; no official execution",
    )


if __name__ == "__main__":
    print(build())
