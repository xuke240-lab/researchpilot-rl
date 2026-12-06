# 运行与部署

Git保留JSON/JSONL/CSV实测文件的原始字节，使SHA清单在Windows/Linux一致；源码版本摘要则统一按LF计算，避免换行符造成假差异。

## 现有Conda环境

在项目根目录：

```powershell
conda activate research-rl
python -m pip install -e ".[llm,test]"
python -m pytest -q
python -m teaching.lesson D03 --demo
python -m demo.app
python -m researchpilot_rl.server.app
```

浏览器打开http://127.0.0.1:8000/docs。本地服务默认BM25+规则+元数据抽取，不需要下载LLM，也不进行付费API调用。语料和QA随源码提供；外部下载只在明确执行fetch_models/prepare命令时发生。

## 新环境 / WSL

先安装适配硬件的PyTorch，再安装本项目：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch
python -m pip install -e '.[llm,test]'
python -m pytest -q
python -m demo.app
```

GPU版按[PyTorch官方安装说明](https://pytorch.org/get-started/locally/)选择驱动匹配的构建。本机当前torch2.15.0+cu132；`requirements-dev.lock`是本机快照，不是跨平台锁定保证。具体重建测试范围见`reports/validation.json`；没有运行过的跨机器/WSL路径保持未验证。

## 模型与索引

```powershell
python -m researchpilot_rl.scripts.fetch_models
python -m researchpilot_rl.scripts.fetch_models --model sentence-transformers/all-MiniLM-L6-v2 --output data/models/minilm
python -m researchpilot_rl.scripts.build_index --dense
$env:RP_INDEX = "data/index"
$env:RP_POLICY_CHECKPOINT = "experiments/ppo_seed42/best.pt"
python -m researchpilot_rl.server.app
```

模型下载锁定当时的revision并保存manifest。训练权重不进Git；新环境要按README复训PPO或从你自己的可信本地备份恢复。0.5B SFT需要基座，LoRA adapter不能单独运行。

## Docker CPU服务

```powershell
docker build -t researchpilot-rl:local .
docker run --rm -p 127.0.0.1:8000:8000 researchpilot-rl:local
```

镜像是CPU检索服务，不含0.5B基座与训练检查点。启动验证情况以实际检查记录为准；未运行成功前不称为已部署。默认用于本地演示，没有添加生产认证或多租户隔离，不应直接当公网服务部署。
