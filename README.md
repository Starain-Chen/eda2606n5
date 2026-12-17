# AI 驱动的 PCB 原理图自动解析（eda2606n5）

VLSI CAD Fall 2026 课程项目 ｜ 选题来自 2026 EDA 精英挑战赛 赛题六。

输入一张 PCB 原理图位图，输出元件、引脚、网络三段结构化 JSON；采用「语义交给模型、几何交给像素、规范交给规则」的三层流水线。

## 结果摘要

| 指标 | 数值 |
|---|---|
| 官方终测案例 | 46 |
| 逐例均分 | 80.72 |
| 技术验收总分 | 77.20 |
| 晋级队伍排名 | 33 / 61 |
| 平均 token | 约 3.5 万 / 例 |

## 复现需要准备什么

| 需要 | 说明 |
|---|---|
| 运行环境 | 以下命令使用 Docker，构建时需联网安装依赖 |
| 一组原理图图像 | `.png / .jpg / .jpeg`，文件名即案例名且互不相同（如 `6.png`、`12.png`） |
| 千问（Qwen）多模态 API | 使用 OpenAI 兼容的 `chat/completions` 接口；默认指向阿里云百炼 `https://dashscope.aliyuncs.com/compatible-mode/v1`，默认模型 `qwen3.8-flash`，可用环境变量覆盖 |

> 仓库**不含任何 API 密钥**，也**不含官方评测集图像**（仅附一张公开样例 `sample/6.png` 用于冒烟测试）。评测图像来自赛题平台/课程方，请自行放入输入目录。

## API 配置

比赛终测由平台注入模型配置。课程复现需要运行者自行提供千问 API Key，调用消耗该密钥所属账号的额度，可能产生费用。使用千问服务无需 OpenAI 账号。完整推理会将图片区域发送到配置的模型服务，请使用可信的官方接口和允许上传的图像。

先完成下方第 1 步克隆仓库和构建镜像，再在仓库根目录执行以下任一命令。已有 `.env` 时请直接编辑，避免覆盖。

- Windows PowerShell 用 `Copy-Item .env.example .env`
- Linux 或 macOS 用 `cp .env.example .env`

在本地编辑 `.env`，填写自己的密钥，并按千问控制台确认同一服务对应的接口地址和可用模型。地址不含 `/chat/completions`，程序会自动追加。模型需要支持图片输入和 `enable_thinking=false`。不要把真实密钥写入 README、模板、源码或 Dockerfile。不要上传 .env，网页上传时也要手动排除。

| 变量 | 含义 | 默认值 |
|---|---|---|
| `LLM_API_KEY` | 密钥（**必填**，缺失会直接退出） | 无 |
| `LLM_BASE_URL` | OpenAI 兼容接口根地址 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `LLM_MODEL` | 多模态模型名 | `qwen3.8-flash` |

## 复现步骤

### 1. 构建镜像

```bash
git clone https://github.com/Starain-Chen/eda2606n5.git
cd eda2606n5
docker build -t eda2606n5 .
```

> `Dockerfile` 通过 PyPI 安装依赖，构建时需要联网。
> 比赛用的 `Dockerfile.offline` 另需预先加载 `edarace-agent-base:ubuntu24` 并备齐 `wheels/`。仓库未提供这两项，课程复现请使用上述默认构建命令。离线安装依赖后，完整推理仍需联网访问千问。

### 2. 准备输入与输出目录

```text
input/
├── 6.png
├── 12.png
└── ...
```

输入目录会被**递归扫描**所有 `.png/.jpg/.jpeg`；只按文件名（不含扩展名）区分案例，**不同子目录下不允许同名**，否则程序报错退出。

### 3. 运行

在仓库根目录执行，先创建本地 input 和 output 目录并放入图片。

```bash
docker run --rm --env-file .env -v "$PWD/input:/data:ro" -v "$PWD/output:/out" eda2606n5 -input /data -output /out
```

### 3.1 用公开样例测试

仓库自带 `sample/6.png` 和人工对照标注 `sample/6_GT.json`。先创建 out_smoke 目录。以下命令会实际调用模型并可能计费。

```bash
docker run --rm --env-file .env -v "$PWD/sample:/data:ro" -v "$PWD/out_smoke:/out" eda2606n5 -input /data -output /out
```

查看 `out_smoke/final_results/6_Pred.json` 和 `out_smoke/decision_log.json`，并核对 `out_smoke/diagnostics/tile_status.json` 中的请求状态。仅生成文件无法证明 API 调用成功。

### 4. 查看输出

```text
output/
├── decision_log.json
├── final_results/
│   ├── 6_Pred.json          ← 最终结果（components / pins / nets）
│   ├── 12_Pred.json
│   └── decision_log.json    ← token 用量、成功案例数、stop_reason
└── diagnostics/
    ├── tile_status.json     ← 分块与复核任务的状态
    ├── hybrid_decisions.json ← 本地复核决策记录
    ├── 6_cv.json            ← 几何层改动与告警
    └── 6_tile_0.json ...    ← 分块请求的响应记录或错误信息
```

完整的字段示例见 [公开样例标注](sample/6_GT.json)。标注用于对照，程序预测结果可能与标注不同。

### 5. 如何确认跑成功

- `final_results/*_Pred.json` 的数量等于输入图像数量
- 每个文件都是合法 JSON，且 `components / pins / nets` 三个键存在
- `decision_log.json` 中的 `successful_cases` 只统计至少得到一条识别记录的案例。即使等于 `cases`，也应检查最终元件、引脚和网络内容，并对照样例标注检查关键字段。
- 查看 `token_usage.total_tokens`、`stop_reason` 和 `diagnostics/tile_status.json`。若出现 `Repeated API failures`，优先检查密钥、服务地址、模型权限与网络。
- 若 `stop_reason` 是 `Run budget`，说明自设预算到了，可用 `LLM_RUN_BUDGET_SECONDS` 调大

## 常用环境变量

| 变量 | 默认 | 作用 |
|---|---|---|
| `LLM_MAX_TOKENS` | 16384 | 单次回答上限 |
| `LLM_WORKERS` | 6 | 并发请求数 |
| `LLM_TIMEOUT_SECONDS` | 180 | 分块子进程超时，单位为秒，上限 180 秒 |
| `LLM_REQUEST_TIMEOUT` | 170 | HTTP 请求超时参数，单位为秒 |
| `LLM_RUN_BUDGET_SECONDS` | 自动 | 整批运行预算；未设时按 `min(6300, max(1050, 60×案例数))` 秒 |
| `LLM_IC_REFINE` | 1 | IC 槽位精修开关 |
| `LLM_SYMBOL_REVIEW` | 1 | 符号复核开关 |
| `HYBRID_REVIEW_ROUTER` | enabled | 复核门控路由 |
| `LOCAL_DETECTOR_WEIGHTS` | models/detector.onnx | 本地检测器权重 |
| `CV_ADAPTIVE_PALETTE` | 1 | 自适应配色 |

请求固定使用 `temperature=0` 和 `enable_thinking=false`。在线服务的输出仍可能波动。`Dockerfile` 只设置部分默认值，其余参数见 `agent.py` 和 `tile_model.py`。

## 仓库结构

```
.
├── Dockerfile              构建镜像（PyPI 依赖）
├── Dockerfile.offline      离线构建（需自行补齐 wheels/）
├── requirements.txt
├── run.sh                  入口：-input <dir> -output <dir>
├── agent.py                主流程、降级链、请求预算
├── tile_model.py           瓦片识别与双视图请求
├── vision.py               几何层：掩膜、符号体、引脚接点、连通判据
├── symbol_geometry.py      符号几何（含二极管等）
├── palette.py              自适应配色与健康度
├── overlap_geometry.py     重叠区去重
├── local_detector.py       本地 ONNX 检测器（门控）
├── hybrid_router.py        复核路由
├── symbol_review.py        符号复核
├── semantics.py            语义字段
├── pin_repair.py           引脚修复
├── coordinates.py          坐标归一化
├── result_format.py        结果规范化与校验
├── tile_prompt.txt         提示词
├── ic_library.json         公开器件引脚库
├── models/                 检测器权重与类别
└── sample/                 公开样例图 6.png 与 6_GT.json（冒烟测试）
```

## 说明与限制

- 无 API 密钥时程序会直接退出（`Missing LLM_API_KEY`）；部分请求失败时程序会尽量保留已有结果。累计 API 失败达到 6 次且所有案例都没有识别记录时，程序会提前停止。最终输出可能是空网表。
- 运行时间与 token 消耗取决于图像数量与 API 速度；我们 46 例的终测平均约 3.5 万 token/例。
- 离线依赖 `wheels/`（约 95 MB）未纳入本仓库，可用 `pip install -r requirements.txt` 联网安装。
- 本仓库只包含源代码与运行所需文件；课程报告与幻灯片通过教学网单独提交。
- 贡献边界：几何层、锚点、槽位、连通判据、门控与校验为本组实现；多模态模型接口未做微调；引脚库为公开资料；ONNX 检测器由 Dataset300 训练。
