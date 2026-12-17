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

## 仓库结构

```
.
├── Dockerfile              构建镜像（PyPI 依赖）
├── Dockerfile.offline      原比赛包构建方式（使用 wheels/ 离线安装，需自行补齐 wheels）
├── requirements.txt
├── run.sh                  入口：-input <dir> -output <dir>
├── agent.py                主流程与降级链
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
└── models/                 检测器权重与类别
```

## 复现方式

```bash
docker build -t eda2606n5 .
docker run --rm \
  -e LLM_API_KEY=... -e LLM_BASE_URL=... -e LLM_MODEL=... \
  -v /path/to/images:/data -v /path/to/out:/out \
  eda2606n5 -input /data -output /out
```

主要环境变量（均有默认值）：`LLM_ENABLE_THINKING=0`、`LLM_WORKERS=6`、`LLM_TIMEOUT_SECONDS=180`、
`LLM_MAX_TOKENS=16384`、`HYBRID_REVIEW_ROUTER=enabled`、`LOCAL_DETECTOR_WEIGHTS=/submission/models/detector.onnx`。

模型温度为 0，所有参数走环境变量，包内不含任何凭据。

## 说明

- 离线依赖的 `wheels/`（约 95 MB）未纳入本仓库，可用 `pip install -r requirements.txt` 联网安装。
- 本仓库只包含源代码与运行所需文件；课程报告与幻灯片通过教学网单独提交。
- 贡献边界：几何层、锚点、槽位、连通判据、门控与校验为本组实现；多模态模型接口未做微调；引脚库为公开资料；ONNX 检测器由 Dataset300 训练。
