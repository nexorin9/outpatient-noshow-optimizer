# 门诊爽约预测与候诊窗口优化系统

[![CI Tests](https://img.shields.io/github/actions/workflow/status/YOUR_USERNAME/outpatient-noshow-optimizer/test.yml?branch=main&style=flat-square)](https://github.com/YOUR_USERNAME/outpatient-noshow-optimizer/actions)
[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue?style=flat-square)](https://www.python.org/)
[![Node.js Version](https://img.shields.io/badge/node.js-18%2B-green?style=flat-square)](https://nodejs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow?style=flat-square)](LICENSE)

## 项目背景

### 行业痛点

医院门诊普遍面临**爽约率高**导致空诊率上升的问题：

- **资源浪费**：医生出诊时间被无效预约占用，真正需要就诊的患者反而约不到号
- **运营损失**：根据行业数据，部分专科医院爽约率可达 20-30%，造成大量医疗资源空置
- **管理难题**：传统排班依赖经验，难以量化预测和系统性优化

### 解决方案

本系统针对「爽约率高导致空诊率上升」这一痛点，提供基于机器学习的爽约概率预测与 CP-SAT 约束求解的候诊窗口优化方案：

1. **爽约预测**：使用 LightGBM 模型预测患者爽约概率，综合历史数据、预约提前天数、天气、科室历史爽约率等因素
2. **窗口优化**：基于预测结果，使用 Google OR-Tools CP-SAT 求解器推荐各科室最优预约时间窗口
3. **可视化报告**：生成科室爽约率排名、时段热力图、优化对比等可视化报告

### 核心价值

- **降低空诊率**：通过预测优化，相比基线规则（提前7天以上预约则预测爽约）AUC 提升约 15%
- **量化决策**：将抽象的「这个科室爽约率偏高」转化为可操作的排班建议
- **即插即用**：提供 demo 模式，无需配置即可体验完整流程

## 技术方案

### 预测模型

- **算法**：LightGBM 二分类模型
- **特征工程**：
  - 患者历史爽约次数/比率
  - 预约提前天数（lead_days）
  - 星期、时段、是否节假日
  - 科室/医生历史爽约率
  - 当日天气（温度、降雨概率）
- **无 LLM**：纯统计+机器学习，避免大模型幻觉风险

### 优化引擎

- **求解器**：Google OR-Tools CP-SAT 约束求解器
- **决策变量**：各科室各时段可预约数量
- **约束条件**：
  - 医生每周出诊总时长上限
  - 每日每科最大候诊容量
  - 高爽约率科室自动压缩预约数
- **目标函数**：最大化 Σ预约数×(1-爽约概率)

### 技术栈

| 层级 | 技术 |
|------|------|
| 核心引擎 | Python 3.10+ |
| 预测模型 | LightGBM、scikit-learn |
| 优化引擎 | Google OR-Tools CP-SAT |
| CLI | argparse、TypeScript/yargs |
| Web 可视化 | Express、Chart.js |
| 测试 | pytest、jest |

## 安装步骤

### 环境要求

- Python 3.10+
- Node.js 18+
- npm 或 yarn

### 安装依赖

```bash
# 1. 克隆项目
git clone <repository-url>
cd outpatient-noshow-optimizer

# 2. Python 依赖
pip install -r requirements.txt

# 安装可编辑模式（可选，获得命令行工具）
pip install -e .

# 3. Node.js 依赖
cd typescript
npm install
cd ..
```

### 验证安装

```bash
# Python 命令行工具
noshow-predict --help
noshow-optimize --help
noshow-report --help

# 或使用 python -m 方式
python -m src.python.cli.main --help
```

## 快速开始

### 方式一：Demo 模式（一键体验）

```bash
# 使用内置示例数据演示完整流程
python -m src.python.cli.main demo

# Node.js CLI 方式
cd typescript
npm run cli -- demo
```

Demo 模式会自动：
1. 使用内置 200 条模拟预约数据训练模型
2. 预测患者爽约概率
3. 运行 CP-SAT 优化排班
4. 生成 HTML 分析报告
5. 启动 Web 可视化看板（可选）

### 方式二：命令行分步使用

```bash
# 第1步：预测爽约概率
python -m src.python.cli.main predict \
  --input data/sample/sample_appointments.csv \
  --weather data/sample/sample_weather.csv \
  --output output/predictions.csv

# 第2步：优化候诊窗口
python -m src.python.cli.main optimize \
  --input output/predictions.csv \
  --master-data data/sample/sample_master.csv \
  --output output/optimal_slots.json

# 第3步：生成分析报告
python -m src.python.cli.main report \
  --input output/predictions.csv \
  --optimal-slots output/optimal_slots.json \
  --master-data data/sample/sample_master.csv \
  --format both
```

### 方式三：Web 可视化看板

```bash
# 启动 Web 服务器
python -m src.python.cli.main serve

# 或使用 Node.js CLI
cd typescript
npm run cli -- serve
```

访问 `http://localhost:3000` 查看可视化看板。

## 示例数据

项目提供了两套示例数据：

### data/demo/（快速演示用）

| 文件 | 说明 |
|------|------|
| `sample_appointments.csv` | 200条预约记录（2026-04-01至2026-05-25） |
| `sample_weather.csv` | 55天天气数据 |
| `sample_master.csv` | 8个科室、16名医生主数据 |
| `sample_predictions.json` | 预生成预测结果 |

适合快速体验完整流程。

### data/sample/（完整示例数据集）

| 文件 | 说明 |
|------|------|
| `sample_appointments.csv` | **500条**预约记录（2026-03-01至2026-05-31） |
| `sample_weather.csv` | 90天天气数据 |
| `sample_master.csv` | **10个科室、30名医生**主数据 |
| `sample_predictions_output.csv` | 预生成的预测结果（含爽约概率） |

可直接使用 `data/sample/` 中的数据进行训练、预测和优化。

## 命令用法

### predict — 预测爽约概率

```bash
python -m src.python.cli.main predict [选项]

选项：
  --input PATH          预约记录CSV文件路径（必需）
  --weather PATH        天气数据CSV文件路径（可选）
  --output PATH         输出文件路径（必需）
  --model PATH          模型文件路径（默认：models/noshow_model.pkl）
  --threshold FLOAT     爽约概率阈值（默认：0.5）
  --show-progress       显示进度条

示例：
  python -m src.python.cli.main predict \
    --input data/sample/sample_appointments.csv \
    --weather data/sample/sample_weather.csv \
    --output output/predictions.csv \
    --threshold 0.4
```

**输出文件格式（CSV）**：

| 字段 | 说明 |
|------|------|
| patient_id | 患者ID |
| department | 科室 |
| doctor | 医生 |
| appointment_date | 预约日期 |
| noshow_probability | 爽约概率（0-1） |
| prediction | 预测结果（0=就诊，1=爽约） |

### optimize — 优化候诊窗口

```bash
python -m src.python.cli.main optimize [选项]

选项：
  --input PATH          预测结果CSV文件（必需）
  --master-data PATH    科室/医生主数据CSV（必需）
  --output PATH         输出JSON文件路径（必需）
  --time-limit INT      CP-SAT超时秒数（默认：30）
  --department-filter TEXT  只优化指定科室（可选）
  --max-capacity INT    每日每科最大容量（默认：50）
  --min-departments INT 每时段最少开诊科室数（默认：3）
  --max-daily INT       每人每天最大预约数（默认：2）

示例：
  python -m src.python.cli.main optimize \
    --input output/predictions.csv \
    --master-data data/sample/sample_master.csv \
    --output output/optimal_slots.json \
    --time-limit 60 \
    --department-filter "内科"
```

**输出文件格式（JSON）**：

```json
{
  "optimal_slots": [
    {
      "department": "内科",
      "doctor": "张医生",
      "date": "2026-05-01",
      "time_slot": "MORNING",
      "recommended_slots": 15,
      "expected_noshow_rate": 0.25
    }
  ],
  "total_improvement": "4.49%",
  "solver_status": "OPTIMAL"
}
```

### report — 生成分析报告

```bash
python -m src.python.cli.main report [选项]

选项：
  --input PATH          预测结果CSV文件（必需）
  --master-data PATH    科室/医生主数据CSV（可选）
  --optimal-slots PATH  优化结果JSON文件（可选）
  --format TEXT         输出格式：html/json/csv/both（默认：html）
  --output-dir PATH     输出目录（默认：output）
  --detailed            生成详细报告（含趋势分析、时段雷达图）

示例：
  python -m src.python.cli.main report \
    --input output/predictions.csv \
    --optimal-slots output/optimal_slots.json \
    --master-data data/sample/sample_master.csv \
    --format both \
    --detailed
```

### serve — 启动 Web 可视化看板

```bash
python -m src.python.cli.main serve [选项]

选项：
  --port INT     服务端口（默认：3000）
  --data-dir     数据目录（默认：data/demo）

示例：
  python -m src.python.cli.main serve --port 8080
```

访问 `http://localhost:3000` 查看：
- 科室爽约率柱状图
- 时段爽约概率热力图
- 优化前后空诊率对比
- 高风险患者表格

### demo — 一键演示

```bash
python -m src.python.cli.main demo [选项]

选项：
  --time-limit INT    优化超时秒数（默认：30）

示例：
  python -m src.python.cli.main demo
```

## 输出文件说明

### 预测输出

| 文件 | 格式 | 说明 |
|------|------|------|
| `predictions.csv` | CSV | 每条预约的爽约概率 |
| `predictions.json` | JSON | 同上，JSON格式 |

### 优化输出

| 文件 | 格式 | 说明 |
|------|------|------|
| `optimal_slots.json` | JSON | 各科室各时段推荐预约数 |
| `optimal_slots.csv` | CSV | 同上，CSV格式 |

### 报告输出

| 文件 | 格式 | 说明 |
|------|------|------|
| `noshow_report.html` | HTML | 爽约分析报告（可视化） |
| `report_summary.json` | JSON | 报告摘要统计 |
| `department_noshow_ranking.csv` | CSV | 科室爽约率排名 |
| `detailed_report.html` | HTML | 详细报告（含趋势分析） |

### Web 看板 API

| 端点 | 说明 |
|------|------|
| `GET /api/predictions` | 预测结果 |
| `GET /api/optimizations` | 优化结果 |
| `GET /api/departments` | 科室列表 |
| `GET /api/report-summary` | 报告摘要 |

## 目录结构

```
outpatient-noshow-optimizer/
├── src/python/          # Python 核心代码
│   ├── models/          # 数据模型和预测模型
│   │   ├── schemas.py           # 数据结构定义
│   │   ├── feature_matrix.py    # 特征工程
│   │   └── noshow_predictor.py  # LightGBM 预测器
│   ├── engine/          # CP-SAT 优化引擎
│   │   └── scheduler.py         # 候诊窗口优化
│   ├── adapters/        # 数据适配层
│   │   ├── his_adapter.py       # HIS 预约数据
│   │   ├── weather_adapter.py    # 天气数据
│   │   └── master_data_adapter.py # 科室/医生主数据
│   ├── utils/           # 工具模块
│   │   ├── config.py            # 配置管理
│   │   └── logger.py            # 日志工具
│   └── cli/             # CLI 主入口
│       └── main.py              # argparse CLI
├── typescript/          # TypeScript/Node.js 代码
│   ├── src/
│   │   ├── cli.ts              # yargs CLI 入口
│   │   ├── commands/           # CLI 子命令
│   │   └── server.ts           # Express API 服务器
│   ├── public/          # Web 前端静态文件
│   └── dist/            # 编译输出
├── data/                # 数据目录
│   ├── demo/            # 演示数据
│   └── sample/          # 完整示例数据
├── templates/           # 报告模板
│   ├── report_template.html    # 基础报告模板
│   └── detailed_report.html    # 详细报告模板
├── tests/               # 测试代码
│   ├── test_*.py              # Python pytest 测试
│   └── test_*.ts              # TypeScript jest 测试
├── scripts/             # 脚本
│   ├── train_model.py         # 模型训练
│   ├── optimize_schedule.py   # 优化演示
│   └── generate_sample_data.py # 示例数据生成
├── models/              # 模型存储
│   └── noshow_model.pkl       # 训练好的模型
├── logs/                # 日志目录
└── output/              # 输出目录（运行时生成）
```

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
