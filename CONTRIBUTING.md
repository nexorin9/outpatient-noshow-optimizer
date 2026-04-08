# 贡献指南

感谢您对本项目的兴趣！我们欢迎各种形式的贡献，包括但不限于：

## 如何贡献

### 报告问题

如果您发现 bug 或有功能建议，请：

1. 搜索现有 issues 确认是否已有人报告过
2. 创建新的 issue，提供详细的问题描述
3. 如有可能，提供复现步骤和预期/实际结果

### 代码贡献

1. Fork 本仓库
2. 创建您的特性分支 (`git checkout -b feature/amazing-feature`)
3. 提交您的更改 (`git commit -m 'Add some amazing feature'`)
4. 推送到分支 (`git push origin feature/amazing-feature`)
5. 创建 Pull Request

### 开发环境设置

```bash
# 克隆仓库
git clone <your-fork-url>
cd outpatient-noshow-optimizer

# 安装 Python 依赖
pip install -r requirements.txt
pip install -e .

# 安装 Node.js 依赖
cd typescript
npm install
cd ..

# 运行测试
pytest tests/ --cov=src/python
cd typescript && npm test && cd ..
```

### 代码规范

- Python 代码遵循 PEP 8
- TypeScript 代码遵循项目自带的 ESLint 配置
- 所有新功能需要添加对应的测试
- 确保所有测试通过后再提交 PR

### 测试覆盖

本项目要求：

- Python 代码保持或提升现有测试覆盖率
- 所有新增的 Python 模块需要有对应的 pytest 测试
- TypeScript 代码需要通过 jest 测试

## 项目结构

```
outpatient-noshow-optimizer/
├── src/python/       # Python 核心引擎
├── typescript/       # Node.js CLI 和 Web
├── tests/            # 测试代码
├── data/             # 示例数据
└── scripts/          # 工具脚本
```

## 许可证

通过贡献代码，您同意您的贡献将遵循 MIT 许可证。
