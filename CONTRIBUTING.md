# 贡献指南

感谢你对本项目的兴趣。提交 Issue 或 Pull Request 前请先读完本页。

## 提 Issue

- Bug 请用 Bug 报告模板，写清复现步骤、期望与实际行为、环境
  （操作系统、Python 版本、注册人数、音频场景）。
- 功能建议请用功能请求模板，说明使用场景。
- 声纹/隔离效果类问题请附可公开的测试音频或构造方法；
  **不要上传真实个人录音、声纹数据或任何密钥**。

## 开发环境

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
scripts/download_models.sh   # 模型约 340MB，不入库
```

## 跑测试

无需模型与密钥的检查（CI 同款）：

```bash
.venv/bin/python -m compileall sherpa_voice tests
.venv/bin/python tests/everos_e2e.py --dry-run
.venv/bin/python tests/reply_mock.py
```

完整回归（需模型）：

```bash
.venv/bin/python tests/regression.py
.venv/bin/python tests/api_smoke.py
```

改编排/阈值逻辑时，请同时跑回归与校准脚本，并在 PR 中贴出
认出人数、CER、陌生人拒识结果；阈值变更须附样本依据，
不要凭感觉调参。

## Pull Request

- 一个 PR 只做一件事，标题写清改动。
- 不提交模型、音频、声纹注册表、测试结果 JSON、`.env` 或任何密钥
  （`.gitignore` 已覆盖，提交前仍请自查 `git status`）。
- 新增功能请同步更新 `docs/API.md`（如涉及接口）与 `CHANGELOG.md`
  的 Unreleased 一节。
- 能力边界如实标注：未实测的场景不要写成已支持。

## 安全约定

- 服务默认只绑 `127.0.0.1`；未设 `SHERPA_VOICE_TOKEN` 时不要暴露公网。
- 密钥只走环境变量，不要写进代码、日志或 Issue。
- 声纹分数只做记忆路由，不是身份认证；相关改动请勿弱化
  `memory_eligible` 门控（访客/降级/短指令不写长期记忆）。
