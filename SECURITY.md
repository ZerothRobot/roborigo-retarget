# 安全策略

## 报告问题

请通过 GitHub 的私有漏洞报告（Security → Report a vulnerability）联系维护者，
不要开公开 issue。

## 适用范围

本仓库是离线数据处理与可视化的研究/工程代码，不包含服务端组件，
也不处理个人数据。主要风险面：

- 加载外部 npz / BVH / XML 文件时的解析健壮性
- `tools/serve_view.py` 的本地静态服务器（默认仅监听 127.0.0.1）

## 支持版本

只对 `main` 分支的最新提交提供修复。
