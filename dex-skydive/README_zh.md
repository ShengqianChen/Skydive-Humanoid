# Skydive-Humanoid — 宇树 Unitree H2 + 双 Sharpa Wave

**Skydive-Humanoid** 面向 VLM / GUI Agent 的 **Unitree H2 + 双 Sharpa Wave（58 自由度）**双臂灵巧操作模块，同时支持 **NVIDIA Isaac Lab 2.3 (RTX)** 与 **MuJoCo 3.5**。

> 完整文档、演示动图、RTX GPU 一键部署流程、`v2-unified` 统一键位、HTTP 接口说明与实测验证指标均已合并至仓库根目录 [README.zh-CN.md](../README.zh-CN.md)（[English](../README.md)）。

## 本地 CPU 快速验证

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v -rs
```

## 许可

代码采用 [MIT License](LICENSE) 开源；引用元数据见 [`CITATION.cff`](CITATION.cff)。
