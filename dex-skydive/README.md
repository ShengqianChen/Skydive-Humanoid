# Skydive-Humanoid — Unitree H2 + Dual Sharpa Wave

Bimanual dexterous manipulation module of **Skydive-Humanoid** for **Unitree H2 + Dual Sharpa Wave (58-DoF)** using onboard RGB-D — running identically on **NVIDIA Isaac Lab 2.3 (RTX)** and **MuJoCo 3.5**.

> Full documentation, demos, GPU deployment instructions, unified `v2-unified` keymap, HTTP API, and verification metrics have been merged into the repository root [README.md](../README.md) ([简体中文](../README.zh-CN.md)).

## Quick CPU Test

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -v -rs
```

## License

Code is released under the [MIT License](LICENSE). Citation metadata is provided in [`CITATION.cff`](CITATION.cff).
