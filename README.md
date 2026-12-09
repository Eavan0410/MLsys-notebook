# MLsys-notebook

**English** | [中文](README.zh-CN.md)

Projects and notes from the ML and ML-systems courses I take or study on my own.
Each course has its own folder. Inside it, every project is self-contained (report, code,
measurements), and `notes/` holds my lecture notes.

## Courses

| Folder | Course | Projects |
| --- | --- | --- |
| [hpml](hpml) | High Performance Machine Learning (COMS 6998), Columbia, Fall 2026 | [ml-perf-engineering](hpml/ml-perf-engineering): roofline-guided study of training, CUDA kernels and LLM inference |

More courses will be added (Machine Learning, Quantum Machine Learning, Stanford CS336).

## Layout

```text
MLsys-notebook/
├── <course>/
│   ├── README.md        # course info + list of projects
│   ├── <project>/       # one folder per project
│   └── notes/           # lecture notes
└── ...
```
