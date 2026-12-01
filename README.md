# CS336 Spring 2026 Assignment 3: Scaling

For a full description of the assignment, see the assignment handout at
[cs336_assignment3_scaling.pdf](./cs336_assignment3_scaling.pdf).

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## 在自己的 A800 服务器上运行

本地入口使用课程的 JAX/Equinox 模型、优化器、训练步和验证损失。每个进程使用一张可见 GPU，四张卡可以同时跑四组独立配置。以下命令在 Ubuntu 服务器的仓库根目录执行。

### 安装和单卡自检

Ubuntu 20.04、A800 和 535 驱动使用 CUDA 12 版 JAX。创建独立环境，使用其中的 Python 启动训练，避免普通 `uv run` 同步回课程服务端环境。需要能访问 Python 包索引，首次安装还可能需要下载 Python 3.12。

```bash
uv venv --python 3.12 .venv-a800
uv pip install --python .venv-a800/bin/python -r requirements-a800.txt
CUDA_VISIBLE_DEVICES=0 .venv-a800/bin/python -m cs336_scaling.local.train --smoke
```

成功时终端会输出 GPU 型号、两条含有限 `val_loss` 的记录，打印的目录里会出现 `result.json`。自检在合成数据上执行四个优化步和两次验证，结果带有 `synthetic-smoke` 标记。正式拟合只读取 `data_kind=corpus` 的完成记录。

若 CUDA 后端初始化失败，先检查当前容器能否访问设备，再运行下面的诊断。输出应列出一张 A800。若报错提到 cuDNN/cuBLAS 版本冲突，检查 `LD_LIBRARY_PATH` 中的旧 toolkit 库是否优先于环境里的 CUDA 12 wheels；容器所需的驱动库路径应保留。

```bash
CUDA_VISIBLE_DEVICES=0 JAX_PLATFORMS=cuda .venv-a800/bin/python -c 'import jax; print(jax.__version__, jax.devices())'
```

### 准备真实语料并跑第一组配置

默认从 Hugging Face 获取 DCLM parquet 和课程使用的 Llama-2 tokenizer。按需下载整片 parquet，分批编码，只写指定数量的 token。HF 缓存和输出目录都可放在 CephFS；多组训练共享同一份只读 token 文件。

```bash
.venv-a800/bin/python -m cs336_scaling.local.prepare --output local-data/dclm --train-tokens 1048576
CUDA_VISIBLE_DEVICES=0 .venv-a800/bin/python -m cs336_scaling.local.train --data local-data/dclm --config examples/a800.json
```

如果下载 tokenizer 的第一次 HEAD 请求报 `[Errno 99] Cannot assign requested address`，请先确认计算节点能访问所用的下载端点。旧环境里的 `huggingface-hub==1.12.0` 还可能在重试时报告 `client has been closed`。可以单独更新下载客户端，并为本次公开数据下载指定节点可访问的镜像：

```bash
uv pip install --python .venv-a800/bin/python "huggingface-hub==1.27.0"
HF_ENDPOINT=https://hf-mirror.com HF_HUB_DISABLE_IMPLICIT_TOKEN=1 \
    .venv-a800/bin/python -m cs336_scaling.local.prepare --output local-data/dclm --train-tokens 1048576
```

如果计算节点没有外网，可在有网络的登录节点或个人电脑上进入这个仓库，用 CPU 准备同一份数据。下面这条命令只安装数据准备依赖：

```sh
uv run --no-project --python 3.12 --with numpy==2.4.4 --with pyarrow==20.0.0 --with tokenizers==0.22.2 --with huggingface-hub==1.27.0 python -m cs336_scaling.local.prepare --output local-data/dclm --train-tokens 1048576
```

若登录节点共享同一 CephFS 目录，命令成功后计算节点可以直接训练。否则将生成的整个 `local-data/dclm` 目录复制到服务器仓库的 `local-data/` 下，再执行单卡训练命令。

示例训练 1,048,576 tokens，分 256 个优化步、4 次验证。正式扫描时按最大单次训练预算准备数据，所有配置指向同一目录。准备程序为下一个 token 的标签额外保存一个 token，已有目录会受到覆盖保护。它按固定种子选择源分片，先用完整文档划分验证集，再写训练集，各文档追加 EOS。本地训练按文件顺序读取相同前缀，跨实验固定验证集和数据顺序。该子集与课程服务器的大规模打乱语料有不同的样本顺序和验证样本。

已有本地 DCLM parquet 和相同的 tokenizer 时，可以离线准备：

```bash
.venv-a800/bin/python -m cs336_scaling.local.prepare --output local-data/offline \
    --train-tokens 1048576 --tokenizer-json /path/to/tokenizer.json --parquet /path/to/shards/*.parquet
```

也可以直接提供一个含 `train.npy`、`validation.npy` 的目录。两者均为一维整数 token ID 数组，ID 范围须符合配置的词表。训练文件至少含 `total_train_tokens + 1` 个 ID，独立验证文件至少含 262,145 个。数据准备程序会另存文件内容的 SHA-256、源分片和 tokenizer 信息到 `manifest.json`。

### 四卡并行和结果口径

复制 `examples/a800.json` 来定义各组配置。训练 token 数应能被 `512 × train_batch_size × n_evals` 整除。下面的命令接收任意数量的配置文件，每张可见卡同时只运行一个配置，空闲后取下一组。将最后一个参数替换成自己的配置文件列表或 glob。

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 .venv-a800/bin/python -m cs336_scaling.local.sweep --data local-data/dclm path/to/configs/*.json
```

每次运行在 `local-runs/` 中生成独立目录，重复运行同一个配置也会保留各次记录：

| 文件 | 用途 |
|---|---|
| `training_config.json`、`metadata.json` | 实际训练配置、参数量、数据来源、设备和编译时间 |
| `metrics.jsonl` | 每次验证时的累计 token 数、优化步、训练损失、验证损失和已用时间 |
| `result.json` | 完成后的最终验证损失、损失曲线、吞吐和 GPU-hours |
| `failure.json` | 捕获异常时的类型与原因；中途被强制终止的目录可能只有部分记录 |

`training_seconds` 从编译和首批加载结束开始，包含后续取数、训练及验证；单卡的 `gpu_hours` 为该时长除以 3600。各次运行的 GPU-hours 可相加。编译时间单列，安装、数据准备和排队耗时另计。超时在每个验证区间结束时检查。若单次编译或运行显存不足，先缩小 batch；若区间数据过大，增加 `n_evals` 并重新检查整除条件。

## For students

Install uv

```sh
uv sync
```

Set `A3_API_KEY` to your 8-digit student ID:

```sh
export A3_API_KEY=06123456
```

The hosted training API is available at:

```text
http://hyperturing.stanford.edu:8000
```

Click here for the [docs](http://hyperturing.stanford.edu:8000/docs) and [dashboard](http://hyperturing.stanford.edu:8000/dashboard).

See [`./examples/client_example.ipynb`](./examples/client_example.ipynb) for an
example of submitting and inspecting training runs.

## Self-hosting the course API on Modal

Install dependencies:

```sh
uv sync --extra server
```

To download tokenized data:

```sh
uv run modal run scripts/1_download_tokenized_data.py
```

For training directly on a private Ubuntu GPU server, use the A800 instructions above.

To run the API and dispatcher, set:

```sh
DATABASE_URL_PROD="postgresql://..."
DATABASE_URL_DEV="postgresql://..."
INTERNAL_API_KEY="SOMEKEY"
```

Then run:

```sh
DB_ENV=prod uv run fastapi run &
DB_ENV=prod uv run dispatcher &
```
