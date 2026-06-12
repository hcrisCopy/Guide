# GuidedDecoding PyTorch 推理交接

本目录是对作者项目 `GuidedDecoding` 的交接整理版，用于纯 PyTorch 单图推理并生成深度图。代码不依赖 ONNX、TensorRT 或 torch2trt，后续也可以直接复用 `model/` 继续改训练代码。

只需要上传本目录内容到 GitHub。作者权重是大文件，不上传 GitHub，由接手人按本文命令下载到代码目录的同级 `weights/` 目录。

## 1. 目录结构

运行脚本时请先进入本目录：

```bash
cd MyCode
```

推荐目录结构：

```text
project_root/
  MyCode/
    image.jpg
    infer_depth.py
    download_weights.py
    test_official_weights.py
    official_config.py
    README.md
    requirements.txt
    environment.yml
    model/
      DDRNet_23_slim.py
      GuideDepth.py
      loader.py
      modules.py
      __init__.py
    outputs/
  weights/
    *.pth
```

相对路径约定：

- 输入样例图默认是 `image.jpg`。
- 推理输出默认写到 `outputs/`。
- 权重默认从 `../weights/` 读取，即 `weights/` 与 `MyCode/` 同级。
- 如果 GitHub 仓库根目录直接就是这些文件，也仍按同样规则运行：在仓库目录中执行命令，权重下载到仓库目录的上一级 `weights/`。

## 2. 环境配置

推荐使用 conda：

```bash
conda create -n guideddecoding_torch python=3.10 -y
conda activate guideddecoding_torch
pip install -r requirements.txt
```

CPU 可跑通推理。若要使用 GPU，请根据本机 CUDA 版本安装对应 PyTorch，例如：

```bash
pip install numpy pillow matplotlib gdown
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

## 3. 作者提供的权重

作者 README 中提供下载链接的深度估计权重共 6 个。本工程只测试这 6 个有作者链接的权重；作者标记为 TODO 的 KITTI `GuideDepth-S` 权重没有下载链接，因此不写入测试矩阵。

| Dataset 参数 | Resolution 参数 | Model 参数 | 作者说明 | 默认文件名 | 作者 Google Drive |
| --- | --- | --- | --- | --- | --- |
| `nyu_reduced` | `half` | `GuideDepth` | NYU Depth V2 240x320 | `GuideDepth_nyu_reduced_half.pth` | <https://drive.google.com/file/d/16oC0YW2yRNO_Sn4on0KsumkrhHtydikI/view?usp=sharing> |
| `nyu_reduced` | `half` | `GuideDepth-S` | NYU Depth V2 240x320 | `GuideDepth-S_nyu_reduced_half.pth` | <https://drive.google.com/file/d/1ZA80WcgKJsOWaOeBuSn3oupzKHV4eonv/view?usp=sharing> |
| `nyu_reduced` | `full` | `GuideDepth` | NYU Depth V2 480x640 | `GuideDepth_nyu_reduced_full.pth` | <https://drive.google.com/file/d/1TNTUUve5LHEv6ERN6v9aX2eYw1-a-4bO/view?usp=sharing> |
| `nyu_reduced` | `full` | `GuideDepth-S` | NYU Depth V2 480x640 | `GuideDepth-S_nyu_reduced_full.pth` | <https://drive.google.com/file/d/1HhKSpshT4RZe-wG6nSB2zwC-ooBwuVo9/view?usp=sharing> |
| `kitti` | `half` | `GuideDepth` | KITTI 192x640 | `GuideDepth_kitti_half.pth` | <https://drive.google.com/file/d/1dqatUdck6nHPL0BOI5Xk9nKb_Ei954Hq/view?usp=sharing> |
| `kitti` | `full` | `GuideDepth` | KITTI 384x1280 | `GuideDepth_kitti_full.pth` | <https://drive.google.com/file/d/1rj629jYCjdGwXkW73-Lr868FPORFF2gR/view?usp=sharing> |

下载单个默认权重：

```bash
python download_weights.py --dataset nyu_reduced --resolution half --model GuideDepth
```

下载所有作者已提供的深度估计权重：

```bash
python download_weights.py --all
```

查看权重列表：

```bash
python download_weights.py --list
```

## 4. 单图推理

默认使用 `image.jpg`、`nyu_reduced half GuideDepth`：

```bash
python infer_depth.py
```

指定其他作者权重组合：

```bash
python infer_depth.py --image image.jpg --dataset kitti --resolution full --model GuideDepth
```

指定非默认权重路径：

```bash
python infer_depth.py --image image.jpg --weights ../weights/GuideDepth_nyu_reduced_half.pth
```

输出文件：

```text
outputs/image_depth_color.png      # viridis 彩色深度可视化
outputs/image_depth_16bit_mm.png   # 16-bit PNG，单位毫米
outputs/image_depth_m.npy          # float32 深度数组，单位米
outputs/image_input.png            # 输入图备份
outputs/image_metadata.json        # 权重、尺寸、深度范围等元数据
```

## 5. 全作者权重测试

下载全部 6 个作者权重后运行：

```bash
python test_official_weights.py
```

如果还没有下载权重，可让测试脚本自动下载缺失项：

```bash
python test_official_weights.py --download-missing
```

测试会对每个作者权重执行：加载 checkpoint、按官方分辨率 resize 输入、前向、inverse-depth 还原米制深度、保存输出。汇总写到：

```text
outputs/official_weight_tests/official_weight_test_summary.json
outputs/official_weight_tests/official_weight_test_summary.csv
```

本机已完成测试，结果均通过：

| Dataset | Resolution | Model | 模型输入尺寸 | 输出深度尺寸 |
| --- | --- | --- | --- | --- |
| `nyu_reduced` | `half` | `GuideDepth` | `[240, 320]` | `[480, 640]` |
| `nyu_reduced` | `half` | `GuideDepth-S` | `[240, 320]` | `[480, 640]` |
| `nyu_reduced` | `full` | `GuideDepth` | `[480, 640]` | `[480, 640]` |
| `nyu_reduced` | `full` | `GuideDepth-S` | `[480, 640]` | `[480, 640]` |
| `kitti` | `half` | `GuideDepth` | `[192, 640]` | `[384, 1280]` |
| `kitti` | `full` | `GuideDepth` | `[384, 1280]` | `[384, 1280]` |

## 6. 与作者推理逻辑的一致性

本工程的模型相关参数集中在 `official_config.py`，来自作者代码和 README：

- `nyu_reduced` 最大深度：`10.0`
- `kitti` 最大深度：`80.0`
- NYU half 输入：`240x320`
- NYU full 输入：`480x640`
- KITTI half 输入：`192x640`
- KITTI full 输入：`384x1280`

推理步骤严格对应作者代码：

1. RGB 图片转 `float32`，范围 `[0, 1]`，不做 ImageNet mean/std normalize。
2. 输入 resize 到作者对应的模型分辨率。
3. `inv_depth = model(image)`。
4. 按作者 `inverse_depth_norm` 还原：

```python
depth = max_depth / inv_depth
depth = torch.clamp(depth, max_depth / 100.0, max_depth)
```

5. 按作者 `inference.py` 的 half 评测逻辑：`resolution == "half"` 时，将预测深度上采样到该数据集的 `full` 分辨率；`full` 不再上采样。

单图脚本没有做 ONNX/TensorRT 转换，没有做额外 flip/test-time augmentation，也没有修改模型 forward。

## 7. 模型代码覆盖和改动说明

`model/` 保留作者的两个模型版本：

- `GuideDepth`
- `GuideDepth-S`

共享作者模块：

- `DDRNet_23_slim.py`
- `GuideDepth.py`
- `modules.py`
- `loader.py`

没有改动模型层结构、decoder 通道、guided upsampling block、DDRNet forward 或 depth normalization 公式。

工程适配只有两点：

- `loader.py` 支持直接加载完整深度估计 checkpoint，也兼容常见训练 checkpoint 字段如 `model`、`state_dict`。
- `DDRNet_23_slim.py` 中可选 ImageNet backbone 权重路径改为相对路径 `model/weights/DDRNet23s_imagenet.pth`，便于后续训练初始化；完整深度权重推理不依赖这个 backbone 文件。

## 8. 后续训练改造入口

训练代码可以复用：

- `model.loader.model_builder(model_name)` 创建 `GuideDepth` 或 `GuideDepth-S`。
- `model.loader.load_model(model_name, weights_path)` 加载完整 checkpoint。
- 训练 target 仍按作者逻辑使用 inverse depth：`maxDepth / depth`。
- 验证和可视化时再用第 6 节的 `inverse_depth_norm` 还原米制深度。

作者还提供了 DDRNet-23-slim ImageNet backbone 初始化权重链接，用于训练初始化，不是单图推理所需的完整深度估计权重：

<https://drive.google.com/file/d/1mg5tMX7TJ9ZVcAiGSB4PEihPtrJyalB4/view>

需要时可下载到 `model/weights/`：

```bash
python download_weights.py --backbone --output-dir model/weights
```
