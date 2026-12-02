# 分层类别检测（物种 + 抽象类）

本仓库在官方 ECDet 上增加了分层检测：每个检测框同时输出一个抽象类别（当前为 鸟 / 兽 / 人）和一个具体物种。这不是多标签检测——一个框仍然只对应一组标签，只是标签有两层。

未配置 `num_coarse_classes` 或 `hierarchy_file` 时，行为与官方单标签 ECDet 完全一致。

## 设计要点

- 物种头仍是主分类头，用于 query 选择和匈牙利匹配中的主分类代价。人既是抽象类，也是物种头中的一个叶子类别，不会从物种头中去掉。
- 在同一组 query 和同一套框上增加抽象分类头（编码器、解码器各一层，不加 LQE）。抽象层是 3 类：鸟、兽、人，不再使用原来的 35 个科。
- 两层分类都使用 MAL 损失；另外有一项可选的一致性损失，约束物种概率映射到所属抽象类后与抽象头一致。
- 匹配仍是 1 对 1，分类代价会加上抽象类代价。
- 抽象类标签在数据增强（Mosaic / MixUp 等）之后，由物种标签和层级映射推导，避免额外字段错位。
- 推理时每个 query 只输出一个检测，带有物种标签/分数和抽象类标签/分数。排序使用 `max(物种分数, 抽象类分数)`，因此即使物种分低，抽象类分高的框也会保留。
- **叶子抽象类**写在层级文件的 `leaf_classes` 里，不是写死在代码里。当前叶子是 `人`：推理只显示「人 分数」，不再出物种行。鸟、兽仍显示「抽象类 分数 / 物种 分数」。以后若要把鸟也改成叶子，只需改映射里的 `leaf_classes`、重新生成 `wildlife_hierarchy.json` 并重新训练（见下文）。
- 验证时分别计算物种 mAP 和抽象类 mAP。

## 层级映射

内置文件：

- `ecdetseg/configs/dataset/wildlife_family_map.json`：179 种到 35 个科的参考映射，只用于生成分组，不再作为模型的抽象层。
- `ecdetseg/configs/dataset/wildlife_group_map.json`：物种 → 鸟 / 兽 / 人，并带有 `leaf_classes`（当前为 `["人"]`）。
- `ecdetseg/configs/dataset/wildlife_hierarchy.json`：由上面的分组图生成的训练用层级文件。bundled 版本没有与你的数据集对齐的 `category_id`，不能直接拿来训练。

分组规则（按科归类）：

- 鸟：噪鹛科、河乌科、鸦科、鸱鸮科（参考映射里共 4 种：大噪鹛、褐河乌、大嘴乌鸦、短耳鸮）。说明：有的草稿里曾写成「鸿鸯科」，参考映射中不存在该科，第四个鸟科是鸱鸮科。
- 兽：其余 175 种。
- 人：额外增加的叶子物种，映射为抽象类「人」。

因此配置为 `num_classes: 180`（179 种 + 人）、`num_coarse_classes: 3`。

若要从 35 科参考映射重新生成分组图：

```bash
cd ecdetseg
python tools/prepare_family_hierarchy.py \
  --from-family-map configs/dataset/wildlife_family_map.json \
  --output configs/dataset/wildlife_group_map.json
```

该脚本默认写入 `leaf_classes: ["人"]`，并拒绝覆盖已有文件。

## 准备数据并生成层级文件

数据仍用 COCO 检测格式：训练集、验证集各自一个图片目录和一份标注 json。类别是各个物种外加一个名为「人」的类别，不必给人再标细类。物种名必须能对上 `wildlife_group_map.json`。

**开始训练前，请用你自己的训练集标注重新生成 `wildlife_hierarchy.json`**，这样 `category_id` 才能和数据集对齐。加入「人」之后尤其必须重做这一步：

```bash
cd ecdetseg
# 脚本默认不覆盖已有文件，请先改名或删掉旧的 wildlife_hierarchy.json
python tools/prepare_family_hierarchy.py \
  --group-map configs/dataset/wildlife_group_map.json \
  --annotations /data/yourdataset/train/train.json \
  --output configs/dataset/wildlife_hierarchy.json
```

也可以先从标注生成待填写模板：

```bash
python tools/prepare_family_hierarchy.py --annotations train.json --template --output group_map.json
```

生成后核对 `wildlife.yml` 和 `ecdet_s_hierarchical.yml` 里的 `num_classes`、`num_coarse_classes` 是否和实际物种数（含人）、抽象类数一致。

## 以后把「鸟」也改成叶子

叶子列表是数据驱动的，改映射即可，不必改推理代码：

1. 编辑 `wildlife_group_map.json`，把 `leaf_classes` 改成 `["人", "鸟"]`（或在生成层级时加 `--leaf-classes 人,鸟`）。
2. 如果同时把所有鸟种在标注里合并成一个名为「鸟」的类别（物种头不再区分鸟的种类），请相应修改标注和分组图，并把 `num_classes` 改成合并后的类别数。
3. 用你的训练集标注重新生成 `wildlife_hierarchy.json`。
4. 重新训练。只改 `leaf_classes`、不改类别数时，旧权重的头维度仍然能对上，但抽象类为「鸟」时的监督与展示策略已经变了，建议重训。

推理会按新的 `leaf_classes` 显示：抽象类是叶子时只输出该抽象类，否则仍是「抽象类 / 物种」。

`wildlife.yml` 里的 `leaf_classes` 如存在，会覆盖层级文件中的列表，一般保持两者一致即可。

## 配置与训练

1. 编辑 `ecdetseg/configs/dataset/wildlife.yml`，填入训练集和验证集的图片目录、标注路径。
2. 确认 `num_classes`（默认 180）和 `num_coarse_classes`（默认 3）与层级文件一致。
3. 在 `ecdetseg/` 下训练：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 train.py -c configs/ecdet/ecdet_s_hierarchical.yml --use-amp --seed=0
```

单卡：

```bash
python train.py -c configs/ecdet/ecdet_s_hierarchical.yml --use-amp --seed=0
```

只做评估：

```bash
python train.py -c configs/ecdet/ecdet_s_hierarchical.yml --test-only -r /path/to/model.pth
```

结果写到 `outputs/ecdet_s_hierarchical`。骨干权重 `ecvits/ecvitt.pth` 首次运行会自动下载。若要从官方 COCO 预训练权重微调，物种头维度已从 80 改为 180，抽象头是新增的，因此分类头权重无法直接加载；更稳妥的做法是只加载骨干，从头训练检测头。

## 推理

```bash
cd ecdetseg
python tools/inference/torch_inf.py \
  -c configs/ecdet/ecdet_s_hierarchical.yml \
  -r /path/to/model.pth \
  -i path/to/image.jpg
```

可视化：叶子抽象类（当前为「人」）显示为 `人 分数`；鸟、兽显示为 `抽象类 分数 / 物种 分数`。只要抽象类分数或物种分数高于阈值，该框就会保留。

## 导出与边缘推理

训练完成后，把分层权重导出为 ONNX（opset 18），再在 NVIDIA 边缘设备上转为 TensorRT FP16。导出脚本会按 deploy 模式的实际输出命名：`labels, boxes, scores, family_labels, family_scores`（分割模型还会多一个 `masks`）。官方单标签模型仍只导出 `labels, boxes, scores`（或加上 `masks`），行为与原来一致。

在 `ecdetseg/` 下执行（`--simplify` 需要安装 `onnxsim`）：

```bash
cd ecdetseg
python tools/deployment/export_onnx.py \
  -c configs/ecdet/ecdet_s_hierarchical.yml \
  -r /path/to/model.pth \
  --check --simplify

python tools/inference/onnx_inf.py \
  -o /path/to/model.onnx \
  -c configs/ecdet/ecdet_s_hierarchical.yml \
  -i path/to/image_or_video.mp4 \
  --device cuda --thresh 0.4
```

ONNX 推理请传入导出时用的同一份配置，以便加载物种名、抽象类名和 `leaf_classes`。展示规则与 `torch_inf.py` 相同：叶子抽象类（当前为「人」）只显示「人 分数」，鸟、兽显示「抽象类 分数 / 物种 分数」。图像、目录和视频的用法与官方脚本一致。

转到 TensorRT（Jetson 等 NVIDIA 边缘设备推荐 FP16）：

```bash
trtexec --onnx=/path/to/model.onnx --saveEngine=/path/to/model.engine --fp16
```

测速仍可用 `python tools/benchmark/trt_benchmark.py`（按 engine 中的输出名读取，兼容 3/4/5/6 路输出）。

Intel Geti / OpenVINO 仍是官方原版流程，不会自动带上分层双头；如需该路径需要另行适配。

## 主要改动文件

- `ecdetseg/engine/edgecrafter/hierarchy.py`：层级映射与 `leaf_classes`
- `ecdetseg/engine/edgecrafter/decoder.py`：抽象分类头
- `ecdetseg/engine/edgecrafter/criterion.py`：抽象类 MAL 与一致性损失
- `ecdetseg/engine/edgecrafter/matcher.py`：抽象类匹配代价
- `ecdetseg/engine/edgecrafter/postprocessor.py`：双标签输出（展示策略见推理脚本）
- `ecdetseg/engine/data/dataset/coco_dataset.py`：把标注映射到连续物种 id
- `ecdetseg/engine/data/dataset/hierarchy_eval.py`：物种 / 抽象类分别计算 mAP
- `ecdetseg/tools/prepare_family_hierarchy.py`：从科映射生成分组图，或从标注生成层级文件
- `ecdetseg/configs/ecdet/ecdet_s_hierarchical.yml`：分层训练配置
- `ecdetseg/tools/deployment/export_onnx.py`：按 deploy 输出命名，分层模型导出抽象类头
- `ecdetseg/tools/inference/onnx_inf.py`：ONNX 推理解析双头，并按 `leaf_classes` 展示
- `ecdetseg/tools/inference/torch_inf.py`：PyTorch 推理与可视化
