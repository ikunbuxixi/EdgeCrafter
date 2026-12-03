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
- **叶子抽象类**写在层级文件的 `leaf_classes` 里，不是写死在代码里。当前叶子是 `人`：推理只显示「人 分数」，不再出物种行。
- **回退物种**写在 `fallback_species`（也可写成 `unknown_species`）里，当前为 `其他`：该物种在分组图中映射到粗类「兽」，推理时只显示「兽 分数」，既不写「兽 / 其他」，也不出现「其他」二字。鸟和已知兽种仍显示「抽象类 分数 / 物种 分数」。
- 验证时分别计算物种 mAP 和抽象类 mAP。

## 层级映射

内置文件：

- `ecdetseg/configs/dataset/wildlife_family_map.json`：179 种到 35 个科的参考映射，只用于生成分组，不再作为模型的抽象层。
- `ecdetseg/configs/dataset/wildlife_group_map.json`：当前训练用分组图，59 个类别名 → 鸟 / 兽 / 人，并带有 `leaf_classes: ["人"]` 和 `fallback_species: ["其他"]`。`其他` 本身仍是物种头里的一类，但粗类是「兽」。
- `ecdetseg/configs/dataset/wildlife_hierarchy.json`：由上面的分组图生成的训练用层级文件。bundled 版本没有与你的数据集对齐的 `category_id`，不能直接拿来训练。

当前数据集（`wildlife_group_map.json`）的分组是：

- 鸟：20 个已知鸟种。
- 兽：37 个已知兽种，外加物种「其他」（粗类仍为「兽」）。
- 人：叶子物种，映射为抽象类「人」。

因此配置为 `num_classes: 59`、`num_coarse_classes: 3`。粗类顺序必须是 鸟、兽、人；不要把「其他」写成第四个粗类。

若曾用旧映射生成过 4 类粗头（鸟 / 兽 / 人 / 其他）的 `wildlife_hierarchy.json`，必须用更新后的分组图和 `--coarse-order 鸟,兽,人` 重新生成后再训练。旧的 4 路粗类头与现在的推理策略不匹配。

原先 179 种到 35 科的参考映射仍可用于生成一份 鸟/兽/人 分组图（见下方命令），但那不是当前 59 类训练配置。

若要从 35 科参考映射重新生成分组图：

```bash
cd ecdetseg
python tools/prepare_family_hierarchy.py \
  --from-family-map configs/dataset/wildlife_family_map.json \
  --output configs/dataset/wildlife_group_map.json
```

该脚本默认写入 `leaf_classes: ["人"]`，并拒绝覆盖已有文件。

## 准备数据并生成层级文件

数据仍用 COCO 检测格式：训练集、验证集各自一个图片目录和一份标注 json。类别是各个物种，外加名为「人」和「其他」的类别；「其他」不必再标细类，训练时粗类监督为「兽」。物种名必须能对上 `wildlife_group_map.json`。

**开始训练前，请用你自己的训练集标注重新生成 `wildlife_hierarchy.json`**，这样 `category_id` 才能和数据集对齐。加入「人」「其他」，或把「其他」从粗类改成回退物种之后，尤其必须重做这一步：

```bash
cd ecdetseg
# 脚本默认不覆盖已有文件，请先改名或删掉旧的 wildlife_hierarchy.json
python tools/prepare_family_hierarchy.py \
  --group-map configs/dataset/wildlife_group_map.json \
  --annotations /data/yourdataset/train/train.json \
  --coarse-order 鸟,兽,人 \
  --output configs/dataset/wildlife_hierarchy.json
```

也可以先从标注生成待填写模板：

```bash
python tools/prepare_family_hierarchy.py --annotations train.json --template --output group_map.json
```

生成后核对 `wildlife.yml`、`ecdet_s_hierarchical.yml` 和 `ecdet_x_hierarchical.yml` 里的 `num_classes`、`num_coarse_classes` 是否和实际物种数（含人和「其他」）、抽象类数（3）一致。

## 以后把「鸟」也改成叶子

叶子列表是数据驱动的，改映射即可，不必改推理代码：

1. 编辑 `wildlife_group_map.json`，把 `leaf_classes` 改成 `["人", "鸟"]`（或在生成层级时加 `--leaf-classes 人,鸟`）。
2. 如果同时把所有鸟种在标注里合并成一个名为「鸟」的类别（物种头不再区分鸟的种类），请相应修改标注和分组图，并把 `num_classes` 改成合并后的类别数。
3. 用你的训练集标注重新生成 `wildlife_hierarchy.json`。
4. 重新训练。只改 `leaf_classes`、不改类别数时，旧权重的头维度仍然能对上，但抽象类为「鸟」时的监督与展示策略已经变了，建议重训。

推理会按新的 `leaf_classes` 和 `fallback_species` 显示：抽象类是叶子时只输出该抽象类；物种在回退列表中时只输出其粗类；否则仍是「抽象类 / 物种」。

`wildlife.yml` 里的 `leaf_classes` 和 `fallback_species` 如存在，会覆盖层级文件中的列表，一般保持两者一致即可。

## 配置与训练

1. 编辑 `ecdetseg/configs/dataset/wildlife.yml`，填入训练集和验证集的图片目录、标注路径。
2. 确认 `num_classes`（当前 59）和 `num_coarse_classes`（3）与层级文件一致。
3. 在 `ecdetseg/` 下训练。ECDet-X 分层配置为 `configs/ecdet/ecdet_x_hierarchical.yml`，S 型号则用 `ecdet_s_hierarchical.yml`：

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --standalone --nproc_per_node=4 train.py -c configs/ecdet/ecdet_x_hierarchical.yml --use-amp --seed=0
```

单卡：

```bash
python train.py -c configs/ecdet/ecdet_x_hierarchical.yml --use-amp --seed=0
```

只做评估：

```bash
python train.py -c configs/ecdet/ecdet_x_hierarchical.yml --test-only -r /path/to/model.pth
```

结果写到 `outputs/ecdet_x_hierarchical`（S 型号为 `outputs/ecdet_s_hierarchical`）。骨干权重首次运行会自动下载（X 为 `ecvits/ecvitsplus.pth`，S 为 `ecvits/ecvitt.pth`）。若要从官方 COCO 预训练权重微调，物种头维度已从 80 改为 59，抽象头是新增的，因此分类头权重无法直接加载；更稳妥的做法是只加载骨干，从头训练检测头。

## 推理

训练完成后，用同一份配置做可视化推理。批量处理文件夹时必须指定 `-o` 输出目录（不会覆盖输入目录；子目录结构会保留，文件名保持原样）：

```bash
cd ecdetseg
python tools/inference/torch_inf.py \
  -c configs/ecdet/ecdet_x_hierarchical.yml \
  -r /path/to/model.pth \
  -i /path/to/images \
  -o /path/to/vis_out \
  --device cuda:0 --thresh 0.4
```

单张图片或视频也可以用 `-o`（文件或目录）。若不指定 `-o`，仍会在源文件旁写出 `*_torch_inference` 副本。

可视化规则：

- 叶子抽象类（当前为「人」）显示为 `人 分数`
- 物种为 `fallback_species`（当前为「其他」）时，只显示粗类，例如 `兽 0.91`
- 其余鸟、兽显示为 `抽象类 分数 / 物种 分数`

只要抽象类分数或物种分数高于阈值，该框就会保留。

## 导出与边缘推理

训练完成后，把分层权重导出为 ONNX（opset 18），再在 NVIDIA 边缘设备上转为 TensorRT FP16。导出脚本会按 deploy 模式的实际输出命名：`labels, boxes, scores, family_labels, family_scores`（分割模型还会多一个 `masks`）。官方单标签模型仍只导出 `labels, boxes, scores`（或加上 `masks`），行为与原来一致。

在 `ecdetseg/` 下执行（`--simplify` 需要安装 `onnxsim`）：

```bash
cd ecdetseg
python tools/deployment/export_onnx.py \
  -c configs/ecdet/ecdet_x_hierarchical.yml \
  -r /path/to/model.pth \
  --check --simplify

python tools/inference/onnx_inf.py \
  -o /path/to/model.onnx \
  -c configs/ecdet/ecdet_x_hierarchical.yml \
  -i /path/to/images \
  --output /path/to/vis_out \
  --device cuda --thresh 0.4
```

ONNX 推理请传入导出时用的同一份配置，以便加载物种名、抽象类名、`leaf_classes` 和 `fallback_species`。展示规则与 `torch_inf.py` 相同。批量处理文件夹时请用 `--output` 指定可视化目录（`-o` 已用于 ONNX 模型路径）。单张图片或视频若不指定 `--output`，仍会在源文件旁写出 `*_onnx_inference` 副本。

转到 TensorRT（Jetson 等 NVIDIA 边缘设备推荐 FP16）：

```bash
trtexec --onnx=/path/to/model.onnx --saveEngine=/path/to/model.engine --fp16
```

测速仍可用 `python tools/benchmark/trt_benchmark.py`（按 engine 中的输出名读取，兼容 3/4/5/6 路输出）。

Intel Geti / OpenVINO 仍是官方原版流程，不会自动带上分层双头；如需该路径需要另行适配。

## 主要改动文件

- `ecdetseg/engine/edgecrafter/hierarchy.py`：层级映射、`leaf_classes` 与 `fallback_species`
- `ecdetseg/engine/edgecrafter/decoder.py`：抽象分类头
- `ecdetseg/engine/edgecrafter/criterion.py`：抽象类 MAL 与一致性损失
- `ecdetseg/engine/edgecrafter/matcher.py`：抽象类匹配代价
- `ecdetseg/engine/edgecrafter/postprocessor.py`：双标签输出（展示策略见推理脚本）
- `ecdetseg/engine/data/dataset/coco_dataset.py`：把标注映射到连续物种 id
- `ecdetseg/engine/data/dataset/hierarchy_eval.py`：物种 / 抽象类分别计算 mAP
- `ecdetseg/tools/prepare_family_hierarchy.py`：从科映射生成分组图，或从标注生成层级文件
- `ecdetseg/configs/ecdet/ecdet_s_hierarchical.yml`：ECDet-S 分层训练配置
- `ecdetseg/configs/ecdet/ecdet_x_hierarchical.yml`：ECDet-X 分层训练配置
- `ecdetseg/tools/deployment/export_onnx.py`：按 deploy 输出命名，分层模型导出抽象类头
- `ecdetseg/tools/inference/onnx_inf.py`：ONNX 推理解析双头，并按 `leaf_classes` / `fallback_species` 展示
- `ecdetseg/tools/inference/torch_inf.py`：PyTorch 推理与可视化（文件夹输入需 `-o`）
- `ecdetseg/tests/test_hierarchical_caption.py`：回退展示与输出路径的单元测试
