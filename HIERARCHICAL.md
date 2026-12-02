# 分层类别检测（物种 + 科）

本仓库在官方 ECDet 上增加了分层检测：每个检测框同时输出一个抽象类别（科 / family）和一个具体物种（species）。这不是多标签检测——一个框仍然只对应一组标签，只是标签有两层。

未配置 `num_coarse_classes` 或 `hierarchy_file` 时，行为与官方单标签 ECDet 完全一致。

## 设计要点

- 物种头仍是主分类头，用于 query 选择和匈牙利匹配中的主分类代价。
- 在同一组 query 和同一套框上增加科级分类头（编码器、解码器各一层，不加 LQE）。
- 两层分类都使用 MAL 损失；另外有一项可选的一致性损失，约束物种概率映射到所属科后与科级头一致。
- 匹配仍是 1 对 1，分类代价会加上科级代价。
- 科级标签在数据增强（Mosaic / MixUp 等）之后，由物种标签和层级映射推导，避免额外字段错位。
- 推理时每个 query 只输出一个检测，带有物种标签/分数和科标签/分数。排序使用 `max(物种分数, 科分数)`，因此即使物种分低，科分高的框也会保留。
- 验证时分别计算物种 mAP 和科 mAP。

## 准备层级文件

已内置一份 179 种野生动物到 35 个科的映射：

- `ecdetseg/configs/dataset/wildlife_family_map.json`
- `ecdetseg/configs/dataset/wildlife_hierarchy.json`（由上面的映射生成）

**开始训练前，请用你自己的 COCO 标注重新生成 `wildlife_hierarchy.json`**，这样 `category_id` 才能和数据集对齐：

```bash
cd ecdetseg
python tools/prepare_family_hierarchy.py \
  --family-map configs/dataset/wildlife_family_map.json \
  --annotations /data/yourdataset/train/train.json \
  --output configs/dataset/wildlife_hierarchy.json
```

如果输出文件已存在，脚本会拒绝覆盖。请先改名或删掉再运行。

也可以先从标注生成待填写模板：

```bash
python tools/prepare_family_hierarchy.py --annotations train.json --template --output family_map.json
```

## 配置与训练

1. 编辑 `ecdetseg/configs/dataset/wildlife.yml`，填入训练集和验证集的图片目录、标注路径。
2. 确认 `num_classes`（物种数，默认 179）和 `num_coarse_classes`（科数，默认 35）与层级文件一致。
3. 在 `ecdetseg/` 下训练：

```bash
train.py -c configs/ecdet/ecdet_s_hierarchical.yml --use-amp --seed=0
```

只做评估：

```bash
train.py -c configs/ecdet/ecdet_s_hierarchical.yml --test-only -r /path/to/model.pth
```

若要从官方 COCO 预训练权重微调，物种头维度已从 80 改为 179，科级头是新增的，因此分类头权重无法直接加载，主干和其余检测部分仍可按官方方式用 `-t` 迁移，缺少的键会被跳过（视训练脚本的 `strict` 设置而定）。更稳妥的做法是只加载骨干 `ecvits/ecvitt.pth`，从头训练检测头。

## 推理

```bash
cd ecdetseg
python tools/inference/torch_inf.py \
  -c configs/ecdet/ecdet_s_hierarchical.yml \
  -r /path/to/model.pth \
  -i path/to/image.jpg
```

可视化标签格式为：`科名 科分数 / 物种名 物种分数`。只要科分数或物种分数高于阈值，该框就会保留。

## 主要改动文件

- `ecdetseg/engine/edgecrafter/hierarchy.py`：层级映射
- `ecdetseg/engine/edgecrafter/decoder.py`：科级分类头
- `ecdetseg/engine/edgecrafter/criterion.py`：科级 MAL 与一致性损失
- `ecdetseg/engine/edgecrafter/matcher.py`：科级匹配代价
- `ecdetseg/engine/edgecrafter/postprocessor.py`：双标签输出
- `ecdetseg/engine/data/dataset/coco_dataset.py`：把标注映射到连续物种 id
- `ecdetseg/engine/data/dataset/hierarchy_eval.py`：物种 / 科分别计算 mAP
- `ecdetseg/configs/ecdet/ecdet_s_hierarchical.yml`：分层训练配置
