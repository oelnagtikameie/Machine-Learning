# 实验代码运行说明

## 快速测试

当前机器已检测到所需依赖。如果换到新环境，可先安装：

```powershell
pip install -r .\course_experiment\requirements_experiment.txt
```

在 `fashion-mnist-master` 目录下运行：

```powershell
python .\course_experiment\run_ood_experiment.py --train-limit 1000 --test-limit 300 --epochs 1
```

这会用小样本快速确认流程是否正常。

## 完整实验

```powershell
python .\course_experiment\run_ood_experiment.py --epochs 5
```

如果还想生成 t-SNE 可视化：

```powershell
python .\course_experiment\run_ood_experiment.py --epochs 5 --run-tsne
```

如果想把“随机颜色数据增强 CNN”也作为进一步探究一起跑：

```powershell
python .\course_experiment\run_ood_experiment.py --epochs 5 --include-color-aug
```

## 完整进一步探究实验

为了覆盖题目图片中列出的全部进一步探究方向，新增了综合脚本：

```powershell
python .\course_experiment\run_full_ood_study.py --epochs 5 --run-tsne
```

该脚本会一次性完成：

- 调整 SVM 参数 `alpha` 并对比性能
- 调整 CNN 学习率并对比性能
- 加入随机颜色数据增强，并与无增强 CNN 对比
- 使用多种指标评估：accuracy、macro precision、macro recall、macro F1、weighted F1
- 生成多种可视化：样例图、前景距离预处理示意图、混淆矩阵、各类别 F1、模型对比柱状图、CNN 训练曲线
- 使用 t-SNE 可视化训练集和测试集在 `raw_rgb` 与 `foreground_distance` 特征下的分布
- 自动生成 `report_result_summary.md`，可直接辅助写实验结论

如果只是想快速确认综合脚本能否跑通：

```powershell
python .\course_experiment\run_full_ood_study.py --train-limit 1000 --test-limit 300 --epochs 1 --svm-iter 200 --run-tsne --tsne-samples 300 --device cpu
```

## 输出位置

结果默认保存在：

```text
course_experiment/outputs/运行时间/
```

综合进一步探究脚本的结果默认保存在：

```text
course_experiment/outputs_full/运行时间/
```

主要文件包括：

- `metrics.csv`：各模型训练集和测试集准确率汇总
- `metrics.json`：更完整的指标结果
- `sample_images.png`：训练集黑白图像和测试集彩色图像示例
- `confusion_*.png`：混淆矩阵
- `classification_report_*.txt`：每个类别的 precision、recall、F1
- `history_*.csv`：CNN 每轮训练记录
- `cnn_training_curves.png`：CNN 训练曲线
- `tsne_split.png`、`tsne_label.png`：可选 t-SNE 可视化

综合脚本额外输出：

- `metrics_full.csv`：包含多指标的完整结果表
- `model_accuracy_comparison.png`：训练/测试准确率对比图
- `model_macro_f1_comparison.png`：测试集 Macro-F1 对比图
- `foreground_preprocess_examples.png`：前景距离预处理效果示意图
- `per_class_f1_*.png`：每个模型的逐类别 F1 图
- `top_confusions_*.csv`、`error_analysis_*.md`：错误分类统计和文字分析
- `tsne_split_raw_rgb.png`、`tsne_split_foreground_distance.png`：训练/测试特征分布可视化
- `report_result_summary.md`：自动生成的报告结果摘要
