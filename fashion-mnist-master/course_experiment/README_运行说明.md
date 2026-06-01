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

## 输出位置

结果默认保存在：

```text
course_experiment/outputs/运行时间/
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
