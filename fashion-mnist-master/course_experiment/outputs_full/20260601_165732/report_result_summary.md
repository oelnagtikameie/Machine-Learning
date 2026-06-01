# 实验结果自动汇总

## 模型总体表现

| 模型 | 分组 | 训练准确率 | 测试准确率 | 测试 Macro-F1 |
|---|---|---:|---:|---:|
| tune_cnn_foreground_lr_0p0005 | parameter_tuning | 0.9330 | 0.9106 | 0.9096 |
| cnn_foreground_lr_default | preprocessing | 0.9330 | 0.9095 | 0.9093 |
| cnn_random_color_aug | data_augmentation | 0.8752 | 0.8577 | 0.8616 |
| tune_svm_foreground_alpha_0p001 | parameter_tuning | 0.8425 | 0.8275 | 0.8268 |
| svm_foreground_alpha_1e-4 | preprocessing | 0.8501 | 0.8268 | 0.8266 |
| tune_svm_foreground_alpha_1em05 | parameter_tuning | 0.8448 | 0.8126 | 0.8157 |
| cnn_bw_baseline | baseline | 0.9303 | 0.1538 | 0.1108 |
| svm_raw_rgb_alpha_1e-4 | baseline | 0.8441 | 0.0983 | 0.0351 |

## 可写入报告的结论提示

- 当前实验中测试准确率最高的模型是 `tune_cnn_foreground_lr_0p0005`，测试准确率为 0.9106，测试 Macro-F1 为 0.9096。
- 若 `raw_rgb` 模型训练准确率高但测试准确率低，说明颜色分布偏移会造成明显泛化下降。
- 若 `foreground_distance` 模型测试性能更好，说明颜色无关预处理能削弱背景/前景随机颜色干扰，使模型更关注服饰形状。
- 若随机颜色增强 CNN 优于黑白 CNN，说明让训练分布覆盖测试颜色变化有助于分布外泛化。
- 混淆矩阵和错误分析文件可用于说明 Shirt、T-shirt/top、Pullover、Coat 等形状相近类别的错误来源。