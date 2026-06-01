# tune_svm_foreground_alpha_0p001 错误分析

下表列出数量最多的错误分类对，可在报告的错误分析部分引用。

- 真实类别 Pullover 被预测为 Coat：129 次，占该真实类别 12.90%。
- 真实类别 Shirt 被预测为 T-shirt/top：129 次，占该真实类别 12.90%。
- 真实类别 Coat 被预测为 Pullover：125 次，占该真实类别 12.50%。
- 真实类别 Shirt 被预测为 Pullover：118 次，占该真实类别 11.80%。
- 真实类别 Pullover 被预测为 Shirt：113 次，占该真实类别 11.30%。
- 真实类别 T-shirt/top 被预测为 Shirt：106 次，占该真实类别 10.60%。
- 真实类别 Coat 被预测为 Shirt：106 次，占该真实类别 10.60%。
- 真实类别 Shirt 被预测为 Coat：93 次，占该真实类别 9.30%。
- 真实类别 T-shirt/top 被预测为 Dress：78 次，占该真实类别 7.80%。
- 真实类别 Shirt 被预测为 Dress：77 次，占该真实类别 7.70%。

通常上衣类之间更容易混淆，例如 T-shirt/top、Pullover、Coat、Shirt，原因是轮廓和局部纹理相似。