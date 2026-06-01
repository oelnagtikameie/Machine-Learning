# svm_foreground_alpha_1e-4 错误分析

下表列出数量最多的错误分类对，可在报告的错误分析部分引用。

- 真实类别 Shirt 被预测为 T-shirt/top：132 次，占该真实类别 13.20%。
- 真实类别 Pullover 被预测为 Coat：130 次，占该真实类别 13.00%。
- 真实类别 T-shirt/top 被预测为 Shirt：126 次，占该真实类别 12.60%。
- 真实类别 Coat 被预测为 Pullover：122 次，占该真实类别 12.20%。
- 真实类别 Pullover 被预测为 Shirt：115 次，占该真实类别 11.50%。
- 真实类别 Shirt 被预测为 Pullover：114 次，占该真实类别 11.40%。
- 真实类别 Coat 被预测为 Shirt：101 次，占该真实类别 10.10%。
- 真实类别 Shirt 被预测为 Coat：92 次，占该真实类别 9.20%。
- 真实类别 T-shirt/top 被预测为 Dress：76 次，占该真实类别 7.60%。
- 真实类别 Shirt 被预测为 Dress：74 次，占该真实类别 7.40%。

通常上衣类之间更容易混淆，例如 T-shirt/top、Pullover、Coat、Shirt，原因是轮廓和局部纹理相似。