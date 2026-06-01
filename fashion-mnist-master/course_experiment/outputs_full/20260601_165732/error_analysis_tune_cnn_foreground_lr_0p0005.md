# tune_cnn_foreground_lr_0p0005 错误分析

下表列出数量最多的错误分类对，可在报告的错误分析部分引用。

- 真实类别 Shirt 被预测为 T-shirt/top：121 次，占该真实类别 12.10%。
- 真实类别 Shirt 被预测为 Coat：81 次，占该真实类别 8.10%。
- 真实类别 T-shirt/top 被预测为 Shirt：68 次，占该真实类别 6.80%。
- 真实类别 Shirt 被预测为 Pullover：68 次，占该真实类别 6.80%。
- 真实类别 Coat 被预测为 Pullover：64 次，占该真实类别 6.40%。
- 真实类别 Pullover 被预测为 Coat：50 次，占该真实类别 5.00%。
- 真实类别 Pullover 被预测为 Shirt：47 次，占该真实类别 4.70%。
- 真实类别 Ankle boot 被预测为 Sneaker：46 次，占该真实类别 4.60%。
- 真实类别 Coat 被预测为 Shirt：41 次，占该真实类别 4.10%。
- 真实类别 Shirt 被预测为 Dress：38 次，占该真实类别 3.80%。

通常上衣类之间更容易混淆，例如 T-shirt/top、Pullover、Coat、Shirt，原因是轮廓和局部纹理相似。