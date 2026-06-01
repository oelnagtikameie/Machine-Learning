# cnn_foreground_lr_default 错误分析

下表列出数量最多的错误分类对，可在报告的错误分析部分引用。

- 真实类别 T-shirt/top 被预测为 Shirt：103 次，占该真实类别 10.30%。
- 真实类别 Shirt 被预测为 T-shirt/top：99 次，占该真实类别 9.90%。
- 真实类别 Pullover 被预测为 Coat：93 次，占该真实类别 9.30%。
- 真实类别 Shirt 被预测为 Coat：81 次，占该真实类别 8.10%。
- 真实类别 Pullover 被预测为 Shirt：61 次，占该真实类别 6.10%。
- 真实类别 Shirt 被预测为 Pullover：56 次，占该真实类别 5.60%。
- 真实类别 Ankle boot 被预测为 Sneaker：48 次，占该真实类别 4.80%。
- 真实类别 Coat 被预测为 Shirt：40 次，占该真实类别 4.00%。
- 真实类别 Dress 被预测为 Coat：37 次，占该真实类别 3.70%。
- 真实类别 Shirt 被预测为 Dress：31 次，占该真实类别 3.10%。

通常上衣类之间更容易混淆，例如 T-shirt/top、Pullover、Coat、Shirt，原因是轮廓和局部纹理相似。