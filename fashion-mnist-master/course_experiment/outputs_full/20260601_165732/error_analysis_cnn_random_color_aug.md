# cnn_random_color_aug 错误分析

下表列出数量最多的错误分类对，可在报告的错误分析部分引用。

- 真实类别 T-shirt/top 被预测为 Shirt：272 次，占该真实类别 27.20%。
- 真实类别 Pullover 被预测为 Shirt：236 次，占该真实类别 23.60%。
- 真实类别 Coat 被预测为 Shirt：139 次，占该真实类别 13.90%。
- 真实类别 Pullover 被预测为 Coat：93 次，占该真实类别 9.30%。
- 真实类别 Dress 被预测为 Shirt：84 次，占该真实类别 8.40%。
- 真实类别 Shirt 被预测为 Coat：70 次，占该真实类别 7.00%。
- 真实类别 Shirt 被预测为 T-shirt/top：61 次，占该真实类别 6.10%。
- 真实类别 Sneaker 被预测为 Ankle boot：49 次，占该真实类别 4.90%。
- 真实类别 Dress 被预测为 Coat：44 次，占该真实类别 4.40%。
- 真实类别 T-shirt/top 被预测为 Dress：32 次，占该真实类别 3.20%。

通常上衣类之间更容易混淆，例如 T-shirt/top、Pullover、Coat、Shirt，原因是轮廓和局部纹理相似。