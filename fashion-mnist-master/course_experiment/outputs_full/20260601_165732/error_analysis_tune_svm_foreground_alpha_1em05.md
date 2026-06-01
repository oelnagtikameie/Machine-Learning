# tune_svm_foreground_alpha_1em05 错误分析

下表列出数量最多的错误分类对，可在报告的错误分析部分引用。

- 真实类别 T-shirt/top 被预测为 Shirt：169 次，占该真实类别 16.90%。
- 真实类别 Coat 被预测为 Pullover：156 次，占该真实类别 15.60%。
- 真实类别 Shirt 被预测为 T-shirt/top：130 次，占该真实类别 13.00%。
- 真实类别 Shirt 被预测为 Pullover：127 次，占该真实类别 12.70%。
- 真实类别 Shirt 被预测为 Coat：115 次，占该真实类别 11.50%。
- 真实类别 Pullover 被预测为 Coat：111 次，占该真实类别 11.10%。
- 真实类别 Pullover 被预测为 Shirt：109 次，占该真实类别 10.90%。
- 真实类别 Coat 被预测为 Shirt：105 次，占该真实类别 10.50%。
- 真实类别 Bag 被预测为 Shirt：64 次，占该真实类别 6.40%。
- 真实类别 T-shirt/top 被预测为 Dress：63 次，占该真实类别 6.30%。

通常上衣类之间更容易混淆，例如 T-shirt/top、Pullover、Coat、Shirt，原因是轮廓和局部纹理相似。