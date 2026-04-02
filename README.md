# llm_text_detection_tutorial

一个面向初学者的 NLP（自然语言处理，Natural Language Processing）教学项目。项目围绕 Kaggle 数据集 `prajwaldongre/llm-detect-ai-generated-vs-student-generated-text`，实现了一个轻量、纯 PyTorch 的文本二分类 baseline，并且已经在本地完成了真实下载、真实训练、真实验证与预测 demo。

这个项目的定位不是“追求最强分数”，而是“把一个入门 NLP 工程从数据到模型到预测完整做出来，并且让初学者看得懂”。

## 1. 项目目标

我们要解决的问题是：

给定一段英文文本，判断它更像：

- `student`：学生写的文本
- `ai`：AI 生成的文本

从监督学习（supervised learning）的角度，这就是一个二分类（binary classification）任务。

输入：

- 一段文本 `x`

输出：

- 一个类别标签 `y`
- 或者一个概率 \(P(y=1 \mid x)\)

本项目内部约定：

- `0 = student`
- `1 = ai`

也就是说，模型最终输出的是“这段文本是 AI 文本的概率”。

## 2. 为什么这个项目适合入门

很多初学者一上来就想直接微调大模型（large model fine-tuning），但这样常常会遇到几个问题：

- 代码太重，不知道每一步在干什么
- 训练太慢，调试成本太高
- 数据流不清楚，很难排错
- 模型虽然能跑，但对基础概念理解不扎实

所以这个项目故意采用了一个非常朴素但完整的 baseline：

`Embedding -> Mean Pooling -> Linear -> BCEWithLogitsLoss`

你可以把它理解成：

1. 先把文本变成 token 序列
2. 再把 token 序列变成数字 id
3. 再把 id 查成向量
4. 把所有 token 向量做平均
5. 用一个线性分类器做二分类

这个模型虽然简单，但已经完整覆盖了 NLP 工程中最重要的几个部分：

- 数据读取
- 文本预处理
- 建词表（vocabulary）
- 编码（encoding）
- Dataset / DataLoader
- 模型定义
- 损失函数
- 训练循环
- 指标计算
- 模型保存
- 推理预测

## 3. 数据集说明

### 3.1 Kaggle 数据集

数据集来源：

- `prajwaldongre/llm-detect-ai-generated-vs-student-generated-text`

### 3.2 实际下载后的文件

我已经使用 Kaggle CLI 真实下载并解压，原始文件位于：

- `data/raw/LLM.csv`
- `data/raw/dataset-metadata.json`
- `data/raw/llm-detect-ai-generated-vs-student-generated-text.zip`

### 3.3 真实列名

`LLM.csv` 只有两列：

- `Text`：文本内容
- `Label`：类别标签

这一点不是猜的，而是实际读取 CSV 后确认的。

### 3.4 实际数据统计

数据检查结果保存在：

- `outputs/metrics/data_summary.json`

主要统计如下：

- 原始样本数：`1103`
- 原始列数：`2`
- `Label` 缺失值：`1`
- 清洗后有效样本数：`1102`
- 类别分布：
  - `ai = 552`
  - `student = 550`

这说明这个数据集几乎是平衡的（balanced）。

### 3.5 文本长度统计

清洗后文本长度大致如下：

- 平均词数：`9.30`
- 中位词数：`9`
- 最短：`5`
- 最长：`15`
- 平均字符数：`61.37`

这说明数据非常短，更像“短文本风格识别”任务。

### 3.6 这个数据集为什么容易拿高分

从样本里可以直观看到：

- `student` 文本更口语化、更随意、缩写更多
- `ai` 文本更正式、结构更规整

比如：

- `student`：`y r u always l8 to the meetings?`
- `ai`：`The project team embraced a user-centric design approach for product development.`

所以，模型很可能学到的是“文风差异”，而不是深层语义理解。这也是为什么本项目分数很高，但不能直接说明真实泛化能力也很强。

## 4. EDA（探索性数据分析）

项目已经生成以下图：

- `outputs/figures/label_distribution.png`
- `outputs/figures/word_count_distribution.png`
- `outputs/figures/word_count_by_label.png`

这些图帮助我们先回答几个基础问题：

1. 数据总共有多少条
2. 两类是否平衡
3. 文本长度大概是什么范围
4. 不同类别的文本长度有没有差异
5. 有没有缺失值

在真实项目里，EDA 往往不是可选项，而是必做项。因为很多“模型很强”的结论，本质上可能只是“数据太容易”。

## 5. 模型设计

### 5.1 为什么不用重模型

这里没有直接上 BERT、RoBERTa 或其他大型 Transformer，原因是：

- 这个项目是教学工程，不是竞赛冲榜
- 数据规模很小
- 初学者更需要先理解最基础的数据流

如果一开始就上很重的模型，容易变成“命令会跑，但不知道为什么”。

### 5.2 先从一个具体例子理解模型

假设输入一句话：

```text
The project team embraced a user-centric design approach.
```

这条文本在本项目里，不会直接送进神经网络，而是会经历下面这条链路：

1. 原始字符串
2. 分词后的 token 列表
3. token 对应的整数 id 列表
4. id 对应的词向量矩阵
5. 对词向量矩阵做平均池化
6. 通过线性层得到一个分数
7. 把分数映射为 AI 概率

可以把它写成：

```text
文本
 -> token
 -> token id
 -> embedding 向量
 -> 平均池化后的文本向量
 -> 线性分类器
 -> 概率
```

这个流程虽然简单，但它已经包含了 NLP 里最关键的思想：

- 文本本身不能直接进神经网络
- 神经网络处理的是数字张量（tensor）
- 词向量层负责把离散 token 变成连续向量
- 池化层负责把“变长文本”压成“定长表示”

### 5.3 第一步：文本如何变成 token

对应代码文件：

- `src/data_utils.py`

本项目里的分词器非常轻量，使用的是正则表达式：

```python
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9']+")
```

这意味着：

- 会转成小写
- 只提取字母、数字和英文撇号
- 标点符号本身不会保留为 token

例如：

```text
"It's too stressful!"
```

会变成：

```text
["it's", "too", "stressful"]
```

为什么这里故意不用更复杂的 tokenizer？

- 因为这是教学项目
- 我们更想让初学者看清主线
- 如果一开始就上 BPE、WordPiece、SentencePiece，会把重点转移到分词细节上

### 5.4 第二步：token 如何变成 id

还是对应：

- `src/data_utils.py`

模型不能直接处理字符串，所以必须先建一个词表（vocabulary）。

比如词表可能长这样：

```text
<pad> -> 0
<unk> -> 1
the   -> 2
project -> 3
team -> 4
...
```

于是：

```text
["the", "project", "team"]
```

就会被编码成：

```text
[2, 3, 4]
```

这里有两个特殊 token：

- `<pad>`：补齐长度时使用
- `<unk>`：词表里没有见过的词使用

这两个 token 很重要，因为现实里的文本长度不一致，而且推理时一定会遇到训练中没见过的新词。

### 5.5 第三步：为什么要补齐到定长

神经网络做 batch 训练时，希望一批样本能拼成统一形状的张量。

但文本长度天然不同，比如：

- 文本 A 有 6 个 token
- 文本 B 有 11 个 token

如果不做额外处理，它们没法直接堆成同一个二维张量。

所以本项目会：

- 截断过长文本
- 用 `<pad>` 补齐过短文本

最终每条文本都会被编码成长度为 `max_length=32` 的 id 序列。

例如：

```text
[2, 3, 4]
```

会被补成：

```text
[2, 3, 4, 0, 0, 0, ..., 0]
```

同时还会构造一个 `attention_mask`：

```text
[1, 1, 1, 0, 0, 0, ..., 0]
```

它的作用是告诉模型：

- `1` 的位置是真实 token
- `0` 的位置只是 padding

### 5.6 第四步：Embedding 层到底做了什么

对应代码文件：

- `src/model.py`

模型的第一层是：

```python
self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
```

你可以把 `Embedding` 理解为一个“可学习的查表矩阵”。

如果：

- 词表大小是 `V`
- 向量维度是 `d`

那么 embedding 参数矩阵的形状就是：

\[
E \in \mathbb{R}^{V \times d}
\]

词表中的每个 token，都对应矩阵中的一行。

比如 token id 为 `3`，就会取出第 3 行向量。

### 5.7 第五步：张量形状是怎么变化的

这一步是很多初学者最容易卡住的地方。

假设：

- batch size = `64`
- 每条文本长度 = `32`
- embedding 维度 = `64`

那么在不同阶段，张量形状如下：

#### 输入 id 张量

\[
input\_ids \in \mathbb{R}^{64 \times 32}
\]

含义是：

- 一批有 64 条文本
- 每条文本被编码成 32 个 token 位置

#### 经过 Embedding 之后

\[
embedded \in \mathbb{R}^{64 \times 32 \times 64}
\]

含义是：

- 64 条文本
- 每条 32 个 token
- 每个 token 变成 64 维向量

### 5.8 第六步：为什么需要平均池化

对应代码：

```python
mask = attention_mask.unsqueeze(-1)
masked_embeddings = embedded * mask
token_count = mask.sum(dim=1).clamp(min=1.0)
pooled = masked_embeddings.sum(dim=1) / token_count
```

这里做的事情可以分成三步理解。

#### 第一步：把 padding 位置清零

因为 `<pad>` 位置不是真实词，所以不能让它影响文本表示。

通过 `attention_mask`，模型会把 padding 位置的向量乘成 0。

#### 第二步：把一个句子的所有词向量加起来

如果一句话有若干个 token，对应若干个向量：

\[
e_1, e_2, ..., e_n
\]

先求和：

\[
\sum_{i=1}^{n} e_i
\]

#### 第三步：再除以真实 token 数

得到平均向量：

\[
h = \frac{1}{n} \sum_{i=1}^{n} e_i
\]

这个 \(h\) 就是整条文本的表示。

### 5.9 为什么“平均”居然也能有效

这是很多人第一次学 NLP 时会疑惑的地方：不看词序，只取平均，真的有用吗？

答案是：有用，但能力有限。

它有效的原因：

- 词本身携带了大量风格信息
- 在这个数据集里，正式词汇和口语词汇差异明显
- 平均后仍然保留了“这条文本整体用了哪些词”的信息

它的局限也很明显：

- 基本丢失词序信息
- 很难表达长距离依赖
- 不能很好地区分“同样的词，不同顺序”的情况

所以平均词向量分类器是一个很好的教学 baseline，但不是复杂文本任务的最终方案。

### 5.10 第七步：分类层做了什么

平均池化后，每条文本变成一个固定长度向量：

\[
h \in \mathbb{R}^{64}
\]

然后通过线性层：

```python
self.classifier = nn.Linear(embedding_dim, 1)
```

数学上就是：

\[
z = Wh + b
\]

这里：

- \(h\) 是文本向量
- \(W\) 和 \(b\) 是需要学习的参数
- \(z\) 是一个实数分数（logit）

这个分数越大，模型越倾向于认为文本属于 `ai` 类。

### 5.11 第八步：为什么训练时不直接输出概率

模型 `forward()` 最终返回的是 `logits`，而不是已经过 sigmoid 的概率：

```python
logits = self.classifier(pooled).squeeze(-1)
return logits
```

这么做的原因是：

- `BCEWithLogitsLoss` 会把 sigmoid 和 BCE 一起做
- 这样数值更稳定
- 训练时更不容易出现极小概率带来的数值问题

也就是说：

- 训练阶段：模型输出 `logits`
- 评估 / 预测阶段：再手动 `torch.sigmoid(logits)`

### 5.12 数学形式

设一条文本包含 \(n\) 个 token：

\[
x = (w_1, w_2, ..., w_n)
\]

每个 token 经过嵌入层后得到向量：

\[
e_i \in \mathbb{R}^d
\]

将这些向量求平均：

\[
h = \frac{1}{n} \sum_{i=1}^{n} e_i
\]

然后送入线性层：

\[
z = Wh + b
\]

最后用 sigmoid 得到属于 AI 类的概率：

\[
\hat{y} = \sigma(z)
\]

### 5.13 损失函数

训练时使用二元交叉熵（binary cross-entropy, BCE）的 logits 版本：

\[
\mathcal{L} = -\left[y \log(\hat{y}) + (1-y)\log(1-\hat{y})\right]
\]

代码里实际用的是 `BCEWithLogitsLoss`，这样数值更稳定。

### 5.14 `pos_weight` 在这个项目里是什么意思

虽然当前数据集接近平衡，但训练代码仍然包含了 `pos_weight` 的写法。这样做有两个好处：

- 教学上能展示如果类别不平衡，该怎样接入权重
- 以后你换一个更不平衡的数据集，也可以直接复用这套结构

对应代码：

```python
class_counts = train_df["label_id"].value_counts().to_dict()
negative_count = class_counts.get(0, 1)
positive_count = class_counts.get(1, 1)
pos_weight = torch.tensor([negative_count / max(positive_count, 1)], dtype=torch.float32, device=device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
```

这里的直觉是：

- 如果正类很少，那么漏掉正类会更可惜
- 所以训练时让正类损失更“重”

在当前数据里，因为 `ai` 和 `student` 几乎一样多，所以这个权重接近 `1`，实际影响不大。

### 5.15 这个 baseline 的优点和缺点

优点：

- 结构简单
- 训练快
- 容易解释
- 很适合做第一个可运行 NLP 工程

缺点：

- 几乎不建模词序
- 对复杂语义关系表达能力弱
- 容易依赖表层词汇和风格特征

所以这个模型最合适的定位是：

- 教学 baseline
- 实验起点
- 更复杂模型的比较参照物

## 6. 技术性技巧与工程细节

这一节专门讲一些“初学者常常看见了代码，但不知道这些写法为什么存在”的技术点。它们不一定属于核心数学公式，但在真实项目里非常重要。

### 6.1 为什么要固定随机种子

对应代码文件：

- `src/utils.py`

代码里有：

```python
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
```

这样做的目的，是尽量让实验结果可复现（reproducible）。

如果不固定随机种子，下面这些步骤每次运行都可能不同：

- 训练集 / 验证集划分
- DataLoader 的 shuffle 顺序
- 模型初始参数

结果就是：

- 你今天跑一个分数
- 明天跑另一个分数
- 很难判断“分数变化是因为你改了模型，还是只是随机波动”

教学项目里，复现性比“偶然跑出一个更高分”更重要。

### 6.2 为什么训练集和验证集要分层抽样

对应代码文件：

- `src/data_utils.py`

代码里用的是：

```python
train_test_split(..., stratify=df["label_id"])
```

这叫分层抽样（stratified split）。

它的作用是：

- 让训练集和验证集里的类别比例尽量接近

如果不分层，尤其在小数据集里，可能出现：

- 训练集正类太多
- 验证集负类太多

这样评估结果会很不稳定，甚至误导你。

### 6.3 为什么词表只能用训练集构建

这属于防止数据泄漏（data leakage）的典型细节。

如果你用整个数据集，包括验证集，去建词表，那么验证集的信息就提前泄露给了训练流程。

虽然这里的泄漏并不一定像“把验证标签直接给模型”那么严重，但它仍然违反了一个重要原则：

- 验证集应该只在评估时出现

真实工程和论文实验里，这种细节非常重要。

### 6.4 为什么要有 `<unk>` token

现实中的文本总会出现训练阶段没见过的新词。

例如：

- 新的人名
- 新的缩写
- 新拼写错误

如果没有 `<unk>`，模型在编码时就会直接报错，或者根本不知道该怎么处理新词。

所以 `<unk>` 本质上是一个“兜底机制”。

它的含义不是“这个词没有意义”，而是：

- “这个词不在当前词表里，我只能把它映射到一个统一的未知词向量”

### 6.5 为什么 `padding_idx=0` 是个好习惯

对应代码：

```python
self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=padding_idx)
```

其中 `padding_idx=0` 对应 `<pad>`。

这个写法的好处是：

- PyTorch 会把这个位置当成 padding 位置处理
- padding 相关的向量不会像普通词一样参与正常学习

这能减少很多不必要的干扰。

如果 padding 词向量也像正常 token 一样乱学，模型可能会无意义地把“文本长度差异”编码进某些奇怪的方向。

### 6.6 为什么要显式使用 `attention_mask`

很多初学者以为：

- 反正 `<pad>` 是 0
- embedding 后再平均一下就行

但这是不够严谨的。

因为如果不使用 mask，而直接对整段长度 `max_length` 求平均，那么短文本会被大量 padding 冲淡。

举个例子：

- 文本 A 真正有 5 个词
- 文本 B 真正有 20 个词

如果都硬按长度 32 平均，而不管哪些位置是真实词，短文本的表示会被大量无意义位置稀释。

所以这段代码非常关键：

```python
mask = attention_mask.unsqueeze(-1)
masked_embeddings = embedded * mask
token_count = mask.sum(dim=1).clamp(min=1.0)
pooled = masked_embeddings.sum(dim=1) / token_count
```

它的真正含义是：

- 只对真实 token 求平均
- 不让 padding 位置污染文本表示

### 6.7 为什么 `clamp(min=1.0)` 是一个小技巧

这行代码很短，但很实用：

```python
token_count = mask.sum(dim=1).clamp(min=1.0)
```

它解决的是除零风险（division by zero）。

理论上，如果某条文本分词后一个 token 都没有，例如：

- 原文本为空
- 或文本经过清洗后什么都没剩下

那么真实 token 数就会变成 0。

这时如果直接做平均：

\[
\frac{0}{0}
\]

就会导致数值错误。

所以 `clamp(min=1.0)` 是一种防御式编程（defensive programming）技巧。

### 6.8 为什么训练时用 `BCEWithLogitsLoss`，而不是 `sigmoid + BCELoss`

这是一条非常常见的工程经验。

虽然数学上：

- 先 sigmoid
- 再做 BCE

和

- 直接用 logits 做 `BCEWithLogitsLoss`

是相关的，但后者数值更稳定。

原因是：

- 当 logit 很大或很小时，概率会非常接近 0 或 1
- 直接在概率层面计算，有时会更容易出现数值不稳定

所以 PyTorch 提供了 `BCEWithLogitsLoss`，把这两步合并在一起。

这也是为什么模型 `forward()` 返回的是 `logits`，不是概率。

### 6.9 为什么评估和预测时才做 `sigmoid`

训练阶段：

- 损失函数直接吃 logits

评估和预测阶段：

- 我们才需要把 logits 变成“人能读懂的概率”

对应代码里有：

```python
probs = torch.sigmoid(logits)
```

这是一个很重要的概念区分：

- `logit` 是优化友好的内部表示
- `probability` 是更适合展示给人的外部表示

### 6.10 为什么要分开 `train.py`、`evaluate.py`、`predict.py`

从“脚本能跑”的角度看，完全可以把它们塞进一个大文件。

但从工程角度，这样做很差。

分开的好处是：

- 训练逻辑更清晰
- 评估可以独立重复执行
- 预测可以单独拿出来做部署入口
- 不容易把实验逻辑和推理逻辑写乱

这也是为什么真实项目里通常会把：

- 训练
- 验证
- 推理

拆成不同模块。

### 6.11 为什么要保存 `vocab.json`

很多初学者只想着保存模型权重：

```text
best_model.pt
```

但只保存模型是不够的。

因为模型训练时学到的是：

- 某个具体词表下的 token id 分布

如果推理阶段用的是另一份词表，即使模型参数完全一样，输入 id 的含义也变了。

所以：

- 模型权重
- 词表
- 标签映射
- 配置

本质上应该一起保存。

这就是为什么项目里还保存了：

- `vocab.json`
- `label_mapping.json`
- `config_snapshot.json`

### 6.12 为什么要保存 `config_snapshot.json`

这是一个非常典型的工程技巧。

训练结束后，如果你只留下一个模型文件，过一周你很可能忘了：

- 当时的 `embedding_dim` 是多少
- `max_length` 是多少
- `batch_size` 是多少
- `learning_rate` 是多少

所以项目里在训练开始时会把配置快照落盘。

这样做的好处是：

- 结果可追溯
- 实验更容易复现
- 模型文件不再是“黑盒”

### 6.13 为什么要单独保存 `train.csv` 和 `val.csv`

代码里已经固定了随机种子，但把划分结果直接保存下来仍然是一个好习惯。

因为这样你后面做这些事情会更方便：

- 重复评估同一验证集
- 对比不同模型但使用同一切分
- 分析某些具体样本为什么预测错

如果每次评估都现场重新切分，虽然理论上可以复现，但工程体验会差很多。

### 6.14 为什么设备选择要自动化

对应代码：

```python
def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
```

这是一种简单但很重要的兼容性技巧。

它让同一份代码可以：

- 在没有 GPU 的机器上跑
- 在有 CUDA 的机器上自动切到 GPU

这样项目更容易迁移，也更适合教学。

### 6.15 为什么 Early Stopping 很常见

当前项目实现了一个简单的 early stopping 逻辑：

- 如果验证集 F1 连续若干轮不提升，就提前停止

它的目的有两个：

- 节省训练时间
- 降低过拟合风险

在小数据集里，这个技巧尤其常见，因为模型很容易在训练集上越学越“自信”，但验证集收益已经不明显。

### 6.16 为什么这个项目把结果都落盘保存

项目里不是只把结果打印到屏幕，而是都写进了：

- 图像文件
- JSON 文件
- 模型文件

这样做的意义是：

- 实验结束后，结果不会随着终端关闭而丢失
- 后续写报告、比较实验更方便
- 可以把训练结果当成“工件”长期管理

这是一种很朴素，但非常重要的工程习惯。

## 7. 训练流程

训练脚本的大致流程如下：

1. 读取原始 CSV
2. 丢弃标签缺失行
3. 统一标签为小写
4. 轻量分词
5. 构建 `label_id`
6. 分层划分训练集与验证集
7. 只用训练集构建词表
8. 将 token 编码成定长 id 序列
9. 构建 `Dataset` 与 `DataLoader`
10. 训练模型
11. 计算验证指标
12. 保存最优模型、词表、配置和指标

### 7.1 为什么词表只用训练集构建

因为如果验证集也参与构建词表，就会造成数据泄漏（data leakage）。

虽然在这个小项目里，影响未必特别大，但这是一个很重要的工程习惯，应该从一开始就做对。

### 7.2 为什么做轻量清洗

本项目只做了很轻量的清洗：

- 转小写
- 用正则提取 token
- 保留字母、数字和英文撇号

原因是这里想教的是“工程主线”，不是复杂文本清洗技巧。过重的清洗会把主线冲淡。

### 7.3 为什么要固定随机种子

项目里固定了随机种子（random seed），这样有两个好处：

- 每次划分训练集 / 验证集更稳定
- 每次训练结果更可复现

教学项目里，复现性（reproducibility）是非常重要的。

## 8. 评估指标

训练和验证时输出以下指标：

- `train_loss`
- `val_loss`
- `accuracy`
- `precision`
- `recall`
- `f1`
- `roc_auc`

这些指标的含义：

- `accuracy`：整体预测正确的比例
- `precision`：预测为 AI 的样本里，真正是 AI 的比例
- `recall`：真实 AI 样本里，被成功找出的比例
- `f1`：precision 和 recall 的调和平均
- `roc_auc`：模型对正负样本排序能力的整体度量

为什么不能只看 `accuracy`：

- 因为很多时候一个模型 `accuracy` 不低，但对某个类别几乎没识别能力
- `f1` 和 `roc_auc` 可以帮助你从别的角度判断模型表现

## 9. 本次真实训练结果

训练日志保存在：

- `outputs/metrics/train_metrics.json`

重新评估结果保存在：

- `outputs/metrics/evaluation_metrics.json`

本次最佳 epoch 是第 `11` 轮，验证集指标如下：

- Accuracy: `0.9955`
- Precision: `0.9911`
- Recall: `1.0000`
- F1: `0.9955`
- ROC-AUC: `0.9978`

### 9.1 这个结果应该如何解读

不能把这个结果简单理解成“我们已经做出了一个真实世界可靠的 AI 文本检测器”。

更合理的解释是：

- 数据集小
- 文本短
- 风格差异明显
- 任务边界相对简单

所以这个分数更适合用来说明“基线工程已经跑通”，而不是说明“模型已经具备强泛化能力”。

## 10. 预测 demo

项目已经实际做过推理预测，结果保存在：

- `outputs/metrics/prediction_demo.json`

示例 1：

输入：

```text
The proposal outlines a structured roadmap with measurable outcomes and clear stakeholder responsibilities.
```

输出：

- 预测：更像 AI 生成文本
- AI 概率：`0.7965`

示例 2：

输入：

```text
idk why this class drags so much, i just want lunch already
```

输出：

- 预测：更像学生文本
- AI 概率：`0.2502`

## 11. 工程结构总览

项目目录如下：

```text
llm_text_detection_tutorial/
  README.md
  requirements.txt
  .gitignore
  .env
  pyrightconfig.json
  .vscode/
    settings.json
    extensions.json
  data/
    raw/
    processed/
  notebooks/
  outputs/
    figures/
    metrics/
    models/
  src/
    __init__.py
    analyze_data.py
    config.py
    data_utils.py
    evaluate.py
    model.py
    predict.py
    train.py
    utils.py
  scripts/
    download_data.sh
    run_all.sh
    setup_env.sh
```

下面我按目录解释“每个文件是干什么的”。

## 12. 每个目录和文件的作用

### 12.1 根目录文件

#### `README.md`

项目总说明文档。面向初学者解释：

- 任务是什么
- 数据长什么样
- 模型为什么这样设计
- 代码怎么运行
- 结果应该怎么理解

#### `requirements.txt`

项目依赖列表。这个文件告诉 Python 环境至少要安装哪些包：

- `kaggle`
- `numpy`
- `pandas`
- `matplotlib`
- `scikit-learn`
- `torch`
- `tqdm`

#### `.gitignore`

Git 忽略规则。主要作用是避免把不必要或过大的文件提交进版本库，比如：

- Python 缓存
- 训练输出
- 原始数据
- 模型权重

#### `.env`

项目环境变量文件。这里主要用来让编辑器更容易识别项目根目录，例如设置 `PYTHONPATH`。

#### `pyrightconfig.json`

给 Pylance / Pyright 用的静态分析配置文件。主要作用是：

- 指定 Python 版本
- 指定解释器环境
- 指定导入路径

如果你在 VS Code 里使用 Pylance，这个文件很有用。

### 12.2 `.vscode/`

#### `.vscode/settings.json`

这是项目级的 VS Code 配置。它主要做了几件事：

- 指定默认解释器是 `pytorch` 环境
- 给 Pylance 配置额外导入路径
- 关闭一些当前项目不需要的测试配置

这样你打开项目时，编辑器更容易直接进入正确状态。

#### `.vscode/extensions.json`

推荐扩展配置。告诉 VS Code 这个项目建议安装：

- Python 扩展
- Pylance 扩展

### 12.3 `data/`

#### `data/raw/`

原始数据目录，保存从 Kaggle 下载的未处理文件。

其中：

- `LLM.csv`：核心原始数据
- `dataset-metadata.json`：Kaggle 元信息
- `llm-detect-ai-generated-vs-student-generated-text.zip`：下载的压缩包

#### `data/processed/`

处理后的数据目录。

当前包含：

- `train.csv`：训练集切分结果
- `val.csv`：验证集切分结果

这样做的好处是：

- 训练和验证划分结果可以复现
- 后续单独评估时不需要重新切分

### 12.4 `outputs/`

这个目录存放所有运行产物，而不是源代码。

#### `outputs/figures/`

保存 EDA 图。

当前包括：

- `label_distribution.png`：类别分布图
- `word_count_distribution.png`：词数分布图
- `word_count_by_label.png`：不同类别的词数箱线图

#### `outputs/metrics/`

保存各种 JSON 指标结果。

当前包括：

- `data_summary.json`：数据摘要
- `train_metrics.json`：训练历史与最佳指标
- `evaluation_metrics.json`：使用保存模型重新评估的结果
- `prediction_demo.json`：预测 demo 输出

#### `outputs/models/`

保存模型和相关工件（artifacts）。

当前包括：

- `best_model.pt`：训练得到的最优模型权重
- `vocab.json`：词表
- `label_mapping.json`：标签 id 与标签名映射
- `config_snapshot.json`：训练时的配置快照

### 12.5 `src/`

这是项目最核心的源代码目录。

#### `src/__init__.py`

把 `src` 声明为一个 Python 包。这样你就可以用 `python -m src.train` 这种方式运行模块。

#### `src/config.py`

项目配置中心。它的职责是统一管理：

- 数据路径
- 输出路径
- 训练超参数
- 标签名
- 随机种子

为什么要有这个文件：

- 避免把超参数和路径散落在多个脚本里
- 修改配置时只需要改一个地方
- 更容易复现

#### `src/utils.py`

通用工具函数文件。

当前主要负责：

- 固定随机种子
- 自动选择 CPU / CUDA 设备
- JSON 读写

这种文件一般放“很多脚本都会用到，但不属于某一个具体模块”的工具函数。

#### `src/data_utils.py`

数据处理模块，是整个项目里最值得初学者仔细读的文件之一。

它主要负责：

- 文本轻量分词
- 读取和清洗 DataFrame
- 训练 / 验证集切分
- 构建词表
- token 编码为 id
- 定义 `TextClassificationDataset`

如果你想理解“原始文本是如何一步步变成模型输入张量的”，重点看这个文件。

#### `src/model.py`

模型定义文件。

当前只定义了一个模型：

- `AverageEmbeddingClassifier`

它实现的结构是：

- `Embedding`
- `Mean Pooling`
- `Dropout`
- `Linear`

如果你以后想升级为 `LSTM`、`CNN` 或 `Transformer`，通常就是从这里开始改。

#### `src/analyze_data.py`

数据分析脚本。

它负责：

- 读取原始数据
- 统计缺失值
- 统计类别分布
- 统计文本长度
- 保存 `data_summary.json`
- 生成 EDA 图

这个文件的重点是让你在训练前先理解数据，而不是闭着眼直接上模型。

#### `src/train.py`

训练主脚本，是整个项目的核心调度器。

它负责：

- 读取配置
- 清洗数据
- 切分训练集 / 验证集
- 构建词表
- 构建 Dataset / DataLoader
- 创建模型
- 定义损失函数和优化器
- 执行训练循环
- 计算训练和验证指标
- 保存最优模型和训练历史

如果你只想看“一个最小但完整的 PyTorch NLP 训练流程是什么样”，先看这个文件。

#### `src/evaluate.py`

评估脚本。

它会：

- 读取已保存的模型
- 读取验证集切分结果
- 在验证集上重新计算指标
- 把结果写入 `evaluation_metrics.json`

这个文件的作用是把“训练”与“评估”分开。这样更符合真实工程习惯。

#### `src/predict.py`

推理脚本。

它负责：

- 加载训练好的模型
- 加载词表
- 把输入文本编码成模型需要的张量
- 输出类别与概率

这个文件是“模型落地使用”的入口。你把新文本传进来，就可以得到预测结果。

### 12.6 `scripts/`

这个目录放 shell 脚本，方便命令行一键操作。

#### `scripts/download_data.sh`

负责：

- 调用 Kaggle CLI 下载数据
- 下载 metadata
- 解压 zip 文件

如果你只想完成数据获取，直接运行这个脚本。

#### `scripts/run_all.sh`

一键执行完整流程：

1. 环境检查
2. 下载数据
3. 生成数据摘要与图表
4. 训练模型

它适合“先把项目完整跑一遍”的场景。

#### `scripts/setup_env.sh`

使用指定 Python 环境安装 `requirements.txt` 中的依赖。

这个脚本比较保守，不会碰系统范围的 Python，只会使用当前项目约定的解释器。

## 13. 建议的阅读顺序

如果你是初学者，不建议上来就直接看 `train.py` 全文。更推荐下面这个顺序：

1. `README.md`
   - 先理解项目目标和整体流程

2. `src/config.py`
   - 先搞清楚路径和超参数从哪里来

3. `src/data_utils.py`
   - 理解原始文本怎样变成 token id

4. `src/model.py`
   - 理解模型到底做了什么

5. `src/train.py`
   - 理解完整训练流程如何把前几步串起来

6. `src/evaluate.py`
   - 理解训练后如何复用模型做评估

7. `src/predict.py`
   - 理解最后如何给新文本做推理

## 14. 运行方法

### 14.1 推荐运行方式：模块方式

在项目根目录下执行：

```bash
cd /home/Creeken/Desktop/llm_text_detection_tutorial
```

#### 只做数据分析

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python -m src.analyze_data
```

#### 只训练

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python -m src.train
```

#### 只评估

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python -m src.evaluate
```

#### 单独预测

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python -m src.predict --text "your text here"
```

### 14.2 兼容运行方式：直接执行文件

项目也兼容这种方式：

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python /home/Creeken/Desktop/llm_text_detection_tutorial/src/train.py
```

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python /home/Creeken/Desktop/llm_text_detection_tutorial/src/evaluate.py
```

```bash
/home/Creeken/miniconda3/envs/pytorch/bin/python /home/Creeken/Desktop/llm_text_detection_tutorial/src/predict.py --text "your text here"
```

### 14.3 一键执行

```bash
cd /home/Creeken/Desktop/llm_text_detection_tutorial
./scripts/run_all.sh
```

### 14.4 安装依赖

```bash
cd /home/Creeken/Desktop/llm_text_detection_tutorial
/home/Creeken/miniconda3/envs/pytorch/bin/python -m pip install -r requirements.txt
```

或者：

```bash
./scripts/setup_env.sh
```

## 15. 初学者最容易疑惑的问题

### 15.1 为什么不用 sklearn 直接做？

因为这个项目的目标之一，是让你理解 PyTorch 数据管线和模型训练流程。如果直接用 sklearn，一些关键环节会被封装掉。

### 15.2 为什么模型这么简单还有效？

因为这个数据集的风格差异本身比较明显。简单模型也能抓到这些浅层模式。

### 15.3 为什么高分不一定代表真实可靠？

因为训练集和验证集可能共享了相似的风格分布。真正难的是：

- 跨数据源泛化
- 跨主题泛化
- 跨写作风格泛化

### 15.4 这个项目最值得学的是什么？

不是最终分数，而是这条完整链路：

- 数据下载
- 数据检查
- 文本转张量
- 训练
- 验证
- 保存模型
- 加载模型
- 推理预测

## 16. 下一步怎么升级

如果你想把这个项目升级成更正式的实验项目，建议优先做三件事：

1. 升级模型
   - 把 `AverageEmbeddingClassifier` 换成 `TextCNN`、`BiLSTM` 或小型 Transformer

2. 做更严格的实验
   - 加入交叉验证（cross-validation）
   - 加入更独立的测试集
   - 尝试跨来源验证

3. 做更深的数据分析
   - 看看模型是否主要依赖口语 vs 正式文风
   - 分析错误样本
   - 比较不同长度、不同主题下的表现

## 17. 一句话总结

这个项目的价值在于：它不是只给你一个“能跑的脚本”，而是给你一个“从数据到训练到推理都可读、可复现、可扩展”的入门 NLP 工程样例。
