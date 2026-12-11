## GloVe：用于词表示的全局向量（Global Vectors for Word Representation）

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b>
</p>


| <em>frog</em>（青蛙）的近邻词 | Litoria | Leptodactylidae | Rana | Eleutherodactylus |
| --- | ------------------------------- | ------------------- | ---------------- | ------------------- |
| 示例图片 | <img src="https://nlp.stanford.edu/projects/glove/images/litoria.jpg"></img> | <img src="https://nlp.stanford.edu/projects/glove/images/leptodactylidae.jpg"></img> | <img src="https://nlp.stanford.edu/projects/glove/images/rana.jpg"></img> | <img src="https://nlp.stanford.edu/projects/glove/images/eleutherodactylus.jpg"></img> |

| 语义对比 | man -> woman | city -> zip | comparative -> superlative |
| --- | ------------------------|-------------------------|-------------------------|
| GloVe 几何空间 | <img src="https://nlp.stanford.edu/projects/glove/images/man_woman_small.jpg"></img> | <img src="https://nlp.stanford.edu/projects/glove/images/city_zip_small.jpg"></img> | <img src="https://nlp.stanford.edu/projects/glove/images/comparative_superlative_small.jpg"></img> |

本仓库提供用于学习词向量的 GloVe 模型实现，并说明如何下载网络语料预训练词向量或自行训练模型。更多关于 GloVe 词向量的详情，请参阅[项目主页](https://nlp.stanford.edu/projects/glove/)或[论文](https://nlp.stanford.edu/pubs/glove.pdf)。有关 2024 版词向量的说明与分析，请查阅[技术报告](https://arxiv.org/abs/2507.18103)。

## 下载预训练词向量 \*\***2024 全新词向量**\*\*
以下链接包含基于对应语料训练得到的词向量。如需使用基于大规模网络数据集训练的词向量，只需下载其中一个文本压缩包即可！预训练词向量依据 <a href="https://opendatacommons.org/licenses/pddl/">Public Domain Dedication and License (PDDL)</a> 协议提供。
<div class="entry">
<ul style="padding-left:0px; margin-top:0px; margin-bottom:0px">
  <li> **全新发布!!** 2024 Dolma（220B tokens、120 万词表、不区分大小写、300 维向量，下载大小 1.6 GB）：<a href="https://nlp.stanford.edu/data/wordvecs/glove.2024.dolma.300d.zip">glove.2024.dolma.300d.zip</a> </li>
  <li> **全新发布!!** 2024 Wikipedia + Gigaword 5（11.9B tokens、120 万词表、不区分大小写、300 维向量，下载大小 1.6 GB）：<a href="https://nlp.stanford.edu/data/wordvecs/glove.2024.wikigiga.300d.zip">glove.2024.wikigiga.300d.zip</a> </li>
  <li> **全新发布!!** 2024 Wikipedia + Gigaword 5（11.9B tokens、120 万词表、不区分大小写、200 维向量，下载大小 1.1 GB）：<a href="https://nlp.stanford.edu/data/wordvecs/glove.2024.wikigiga.200d.zip">glove.2024.wikigiga.200d.zip</a> </li>
  <li> **全新发布!!** 2024 Wikipedia + Gigaword 5（11.9B tokens、120 万词表、不区分大小写、100 维向量，下载大小 560 MB）：<a href="https://nlp.stanford.edu/data/wordvecs/glove.2024.wikigiga.100d.zip">glove.2024.wikigiga.100d.zip</a> </li>
  <li> **全新发布!!** 2024 Wikipedia + Gigaword 5（11.9B tokens、120 万词表、不区分大小写、50 维向量，下载大小 290 MB）：<a href="https://nlp.stanford.edu/data/wordvecs/glove.2024.wikigiga.50d.zip">glove.2024.wikigiga.50d.zip</a> </li>
  <li> Common Crawl（42B tokens、190 万词表、不区分大小写、300 维向量，下载大小 1.75 GB）：<a href="https://huggingface.co/stanfordnlp/glove/resolve/main/glove.42B.300d.zip">glove.42B.300d.zip</a> [<a href="https://nlp.stanford.edu/data/wordvecs/glove.42B.300d.zip">镜像链接</a>] </li>
  <li> Common Crawl（840B tokens、220 万词表、区分大小写、300 维向量，下载大小 2.03 GB）：<a href="https://huggingface.co/stanfordnlp/glove/resolve/main/glove.840B.300d.zip">glove.840B.300d.zip</a> [<a href="https://nlp.stanford.edu/data/wordvecs/glove.840B.300d.zip">镜像链接</a>] </li>
  <li> Wikipedia 2014 + Gigaword 5（6B tokens、40 万词表、不区分大小写、300 维向量，下载大小 822 MB）：<a href="https://huggingface.co/stanfordnlp/glove/resolve/main/glove.6B.zip">glove.6B.zip</a> [<a href="https://nlp.stanford.edu/data/wordvecs/glove.6B.zip">镜像链接</a>] </li>
  <li> Twitter（2B 推文、27B tokens、120 万词表、不区分大小写、200 维向量，下载大小 1.42 GB）：<a href="https://huggingface.co/stanfordnlp/glove/resolve/main/glove.twitter.27B.zip">glove.twitter.27B.zip</a> [<a href="https://nlp.stanford.edu/data/wordvecs/glove.twitter.27B.zip">镜像链接</a>] </li>
</ul>
</div>

## 在新语料上训练词向量

<img src="https://travis-ci.org/stanfordnlp/GloVe.svg?branch=master"></img>

如果上述网络数据集不符合目标应用场景的语义特征，可以使用自有语料训练词向量。

    $ git clone https://github.com/stanfordnlp/glove
    $ cd glove && make
    $ ./demo.sh

运行上述步骤前，请确保已安装以下前置依赖：

* GNU Make
* GCC（伪装成 GCC 的 Clang 亦可）
* Python 与 NumPy

`demo.sh` 脚本会下载一个小型语料库（维基百科前 1 亿个字符），统计一元词频（unigram counts），构建并打乱共现矩阵数据，随后训练一个简版 GloVe 模型。该脚本还会运行 Python 词类比评测脚本以验证词向量质量。关于使用自有语料训练的更多细节，请参阅 [demo.sh](https://github.com/stanfordnlp/GloVe/blob/master/demo.sh) 或 [src/README.md](https://github.com/stanfordnlp/GloVe/tree/master/src)。

## 2024 版词向量文档
训练 2024 版词向量所用的训练脚本与数据预处理流水线请参阅 `Training_README.md`。

有关新版词向量的分析与更多文档，请查阅这篇[技术报告](https://arxiv.org/abs/2507.18103)。

### 开源许可证
本软件包中的所有代码和内容均基于 Apache License 2.0 许可证授权。详情请参阅随附的 `LICENSE` 文件。

---

> **翻译说明（Translation Disclaimer）**
> 本文档由社区志愿者（[@JasonYeYuhe](https://github.com/JasonYeYuhe)）人工翻译并维护，旨在降低中文开发者的阅读门槛。最后同步日期：2026年12月11日。若译文与英文原版存在任何出入或滞后，请以 [英文原版 (README.md)](README.md) 为准。欢迎通过 PR 协助改进译文！
