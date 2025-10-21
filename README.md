<div align="left">
<h1> 	
Efficient Reinforcement Learning for Large Language Models with Intrinsic Exploration
</h1>

Yan Sun<sup>1</sup>, Jia Guo<sup>2</sup>, Stanley Kok<sup>1</sup>, Zihao Wang<sup>2</sup>,
Zujie Wen<sup>2</sup>, Zhiqiang Zhang<sup>2</sup>
<br>
<sup>1</sup>National University of Singapore,
<sup>2</sup>Ant Group
<br>


<div align="left">
[<a href="https://openreview.net/pdf?id=0VuuZ8sKpZ">Paper</a>] | [<a href="https://yansun-x.notion.site/data-efficiency-prepo">Blog</a>]
</div>
<br>

<!-- ---------- -->
**TL;DR**
PREPO improves the data efficiency of RL with verifiable reward by leveraging intrinsic data properties.
</div>



## 🗞️ News
- **[2025.09.24]** Paper accapted on [NeurIPS 2025 Workshop on Efficient Reasoning](https://neurips.cc/virtual/2025/workshop/109556).
- **[2025.08.25]** Blog post released: [Stretching the Comfort Zone: Boost Data Efficiency for RL Training with PREPO!](https://yansun-x.notion.site/data-efficiency-prepo).


<!-- ---------- -->
<p align="center">
  <img src="static/prepo_concept.jpg" alt="PREPO Overview" style="width:90%;"/>
</p>

<p align="center"><i>
Figure 1: Overview of PREPO. The PREPO objective integrates perplexity-based schedule learning
and sequence-level entropy weighting into a unified optimization scheme. On Qwen2.5-Math-7B,
PREPO achieves higher performance while requiring only 41.2% of the rollouts used by random
selection, showing improved efficiency.
</i></p>

<!-- ------- -->

## Getting Started
Our implementation is based on [volcengine/verl](https://github.com/volcengine/verl).

### 1. Environment Setup



```bash
conda create -n prepo python==3.11
conda activate prepo

pip3 install -e .
pip3 install vllm==0.8.2
pip install tensordict==0.6.0
pip install flash-attn==2.7.4.post1 --no-build-isolation

pip install wandb IPython matplotlib ipdb latex2sympy2-extended math-verify torchdata pylatexenc

```

### 2. Prepare Data

You can download the dataset using the following command:

```bash
# cd the project folder
conda activate prepo
export PYTHONPATH="$PYTHONPATH:$(pwd)"

bash scripts/generate_dataset.sh
```

### 3. Training

Example: Train Qwen2.5-Math-7b with PREPO 32 GPUs:
```bash
bash scripts/qwen_math_7b_prepo.sh
```

