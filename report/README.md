## Assignment 2: Ukrainian Grammatical Error correction
#### Natural Language Processing course, Ukrainian Catholic University.
#### Author: Pavlo Ruzhylo
---

## How to run:
You can generate predictions to test file by a single script.

From the project root:
```{py}
uv run inference.py --input path/to/test.csv
```

## EDA

---

I'll share some findings that shaped the further work. More was done, but not every finding was useful. See `notebooks/01_eda.ipynb` for everything.

**11 Identical pairs** \
11 examples from train had identical pairs (target, target). At first I thought I'd just drop them, but when I was doing the reading trying to come up with fine-tuning approach, I found out that pairs like that are useful to let model know when _not_ to edit and therefore help with precision.

**A lot of fixes are different dash variants (em-dash, en-dash, chinese one, etc..)** \

![alt text](image.png)

Corrupted text mostly contained wrong dashes for dialogues, and fixed `target` examples all mapped them to `U+2014` em-dash. I figured it could be applied to a fancier system prompt, like a rule. And that's what I did (See gec.prompts.ZERO_SHOT)


## Zero shot results with two prompts

### 1. Basic prompt (`gec.prompts.DEFAULT`)
**Results**
| Model | Method | Val F1 | Val precision | Val recall | Public LB |
|---|---|---|---|---|---|
| Qwen/Qwen3-8B | Zero-shot | 0.2934 | 0.4857 | 0.2102 | 0.33167 |
| google/gemma-3-4b-it | Zero-shot | 0.1733 | 0.1751 | 0.1716 | not submitted |

**Underediting**
![alt text](image-1.png)

Qwen turned out to under-edit a lot, and it's visible: precision is much higher (0.48) than recall (0.21).

Gemma is generally bad. That is why the next experiments are made on Qwen.

**Common punctuation errors (qwen)**
Note: gemma was also tested similarly but I didn't include it. You may see `notebooks/zeroshot_error_check.ipynb` In general I won't include it futher on, since Qwen is my main model.
![alt text](image-2.png)
This coincides with EDA findings: models find it hard to distinguish all different dash types. That is why I used rule based prompt, see results below.

### 2. Rule-based prompt (`gec.prompts.RULE_BASED`)
| Model | Method | Val F1 | Val precision | Val recall | Public LB |
|---|---|---|---|---|---|
| Qwen/Qwen3-8B | Zero-shot, rule-based prompt | 0.4003 | 0.5162 | 0.3268 | 0.36700 |

As expected, the prompt raises recall from 0.21 to 0.32. Precision also increased a bit. Public LB moved too: 0.33 -> 0.36

## LoRA SFT


I used Qwen for basic LoRA SFT, in hope that all errors, uncaught by prompt will be learned.
### Data split (`splits/val_seed67.csv`)

A split is build once using `scripts/make_split.py`. Nothing too crazy here, val is just random 10% of train. All further training used this split.

### Hyperparameters

I did a moderate (8 runs) grid search of hyperparameters, computing val metrics on each iteration.
Epochs: {1, 2}. Rank: {16, 32}. LR: {1e-4, 2e-4}. \

**Fixed setup**
- LoRA on all attention and MLP projections. Alpha is set to 2*rank. Dropout 0.05.
- Loss on target tokens only, prompt tokens are masked
- I was curious to separate effect of training, so I used default prompt instead of rule based
- Batch size 1 with gradient accumulation 8, cosine schedule with 3% warmup, bf16, gradient checkpointing
- Examples longer than 3072 tokens were skipped: 1193 of 1277 train examples were used

**Results**
| Epochs | Rank | LR | Val F1 | Val precision | Val recall | Train time, min |
|---|---|---|---|---|---|---|
| 2 | 32 | 2e-4 | **0.6262** | 0.7282 | 0.5493 | 29.9 |
| 2 | 16 | 2e-4 | 0.6219 | 0.7368 | 0.5380 | 26.0 |
| 2 | 32 | 1e-4 | 0.6191 | 0.7426 | 0.5308 | 28.9 |
| 2 | 16 | 1e-4 | 0.6076 | 0.7453 | 0.5128 | 28.8 |
| 1 | 32 | 2e-4 | 0.5751 | 0.7776 | 0.4563 | 13.1 |
| 1 | 16 | 2e-4 | 0.5645 | 0.7843 | 0.4409 | 13.0 |
| 1 | 32 | 1e-4 | 0.5540 | 0.7831 | 0.4286 | 14.5 |
| 1 | 16 | 1e-4 | 0.5381 | 0.7824 | 0.4101 | 14.4 |

_The table is formatted by Claude Code_

Train times are computed on RTX6000Ada, provided by vast.ai.

SFT raises F1 more than twice, compared to zero shot with the same prompt (0.29 -> 0.63) with both precision and recall increasing
The number of epochs matters the most. Rank 32 and LR 2e-4 are a bit better, regardless of epoch number.

I also tried 3 epochs once, but val F1 started decreasing a bit, with only precision falling.

For final model, I retrained the best configuration on both train + val receiving public LB of 0.58076. But that happened at the very end of my work. First I tried DPO and EPO (see section below) on SFT model trained without validation. (sorry for the confuse here, the chronology is roughly: _train SFT with no val -> experiment with DPO/EPO on this setup, find one that works best -> retrain SFT on full train.csv and train EPO on it -> EPO is worse than SFT -> submit SFT_)

## Additional experiments: DPO and EPO

EPO is Edit-Wise Preference Optimization for Grammatical Error Correction (Liang et. al, https://aclanthology.org/2025.coling-main.229/). DPO Is Direct Preference Optimization. They differ by loss function used:

**DPO**

$$
\mathcal{L}_{\text{DPO}} = -\log \sigma\left(\beta \left[\log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right]\right)
$$

**EPO**

$$
\mathcal{L}_{\text{EPO}} = -\log \sigma\left(\beta \left[\sum_{t} w_t^{w} \log \frac{\pi_\theta(y_{w,t} \mid x, y_{w,<t})}{\pi_{\text{ref}}(y_{w,t} \mid x, y_{w,<t})} - \sum_{t} w_t^{l} \log \frac{\pi_\theta(y_{l,t} \mid x, y_{l,<t})}{\pi_{\text{ref}}(y_{l,t} \mid x, y_{l,<t})}\right] - m\right)
$$

$$
w_t = \begin{cases} \alpha & \text{the first token of an edit} \\ \gamma & \text{other tokens of an edit} \\ 1 & \text{tokens outside the edits} \end{cases}
$$

where $x$ is the prompt with the source text, $y_w$ the chosen (better) correction, $y_l$ the rejected one, $\pi_\theta$ the model being trained, $\pi_{\text{ref}}$ the frozen SFT model, $\sigma$ the sigmoid and $m$ a margin. DPO is EPO with $\alpha = \gamma = 1$ and $m = 0$. I used $\beta = 0.5$; for EPO $\alpha = 6$, $\gamma = 3$, $m = 1$, as in the paper for Qwen.
_The LaTeX formatting of formula is transferred from paper by Claude Code, Opus 5.5_


Basically, EPO gives more weight to actual edit tokens than to simple text. I can't provide the exact reason of why I chose these two methods as further experiments. It's intuition.

**Constructing the pairs**

For each train text I sampled 6 corrections from the SFT model (`ep2_r32_lr0.0002`, trained without val) with vLLM (`scripts/sample_epo.py`, top-p 0.95). Then, chosen is the gold `target`, rejected is the sample farthest from the target by edit distance, OR, in one setting, a sample that clearly overedits or clearly underedits, see below). 

Samples that are empty, cut off by the token limit, identical to the target, or much shorter/longer than the source (outside 0.7–1.3 of its length) were dropped.

This gave abt 1180 pairs. The reference model is SFT model and new LoRA with r=32 is trained on top. 

### Results (val, vLLM decoding)

| Run | Method | Pairs (temp.) | LR | Epochs | Val F1 | Val precision | Val recall |
|---|---|---|---|---|---|---|---|
| SFT `ep2_r32_lr0.0002` | — | — | — | — | **0.6240** | **0.7284** | 0.5457 |
| `dpo` | DPO | 1.1 | 5e-5 | 1 | 0.6145 | 0.7154 | 0.5385 |
| `epo` | EPO | 1.1 | 5e-5 | 1 | 0.6187 | 0.7251 | 0.5396 |
| `epo_t1.1` | EPO | 1.1 | 2e-5 | 1 | 0.6226 | 0.7273 | 0.5442 |
| `epo_t0.9` | EPO | 0.9 | 2e-5 | 1 | 0.6200 | 0.7063 | 0.5524 |
| | | | | 2 | 0.6107 | 0.6836 | 0.5519 |
| | | | | 3 | 0.5998 | 0.6547 | 0.5534 |
| `epo_sft_t0.9` | EPO + 0.2 · SFT loss | 0.9 | 2e-5 | 1 | 0.6236 | 0.6915 | 0.5678 |
| | | | | 2 | 0.6011 | 0.6591 | 0.5524 |
| | | | | 3 | 0.5952 | 0.6377 | 0.5581 |
| `epo_under0.7` | EPO, 70% under / 30% over rejected | 0.9 | 2e-5 | 1 | 0.6207 | 0.6829 | **0.5689** |

_The results table above is again formatted by claude._


As you can see, I varied: 
- Sampling emperature: {0.9 vs 1.1}
- Share of under edited examples in rejected: I tried 70% vs random, because after random, the model still had low recall and missed a lot of edits.
- Ive added SFT term ($\mathcal{L}_{EPO} + \alpha \mathcal{L}_{SFT}$) to EPO loss with alpha set to 0.2, because I had the hypothesis that preference losses can lower the likelihood of the chosen text too, as long as the rejected text falls faster, and SFT term helps to keep the model close to correction
- Epochs: 1-3. More epochs only hurt, third epoch clearly showed overfitting: model ranked chosen above rejected in all training pairs (100%), so it memorized them

In short, every DPO/EPO run really makes the model edit more but these new edits are wrong as often as right, so F1 is never higher than SFT. 

As I mentioned before, I tried retraining SFT model on full `train.csv` (including val), and using it for best EPO setting, but it never got better than SFT checkpoint, on both validation and public LB.