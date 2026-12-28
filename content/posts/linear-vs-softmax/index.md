---
title: "Why the Future of Attention is Something Between Linear and Softmax"
date: 2026-12-19
math: true
robotsNoIndex: true
build:
  list: never
  render: always
---

*In this blog I show that linear attention doesn't solve the long-context bottleneck: there is a proven information-theoretic floor on the state size required to remember a given number of facts, meaning a constant-size state only works well up to some context length. On the other hand, by studying how performance degrades under token eviction, I show that real agentic coding rollouts are much more favorable to temporal compression (forgetting useless tokens/facts) than multi-key recall long-context benchmarks, which require remembering the whole state. This shows that both linear and softmax attention have a big limitation compared to the other method, which is why I argue that future methods will combine ideas from both.*

---

In a lot of recent work, linear attention is presented as solving the long-context compute and memory bottleneck of softmax attention, reducing them to constant factors:

> "To address the increasing long-context compute limitations of softmax attention, several sub-quadratic recurrent operators have been developed."[^1]

> "While the current Transformer-based models deliver strong model quality, their quadratic compute and linear memory make inference expensive. This has spurred the development of sub-quadratic models with reduced linear compute and constant memory requirements."[^2]

Yet in practice, the only layers linear attention has reliably replaced in today's models are the short-range sliding-window softmax layers. Take Muse Glimmer 1.5[^3] (30B dense, d = 6656), which uses a 3:1 ratio of local SWA to global attention layers, and Qwen3.6-27B[^4] (27B dense, d = 5120), which uses a 3:1 ratio of GDN (Gated DeltaNet, a linear attention variant)[^5] to global softmax attention layers. Qwen3.6-27B's GDN layers use 48 heads with a 128 × 128 state each, while Muse Glimmer 1.5's SWA layers use 16:1 GQA with a 2K sliding window. Even though the models are of comparable size, Qwen's GDN state stores only 1.33× fewer floats per layer. This comparison is shown in Figure 1.

{{< figure src="assets/fig1_local_layer_state.png" alt="Per-layer state size comparison between Qwen3.6-27B GDN (0.79M floats) and Muse Glimmer 1.5 SWA-2K (1.05M floats)." caption="*Figure 1: Per-layer state size of a local layer in Qwen3.6-27B vs. Muse Glimmer 1.5.*" align="center" >}}

Global softmax layers are still the ones carrying long-range memory, while small constant state-size linear layers have replaced only short sliding-windows. To understand why, we first need to look at the memory floor of sequence modeling.

## State Size Floor

In order to match the performance of competitive softmax attention, that "constant" state of linear attention has to sit within roughly an order of magnitude of the KV cache it replaces in terms of size, for any given sequence length. It can in fact be shown that on dense retrieval tasks, such as MQAR[^6], the asymptotic lower bound for the number of bits needed for the memory module (be it KV cache, linear attention state, or a simple hashmap) that is sufficient to recall every association is linear relative to the sequence length[^7].

On a synthetic task, like MQAR, a widely used task for evaluating linear attention layers[^8][^1], both linear and softmax attention can in fact be pushed close to the theoretical minimum of bits. In Table 1, we compare SDM[^9], a linear attention method, and MLA memory state sizes to the theoretical minimum of 4 bits per token. The task is MQAR of sequence length 8K, where 4096 different keys are paired with one of 256 possible values. The minimal memory for this is just an array of all the values, which we can just index by the key id, thus requiring $\log_2(256) = 8$ bits per token pair, or 4 bits per token. SDM uses a state of 4096 3-dimensional value vectors in INT4 per head, while MLA stores a shared 7-dimensional INT3 vector for each KV entry, with both models having 1 layer containing two attention heads.

| Method | State (bits / tok) | vs. 4-bit theoretical min | 8K High-Load Acc |
|---|---:|---:|---:|
| SDM (`2×4096×3`, INT4) | **12.8** | **3.2×** | **99.6%** |
| MLA (`latent=7`, INT3) | **22.1** | **5.5×** | **99.3%** |

*Table 1: Persistent memory state size vs. the 4 bits/token theoretical minimum on 8K high-load MQAR (4,096 unique keys, 256 values).*

This shows that neither linear nor softmax attention has an intrinsic compression advantage when storing and retrieving independent facts, and that both can approach the information-theoretic floor for state-size within an order of magnitude. This is also the reason why a small constant-sized state can't replace a KV cache which can grow up to many orders of magnitude larger.

## Memory Compression

In real models, the high-dimensional (`d_model`, `d_k`, `d_v`) vectors used for internal model representations of tokens are far from the lowest memory representation of each token, and thus we in practice rarely come down to the information-theoretical memory floor. Thus the question is by what constant factor do we compress the KV cache. We can see this in practice in Figure 2: state size for all models grows linearly with sequence length; only the constant factor changes.

{{< figure src="assets/fig_oss_state_vs_ctx.png" alt="Persistent BF16 KV, indexer, and recurrent state size vs. context length (0 to 1M tokens, batch = 1) for recent open-weight models: GLM-5.4 (93.0 GiB), Ergo (64.1 GiB), Inkling (44.2 GiB), MiniMax-M4 (38.2 GiB), Kimi-K3.1-Pro (33.2 GiB), NemoChonk-Flash (15.0 GiB), DeepSeek-V4 Pro (9.6 GiB), and DeepSeek-V4.1 Flash (3.1 GiB)." caption="*Figure 2: Persistent state size vs. context length across recent open-weight models.*" align="center" >}}

Architectures like GQA and MLA are pretty clear examples of this: they aim to imitate ordinary MHA by compressing the keys and values, and the factor of compression is deterministic and easy to calculate. This is what I would call "along model dimension" compression, as it compresses each element of the sequence independently. 

Linear attention is a bit more nuanced than this. Yes, it can fit more key-value pairs within the fixed memory state than an equivalently-sized MHA KV cache can, while keeping near identical recall. But that also hits a limit at some point due to interference of keys with high cosine similarity. Thus many modern variants such as KDA (Kimi Delta Attention)[^8] and GDN2[^10] focus on more granular memory control, allowing the model to forget parts of older entries that may no longer be relevant, or skip redundant writes. I will from now on refer to this as "along sequence length" compression, or simply temporal compression.

To demonstrate this ability, I created a "low memory load" modification of MQAR: however long the sequence length, we only use 128 unique keys, and whenever we retrieve, the correct answer is the value associated with the latest occurrence of the key. To make sure we still have long range dependencies, the generator of the MQAR sequences forces a uniform distribution of last occurrence distances, meaning some keys have had their last occurrence in the first 10% of the sequence, while others as recent as a few tokens towards the end of the sequence.

{{< figure src="assets/fig2_mqar_load.png" alt="Comparison between high-load standard MQAR (all 4,096 unique key-value pairs stay live) and low-load latest-value MQAR (128 unique keys overwrite older entries while preserving long-range recall)." caption="*Figure 3: High-load (standard) vs. low-load (latest-value) MQAR.*" align="center" >}}

The difference between the performance of a simple 2-layer model with two KDA heads per layer, each with a state size of 512×128 (key dimension is 4× larger than value dimension) on the low-load variant even at 128K sequence length, where it still works perfectly, versus just 8K at high load, where the model barely passes 50% accuracy can be seen in Table 2. This shows how these architectures truly shine on tasks with high temporal compressibility.

| Task Regime | Context Length | Live Unique Keys | KDA 4× Accuracy |
|---|---:|---:|---:|
| High load (standard MQAR) | 8K | 4,096 | **51.2%** |
| Low load (latest-value) | 8K | 128 | **99.5%** |
| Low load (latest-value) | 32K | 128 | **99.9%** |
| Low load (latest-value) | 64K | 128 | **99.9%** |
| Low load (latest-value) | 128K | 128 | **99.95%** |

*Table 2: Recall accuracy of a 2-layer, 2-head KDA 4× model (512×128 state per head) on 8K high-load vs. 8K–128K low-load latest-value MQAR.*

To sum it up, we have two axes of compression: compressing along model dimension, e.g. GQA and MLA, which lowers the constant factor of state growth with each token, and temporal compression, which actually lets us scale with the number of facts that need to be remembered, rather than blindly by token count.

## How Compressible Are Real Agentic Rollouts?

The natural question that follows is what the relationship between the number of facts that need to be remembered and the sequence length is on real agentic tasks: on the one hand the agent must remember well what has been tried so far so it can reason about future solutions, on the other hand much of the agent's context consists of messy and noisy tool call outputs, so it's plausible that there is some room for discarding.

To measure this, I trained a few models, differing only by attention architecture: MHA, MLA 16× (16× smaller KV cache than MHA), KDA and SDM 9× (9× larger key dimension than KDA). The following recipe was used: each model (~340–375M parameters, 24 layers) is trained on a 500M token mix of Stack-Edu[^11] (70% of the mix, code: Python, Rust, Go, TypeScript) and Atlantic-CC-Sample[^12] (30% of the mix, web text) at 4K sequence length, then a fresh 100M token extension of the same corpus at 16K sequence length, and finally adapted on 360 DeepSWE[^13] coding-agent rollouts (~55.5M input tokens / ~28.2M assistant-only loss tokens, split 50/50 between 4K and 16K windows). Each architecture gets a short 30M/100M token LR sweep before the full run.

I then introduce a new metric by combining the ideas of AgenticBPB[^14] (bits per byte on held-out tool-call argument spans) and LongPPL[^15], by measuring the gain we receive on AgenticBPB by increasing the context window from 256 to 16K, evaluated on 200 spans across 40 held-out rollouts from 10 tasks. To produce a smooth curve showing how this metric deteriorates with stronger temporal compression, I use SnapKV[^16], a token eviction technique, and vary the amount of tokens I keep in the KV cache. I use the chunkwise online variant of SnapKV, meaning we process the incoming context in 1K-sized chunks, and after each chunk we evict tokens such that the desired percentage of tokens seen so far are kept. I separately measure this deterioration on DeepSWE rollouts, and the deterioration of a similar metric (next-token NLL gain when given the full 1K context vs. only the 5-token cue) on a custom RULER MK2[^17]-inspired task: the memory is filled with 1024 unique tokens, and we then ask the model to retrieve the token following some 5-token sequence from the first half of the context. The results are compared in Figure 4. All values are normalized by MHA's long-context gain (256 to 16K AgenticBPB on the left panel, 5 to 1024 NLL on the right).

{{< figure src="assets/fig3_temporal_compressibility.png" alt="Online temporal compressibility comparison between MHA, MLA 16×, KDA, and SDM 9× on DeepSWE AgenticBPB (L=16K) and adversarial dense recall (L=1K)." caption="*Figure 4: Long-context gain retained under online token eviction on DeepSWE AgenticBPB vs. adversarial dense recall.*" align="center" >}}

The comparison makes it obvious that DeepSWE rollouts are in fact more compressible than a dense multikey recall task. At 50% tokens dropped, we can still keep 94% (MHA) to 97% (MLA 16×) of the long-context gain, compared to the purely linear decay we observe on the dense recall task. An interesting fact is that evicting tokens from the softmax attention KV caches based on KDA's $\beta_{\text{global}}$ (evict the tokens to which KDA would apply the weakest write gate) nearly matches SnapKV's performance, suggesting that KDA internally learns a similar technique for soft-discarding tokens. Since fixed-state architectures like KDA and SDM can't vary their state size, we plot them as horizontal lines. More details about the absolute values, as well as the state sizes of each architecture, can be seen in Table 3.

| Model / Eviction | State @ 16K | 256 BPB | 16K BPB | 256→16K Gain | % MHA Gain |
|---|---:|---:|---:|---:|---:|
| MHA (full) | 1,344 MiB | 0.8747 | 0.6955 | −0.1792 | 100.0% |
| MLA 16× (full) | 84.0 MiB | 0.8752 | **0.6895** | **−0.1856** | **103.6%** |
| MLA 16× + SnapKV 50% | 42.7 MiB | 0.8752 | 0.7018 | −0.1733 | 96.7% |
| SDM 9× (`576×64`) | 23.9 MiB | **0.8296** | 0.7134 | −0.1162 | 64.9% |
| MLA 16× + SnapKV 75% | 22.0 MiB | 0.8752 | 0.7294 | −0.1458 | 81.4% |
| MLA 16× + SnapKV 95% | 5.5 MiB | 0.8752 | 0.8067 | −0.0684 | 38.2% |
| KDA (`64×64`) | 3.0 MiB | 0.8673 | 0.7939 | −0.0734 | 41.0% |

*Table 3: Absolute 256- vs. 16K-token AgenticBPB (lower is better) and persistent state size at 16K on the 200-span DeepSWE evaluation set, ordered by state size. All persistent states (KV caches and per-token recurrent states) are evaluated in BF16.*

We can see that the fixed state-size attention variants actually start off stronger. One possible and partial explanation could be that their state size is actually larger than MLA at 256 sequence length. Also interesting is that MHA and MLA perform almost the same at each discard rate, also evident by the previous plot, which means MLA is pretty much a free win. Finally, it's remarkable that at matched state size all variants perform similarly: KDA outperforms MLA 16× discarding 95% of tokens using SnapKV both on BPB gain and absolute BPB, even at a smaller state size, and SDM 9× outperforms MLA 16× at 75% SnapKV eviction rate on absolute BPB, although because of its stronger baseline, it loses out on long context BPB gain.

The overall take is that real agentic rollouts are much more temporally compressible than dense multi-key recall, even when utilizing simple token eviction techniques. The experiment shows there is clear redundancy among the tokens in the agent's history, and raises the question whether future methods can exploit even more of that redundancy, exposing an even more favorable compression-recall curve.

## Conclusion

Throughout this blog, we have shown that linear attention's fixed state is a fundamental limitation to expanding to long sequence lengths, whenever the information that needs to be retained grows with sequence length. Work like SDM enables larger state sizes, but at short sequence lengths a large state size is wasteful. 

We also provide a way to measure temporal compressibility of agentic rollouts by measuring long context gain on AgenticBPB at different rates of KV cache token eviction, and observe that on DeepSWE rollouts, a good percentage of the token history isn't crucial for long-context performance.

While softmax attention provides good state size flexibility, allowing it to grow along with the sequence length, it is also wasteful due to its lack of temporal compression. This can be partly mitigated at the harness level, with compaction or RLM[^18], where the model manages its own state, but both these methods are less granular, require multiple decode steps, and most importantly can also be leveraged together with an attention variant possessing the ability to do temporal compression. However, the comparison of the harness and architecture-level approach, as well as their composability, is left for future work.

The natural conclusion to this is that future attention variants in global layers that desire to use memory effectively will combine ideas from linear (selective remembering and forgetting of information) and softmax (dynamic state size) attention.

## Acknowledgments

This work was done as part of the Prime Intellect research residency. I'm very thankful to Prime Intellect for sponsoring the compute used to run all the experiments, and especially thankful to Elie Bakouch for the continuous support and guidance on this project and to Sebastian Müller for scouting me for the residency. Collaborating with these folks has been an awesome experience! 

[^1]: Neehal Tumma, Noel Loo, and Daniela Rus. *Preconditioned DeltaNet: Curvature-aware Sequence Modeling for Linear Recurrences* (2026). [arXiv:2604.21100](https://arxiv.org/abs/2604.21100).
[^2]: Aakash Lahoti, Kevin Y. Li, Berlin Chen, Caitlin Wang, Aviv Bick, J. Zico Kolter, Tri Dao, and Albert Gu. *Mamba-3: Improved Sequence Modeling using State Space Principles* (2026). [arXiv:2603.15569](https://arxiv.org/abs/2603.15569).
[^3]: Meta. *Muse-Glimmer-1.5-30B* (2026). [Hugging Face](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) ([config.json](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/config.json)).
[^4]: Qwen Team. *Qwen3.6-27B* (2026). [Hugging Face](https://huggingface.co/Qwen/Qwen3.6-27B) ([config.json](https://huggingface.co/Qwen/Qwen3.6-27B/blob/main/config.json)).
[^5]: Songlin Yang, Jan Kautz, and Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule* (2024). [arXiv:2412.06464](https://arxiv.org/abs/2412.06464).
[^6]: Simran Arora, Sabri Eyuboglu, Aman Timalsina, Isys Johnson, Michael Poli, James Zou, Atri Rudra, and Christopher Ré. *Zoology: Measuring and Improving Recall in Efficient Language Models* (2023). [arXiv:2312.04927](https://arxiv.org/abs/2312.04927).
[^7]: Simran Arora, Sabri Eyuboglu, Michael Zhang, Aman Timalsina, Silas Alberti, Dylan Zinsley, James Zou, Atri Rudra, and Christopher Ré. *Simple linear attention language models balance the recall-throughput tradeoff*, Theorem 3.1 (2024). [arXiv:2402.18668](https://arxiv.org/abs/2402.18668).
[^8]: Kimi Team (Yu Zhang et al.). *Kimi Linear: An Expressive, Efficient Attention Architecture* (2025). [arXiv:2510.26692](https://arxiv.org/abs/2510.26692).
[^9]: Loïc Cabannes, Pierre-Emmanuel Mazaré, Gergely Szilvasy, Matthijs Douze, Maria Lomeli, Ilze Amanda Auzina, Justin Carpentier, Gabriel Synnaeve, and Hervé Jégou. *Sparse Delta Memory: Scaling the State of Linear RNNs through Sparsity* (2026). [arXiv:2607.07386](https://arxiv.org/abs/2607.07386).
[^10]: Ali Hatamizadeh, Yejin Choi, and Jan Kautz. *Gated DeltaNet-2: Decoupling Erase and Write in Linear Attention* (2026). [arXiv:2605.22791](https://arxiv.org/abs/2605.22791).
[^11]: HuggingFaceTB. *Stack-Edu*. [Hugging Face](https://huggingface.co/datasets/HuggingFaceTB/stack-edu).
[^12]: Marin Community. *Atlantic-CC-Sample*. [Hugging Face](https://huggingface.co/datasets/marin-community/Atlantic-CC-Sample).
[^13]: Datacurve. *DeepSWE 1.1* (GLM-5.3-Flash `mini-swe-agent` trajectories). [deepswe.datacurve.ai](https://deepswe.datacurve.ai/).
[^14]: Wenhao Chai. *SWE-PreTrain: Solving SWE-bench Tasks with a 22.8M Model* (2026), building on *AgenticPPL: Perplexity (on what?) is intelligence* (2026). [SWE-PreTrain](https://wenhaochai.com/blogs/swe-pretrain.html) · [AgenticPPL](https://wenhaochai.com/blogs/agentic-ppl.html).
[^15]: Lizhe Fang, Yifei Wang, Zhaoyang Liu, Chenheng Zhang, Stefanie Jegelka, Jinyang Gao, Bolin Ding, and Yisen Wang. *What is Wrong with Perplexity for Long-context Language Modeling?* (ICLR 2025). [arXiv:2410.23771](https://arxiv.org/abs/2410.23771).
[^16]: Yuhong Li, Yingbing Huang, Bowen Yang, Bharat Venkitesh, Acyr Locatelli, Hanchen Ye, Tianle Cai, Patrick Lewis, and Deming Chen. *SnapKV: LLM Knows What You are Looking for Before Generation* (2024). [arXiv:2404.14469](https://arxiv.org/abs/2404.14469).
[^17]: Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. *RULER: What's the Real Context Size of Your Long-Context Language Models?* (2024). [arXiv:2404.06654](https://arxiv.org/abs/2404.06654).
[^18]: Alex L. Zhang, Tim Kraska, and Omar Khattab. *Recursive Language Models* (2025). [arXiv:2512.24601](https://arxiv.org/abs/2512.24601).
