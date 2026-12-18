llama-server 参数

## 一、模型加载与设备参数

### `-m / --model`
- 含义：GGUF 模型路径；router 模式可以不填。
- 高低影响：不存在就是报错；路径错误无法启动。
- 配合：和 `-hf`、`--model-url` 是不同加载入口，一般不同时混用覆盖。

### `-ngl / --n-gpu-layers / --gpu-layers`
- 含义：放到 VRAM 的 transformer 层数；数值、`auto`、`all`。
- 低：少量/0 → 更多层走 CPU，慢，省显存；
- 高 / `all`：尽量放 GPU，速度高，但容易爆 VRAM。
- 冲突/配合：
  - 显存不够时，配合 `--fit on` 会自动下调；
  - 和 `--split-mode`、`--tensor-split` 一起做多卡分摊；
  - MoE 模型还有 `--n-cpu-moe` / `--cpu-moe`，把专家留在 CPU，和 ngl 是互补而不是互斥；
  - draft 模型对应 `-ngld / --gpu-layers-draft`，独立控制。

### `-t / --threads`、`-tb / --threads-batch`
- 含义：生成阶段线程 / prompt 批处理线程。
- 太低：CPU 没利用好，prefill、解码慢；
- 太高：超线程争抢、上下文切换开销上升，反而变慢。
- 配合：`--cpu-mask`、`--cpu-range` 亲和绑定；和 GPU offload 不互斥，但如果大量计算已经在 GPU，线程数量收益变小。

### `-c / --ctx-size`
- 含义：上下文窗口 token 数；0 = 使用模型原生上限。
- 低：省 KV 内存，并发更多；长对话截断、丢上下文；
- 高：支持更长记忆，但 KV 缓存占用暴涨；和 `-np`、KV cache type 一起决定最大并发。
- 配合：`--rope-scaling`、`--rope-scale` 用来扩展上下文；如果模型本身不支持超长外推，单纯拉大 `ctx-size` 会降低质量。`--fit` 会在内存紧张时自动压这个值。

### `-np / --parallel`
- 含义：并发 slot 数量（并行序列），`-1` 自动。
- 低：同一时间只能少量请求排队；
- 高：支持更多用户，但总 KV 内存需求上升，容易和 `ctx-size`、cache type 资源冲突。
- 配合：`--cont-batching`（连续批处理）可以提升利用率，不等于更高 `np`。

### `-ctk / --cache-type-k`、`-ctv / --cache-type-v`
- 含义：KV cache 的存储类型（f16、q8_0、q4_0 等）。
- 高精度（f16/bf16）：质量更好，内存大；
- 量化 KV：省显存/内存，代价是轻微质量下降；部分低精度要求 flash attention。
- 冲突：某些后端/flash attention 组合不支持全部 cache type；`--flash-attn` on/off 会影响可用选项。

### `-fa / --flash-attn`
- `on/off/auto`：flash attention。
- 开启：更快、KV 内存更友好；
- 关闭：兼容更老/不支持的后端。
- 冲突：不是所有 cache type、GPU 后端都兼容 flash attention。

### `--split-mode`、`--tensor-split`、`--main-gpu`
- `none`：单卡；`layer`：分层流水；`row`：按行并行；`tensor` 实验性。
- `tensor-split`：多卡权重比例。
- 冲突：`none` 时 `tensor-split` 基本无效；不同 split 模式性能特征不一样，不要混用多种拆分意图。

### `--load-mode`
- `mmap` / `mlock` / `mmap+mlock` / `dio` / auto。
- `mlock`：锁定到内存，避免 swap，但占用内存、需要权限；
- `mmap`：延迟加载，启动快；压力大时可能换页变慢。

## 二、采样生成参数

### `--temperature`
- 控制分布平滑程度；0 附近接近贪心确定输出；越高越随机、发散。
- 低：稳定、可复现、适合代码/事实；
- 高：创意、多样性强，更容易胡言乱语。
- 优先级：如果开启 `mirostat`，它会接管熵控制，传统 top-p/top-k 会被绕过（文档明确：Mirostat 开启时 top-k、nucleus、typical 被忽略）。

### `--top-k`
- 保留概率最高的 k 个 token；0 关闭。
- 小 k：候选池窄，输出保守；
- 大 k：候选多，可能引入低概率垃圾 token；常配合 top-p 一起过滤。

### `--top-p`
- 核采样：累积概率到 p 为止；1.0 关闭。
- 低 p：只取高概率头部，更确定；
- 高 p：允许更多长尾候选。

### `--min-p`
- 相对概率阈值：token 概率必须 ≥ `min-p * max_logit`；0 关闭。
- 防止选一个概率不算低但明显比第一名弱很多的 token。

### `--typical-p`
- locally typical sampling；1.0 关闭。倾向保留和整体分布信息匹配的 token，不是单纯概率高。

### `--mirostat`、`mirostat-ent`、`mirostat-lr`
- Mirostat 是自适应熵控制；1 = v1，2 = v2，0 关闭。
- `mirostat-ent`：目标熵；高 = 更发散；`mirostat-lr` 调整收敛速度。
- 关键冲突：开启 Mirostat 后，默认流程不再走 top-k / top-p / typical 那套过滤链（取决于 samplers 顺序）。

### 重复惩罚：`repeat-penalty`、`presence-penalty`、`frequency-penalty`、`repeat-last-n`
- `repeat-penalty`：对重复序列整体惩罚；
- `presence`：只要出现过就加分惩罚；
- `frequency`：出现次数越多惩罚越强；
- `repeat-last-n`：只看最近 N 个 token。
- 太高：容易断句、破坏合理重复（列表、模板）；太低容易循环、复读。
- DRY 是另一套重复抑制（`dry-multiplier` 等），属于额外采样器，可以和传统惩罚叠加，但没必要同时开很重。

### `--samplers` / `sampling-seq`
- 定义采样器执行顺序。顺序很重要：前面过滤后的分布传给后面。所以不是简单“同时生效”，而是流水线。

### `--n-predict / -n`
- 最大生成 token；`-1` 无上限。
- 太大：无限生成、超时、资源占住；太小截断回答。

### `--grammar` / `--json-schema`
- 约束输出格式（BNF、JSON Schema）。
- 强约束会覆盖自然采样随机性，适合结构化输出；和自由创作场景冲突。

### `--seed`
- 固定随机种子；`-1` 随机。固定 seed + greedy/低 temp 更容易复现；高 temp 下依然有差异。

## 三、上下文、KV、缓存与并发参数

### `--kv-offload`
- KV cache 卸载到主机内存；开启可以救显存，代价是速度下降。

### `--cache-ram`、`--kv-unified`
- 统一 KV、缓存上限，用于 prompt 缓存复用。
- `--cache-prompt`：开启 prompt 前缀缓存，提升多轮/相同 system prompt 的吞吐；消耗内存换速度。

### `--context-shift`
- 无限生成时滑动上下文窗口；避免 KV 无限膨胀，但会丢掉远端历史。

## 四、服务器网络与控制参数

### `--host`、`--port`
- 绑定地址端口；`0.0.0.0` 对外，`127.0.0.1` 本地。
- 冲突：端口占用时启动失败。

### `--api-key`
- 鉴权；多 key 逗号分隔。

### `--threads-http`
- HTTP 接收线程，和推理线程不是一回事。

### `--cont-batching`
- 连续批处理，提升 GPU 利用率；默认开启。
- 不是互斥，但如果模型/backend 不支持，可能要关掉。

## 五、多模态、speculative、LoRA 等扩展

### `--spec-type`、`--model-draft`
- 推测解码：draft 小模型提前预测，主模型校验。
- 提升吞吐，但要额外加载 draft 模型，占用内存；`spec-type none` 关闭。

### `--lora`、`--lora-scaled`
- 加载 LoRA；可以多个。和基础模型一起生效；scale 太高会覆盖底座能力。

### `--mmproj`
- 多模态投影器；vision 模型专用。

## 六、参数之间的关系总表（冲突/叠加/覆盖）

### 1. 互斥或接管类
- `mirostat > 传统 top-k/top-p/typical`：Mirostat 开启时按文档说明，这些采样器被忽略（取决于 samplers 序列）；
- 结构化约束（grammar/json-schema）会强制限制 token，和高随机采样叠加后依然受语法约束；
- `--split-mode none` 时多卡 split 参数无效；
- router 模式（不指定 `-m`）和单模型模式互斥。

### 2. 资源挤压冲突（最常见）
- `ctx-size` 高 + `np` 高 + 高精度 KV + 大模型 + 高 ngl：极易爆显存；
- `--fit on` 是自动协调器：会尝试下调一些参数适配内存；`--fit off` 由用户全权负责；
- flash attention + 某些低精度 KV + 老旧后端：组合不支持，会报错或自动回退。

### 3. 叠加协同（不是冲突）
- `temperature + top-p + top-k + min-p`：常见流水线；先缩放分布，再按规则裁剪；
- `repeat-penalty + DRY`：两层防重复，叠加容易过度；
- `prompt cache + continuous batching`：一起提升服务吞吐；
- `ngl + kv-offload`：权重放 GPU、KV 放内存，折中方案。

### 4. 启动参数 vs 请求参数
- OpenAI 兼容 API 里，单次请求的 `temperature`、`top_p`、`max_tokens` 等可以覆盖服务端启动采样参数；这是“覆盖”不是参数冲突。

## 七、快速调参思路
1. 先保证模型、ngl、ctx-size、cache type 适合显存；
2. 并发由 `np` + 连续批处理 + prompt cache 调；
3. 输出风格优先调 `temperature`，再配合 top-p/min-p；
4. 防重复不要同时把 repeat-penalty 和 DRY 都拉很高；
5. 需要稳定结构用 grammar/json-schema；需要高吞吐考虑 speculative decoding。 