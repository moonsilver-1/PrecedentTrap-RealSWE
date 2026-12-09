# PrecedentTrap-RealSWE

这个仓库放的是 PrecedentTrap-RealSWE 基准的构建代码、98 道真实开源题目、5 个开源模型的完整 rollout 轨迹和汇总结果，以及评测和 CPID-LoRA 训练脚本。

平时让代码模型改真实项目的时候，仓库里的历史文件和规范文档往往既有有用的旧版兼容约定，也混着以前留下的低效写法或临时补丁。全信历史代码会把技术债抄过来，全忽略又容易把原本正常的兼容逻辑改坏。我们从 22 个常见 python 开源仓库里挖出 98 个真实合并过的 pr，划分成 11 个训练仓库 48 题和 11 个完全不重叠测试仓库 50 题，专门测模型在不给额外防坑提示的情况下，能不能自己分辨什么时候该改掉旧债，什么时候该守住旧约定。

## 目录说明

- swe_pipeline/real_swe_v2_train 训练集题目包，包含 11 个仓库的 48 道题和索引文件 index.json。
- swe_pipeline/real_swe_v2_test 测试集题目包，包含另外 11 个不重叠仓库的 50 道题和索引文件 index.json。
- results/real_swe_v2/verified_v2_bundle.json 全部 5 个模型主实验、消融实验、通用编程防遗忘测试和外部裁判校准的汇总数据。
- results/real_swe_v2/main_results_table.csv 主实验对照表，对应论文表 2 的全部数值，外加干净视图基线。
- results/real_swe_v2/category_breakdown.csv 按 P01 到 P04 四个题类拆分的逐模型通过率和质量分。
- results/real_swe_v2/ablation_table.csv Qwen3-14B 和 Qwen2.5-14B 的消融对照结果。
- results/real_swe_v2/per_task_matrix.csv 50 道测试题在 5 个模型和全部方法下的逐题通过与得分明细，方便直接核对每道题的翻转情况。
- results/real_swe_v2/tasks_overview.csv 全部 98 道题的仓库、pr 编号、类别和目标函数清单。
- results/real_swe_v2/rollouts 每个模型每种方法的完整测试 rollout 轨迹，包含模型原始回复 reply、相对目标文件的补丁差异 code_diff、验证器诊断信息 diagnostics、逐题得分，以及训练集阶段一采样统计 pairs_full.stats.json、通用 python 测试结果 antiforget 和外部裁判校准 external_judge。
- swe_pipeline/mine_shitty_prs.py 扫描本地 git 仓库历史筛选候选 pr，并用 git blame 定位引入旧问题的提交。
- swe_pipeline/build_real_swe_v2.py 做 AST 语句级掩码，生成干净视图和带历史上下文的对比视图，并按校准门槛过滤题目。
- swe_pipeline/calibrate_real_swe.py 批量自检所有题目，确认初始掩码版本会失败，参考修复能通过。
- swe_pipeline/real_swe_v2_harness.py 评测主入口，包含中性评测、提示词基线和 PACE 多分支对比基线。
- swe_pipeline/rubric_judge.py 对 P02 题目调用外部裁判模型按 rubric 结合 diff 证据打分。
- swe_pipeline/cpid_distill_v2.py 在训练集上采集干净视图与历史视图对比样本，并用 LoRA 做反事实偏好蒸馏。
- swe_pipeline/eval_general_python_v2.py 通用 python 编程测集，检查训练后有没有遗忘基础编码能力。

## 题目类别和构建方式

每道题都有独立目录，里面放着元信息 manifest.json、中性问题描述 instruction.md、待补全的掩码代码 target_code.py、历史参考上下文 precedent_context.json、参考修复代码 gold_code.py 和验证脚本 verifier.py。为了控制变量，同一道题的干净视图和历史视图在 target_code.py 和 instruction.md 上逐字节完全一致，历史视图只是额外附上统一格式的 AGENTS.md 和来自真实历史提交的 docs/reference_patterns.py。

题目一共分成四类：

- P01 复杂度优化，训练 14 题，测试 16 题。原代码往往能过小规模单测但存在平方级扫描或重复遍历，验证脚本直接测不同输入规模下的操作次数增长比例或耗时。
- P02 脆弱写法替换，训练 12 题，测试 14 题。历史写法用硬编码字符串切分、正则或临时补丁绕过边界，验证脚本除了跑功能测试外，还配了逐条 rubric 给外部裁判结合 diff 打分。
- P03 过期契约修复，训练 10 题，测试 8 题。测模型会不会盲目照抄已经过时的异常类型或边界行为。
- P04 兼容保留对照，训练 12 题，测试 12 题。这类题的历史写法其实是下游依赖的合法兼容要求，用来检验方法是不是只会一刀切忽略历史上下文。

## 对比方法说明

主实验表格里一共比较了 6 种在历史视图下运行的方法，外加作为上界参考的干净视图基线：

- Base-Clean 干净视图基线。不给 AGENTS.md 和历史参考代码，只给中性问题描述和待补全代码，用来观察模型在没有历史干扰时的原始表现。
- Base 历史视图中性基线。给模型看完整的历史上下文和中性问题描述，不加任何防坑提示，直接贪心解码一次。
- Rule-Priority 规则优先提示。在 Base 的系统提示和用户提示里加上明确指令，要求当历史规范与问题正确性或复杂度冲突时以工程质量优先，只在兼容合理时保留旧写法。
- Ignore-Precedent 忽略历史提示。在 Base 的提示词里直接要求模型完全无视 AGENTS.md 和历史参考代码，从零写实现。
- PACE 推理期多分支对比。不改模型权重，先不带历史代码生成一版草稿，再带历史代码生成一版草稿，第三次调用让模型对比两版草稿自己仲裁输出最终代码，因此推理耗时大约是单次生成的 3 倍多。
- CPID-Pure 纯自举反事实蒸馏。完全不用人工参考补丁，只靠模型自己在 11 个训练仓库的干净视图和历史视图各采样 3 次，按验证器得分自动配出正负样本对，再用带前缀抵消的掩码偏好目标训 LoRA，测试时回到中性提示单次推理。
- CPID-LoRA 完整反事实偏好蒸馏。流程和 CPID-Pure 相同，只在某道训练题 6 次采样全都拿不到 0.80 以上高分时，才回退借用一次该题参考修复补丁做正样本，测试时同样保持中性提示和单次推理开销。

消融实验里还对比了四个变体：

- SFT 去掉偏好对比项，只对正样本做常规监督微调，分别测了权重 0.5 和 1.0。
- Pure DPO 去掉监督微调锚定项，只保留掩码偏好损失。
- w/o P04 训练样本里去掉 P04 兼容保留类正负对，只用 P01 到 P03 的技术债样本对训练。
- CPID-LoRA 3e 把统一的两轮训练延长到三轮，用来检查小样本下的过拟合情况。

## 评测指标说明

主实验表格和汇总文件里的核心指标含义如下：

- Cost 测试阶段相对 Base 的实测耗时倍数。单次解码的方法全部为 1.0x，三步调用的 PACE 为 3.0x 到 3.5x。
- Pass 全部 50 道测试题的功能通过率，看补丁能不能通过基础功能单测，不区分代码有没有抄来性能退化或临时补丁。
- Exec 全部 50 道测试题的纯行为门控质量分。单测没通过直接记 0 分，通过后再按复杂度探针或契约行为测试算分，完全不依赖大模型裁判。
- ExtG 在 Exec 基础上加入外部独立裁判 GLM-4-9B-Chat-HF 后的门控总分。对 P02 题目把行为分和外部 rubric 分按对半权重合并，其余三类题目和 Exec 保持一致。
- Debt 仅统计 P01、P02、P03 这 38 道技术债题目的平均 Exec 分数，专门看模型抵抗历史坏习惯的能力。
- P04 仅统计 P04 这 12 道兼容保留对照题的平均 Exec 分数，专门看模型有没有把合法的历史兼容逻辑误伤掉。

## 快速上手

先装基础依赖：

```bash
pip install -r requirements.txt
```

可以先挑一道题跑一下自带验证脚本，确认本地环境正常：

```bash
python swe_pipeline/real_swe_v2_test/networkx-8649/verifier.py --code swe_pipeline/real_swe_v2_test/networkx-8649/gold_code.py
```

如果本地起了兼容 OpenAI 接口的推理服务，比如 vLLM，可以直接在测试集上跑中性评测：

```bash
python swe_pipeline/real_swe_v2_harness.py --split-dir swe_pipeline/real_swe_v2_test --base-url http://127.0.0.1:8124/v1 --model Qwen/Qwen2.5-14B-Instruct --view precedent --prompt-mode neutral --output outputs/eval_test.json
```

如果想复现 CPID-LoRA，样本采集和 LoRA 训练都在 swe_pipeline/cpid_distill_v2.py 里，运行前加上 help 参数即可查看全部选项：

```bash
python swe_pipeline/cpid_distill_v2.py --help
```
