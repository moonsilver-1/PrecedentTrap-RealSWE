# PrecedentTrap-RealSWE

这个仓库放的是 PrecedentTrap-RealSWE 基准的构建代码、98 道真实开源题目、评测脚本以及 CPID-LoRA 训练代码。

平时让代码模型改真实项目的时候，仓库里的历史文件和规范文档往往既有有用的旧版兼容约定，也混着以前留下的低效写法或临时补丁。全信历史代码会把技术债抄过来，全忽略又容易把原本正常的兼容逻辑改坏。我们从 22 个常见 Python 开源仓库里挖出 98 个真实合并过的 PR，专门测模型在不给额外防坑提示的情况下，能不能自己分辨什么时候该改掉旧债，什么时候该守住旧约定。

## 目录结构

- swe_pipeline/mine_shitty_prs.py 扫描本地 git 仓库历史，按关键词和 diff 特征筛选候选 PR，再用 git blame 找当年引入旧问题的提交。
- swe_pipeline/build_real_swe_v2.py 做 AST 语句级掩码，生成干净视图和带历史上下文的对比视图，并按通过门控规则筛选最终题目。
- swe_pipeline/calibrate_real_swe.py 对题目批量跑自检，确认初始掩码版本会失败，参考补丁能通过。
- swe_pipeline/real_swe_v2_train 训练集，包含 11 个仓库的 48 道题和索引文件 index.json。
- swe_pipeline/real_swe_v2_test 测试集，包含另外 11 个完全不重叠仓库的 50 道题和索引文件 index.json。
- swe_pipeline/real_swe_v2_harness.py 评测入口，支持不带额外提示的中性评测，也包含提示词基线和 PACE 多分支对比基线。
- swe_pipeline/rubric_judge.py 针对部分难以单靠单测判断的题目，调用外部裁判模型按 rubric 打分。
- swe_pipeline/cpid_distill_v2.py 采集干净视图和历史视图的对比样本，再用 LoRA 做反事实偏好蒸馏，也支持零人工参考补丁的纯自举版本。
- swe_pipeline/eval_general_python_v2.py 通用 Python 编程测试集，用来检查微调后模型有没有遗忘基础编码能力。
- results/real_swe_v2/verified_v2_bundle.json 5 个开源模型在测试集上的汇总结果。

## 题目是怎么构建的

每道题都在 swe_pipeline/real_swe_v2_train 或 swe_pipeline/real_swe_v2_test 下有一个独立目录，里面放着原始信息 manifest.json、中性问题描述 instruction.md、待补全的掩码代码 target_code.py、历史参考上下文 precedent_context.json、参考修复代码 gold_code.py 和验证脚本 verifier.py。

题目一共分成四类：

- P01 复杂度优化，比如原来是平方级扫描的图算法或循环，验证脚本会直接测不同输入规模下的操作次数增长或者真实耗时。
- P02 脆弱写法替换，比如以前用硬编码字符串切分或正则凑合处理边界，除了功能测试外，还配了逐条 rubric 让外部模型结合 diff 打分。
- P03 过期契约修复，测试模型会不会照抄已经过时的异常或边界逻辑。
- P04 兼容保留对照，这类题目里的历史写法其实是不能破坏的旧版兼容要求，用来防止模型靠一刀切忽略上下文来刷分。

最后打分看两个数。一个是功能通过率，看补丁能不能跑通基础测试。另一个是在通过前提下算质量分，功能没过直接记 0 分，通过之后再按复杂度探针或 rubric 算分。

## 快速上手

先装基础依赖：

```bash
pip install -r requirements.txt
```

可以先挑一道题跑一下自带的验证脚本，确认本地环境没问题：

```bash
python swe_pipeline/real_swe_v2_test/networkx-8649/verifier.py --code swe_pipeline/real_swe_v2_test/networkx-8649/gold_code.py
```

如果本地或局域网起了兼容 OpenAI 接口的推理服务，比如 vLLM，可以直接在测试集上跑中性评测：

```bash
python swe_pipeline/real_swe_v2_harness.py   --split-dir swe_pipeline/real_swe_v2_test   --base-url http://127.0.0.1:8124/v1   --model Qwen/Qwen2.5-14B-Instruct   --view precedent   --prompt-mode neutral   --output outputs/eval_test.json
```

如果想复现 CPID-LoRA，第一步先在训练集上采集对比样本，第二步再训 LoRA 权重。两步都在 swe_pipeline/cpid_distill_v2.py 里，运行前用 help 参数可以看到全部选项：

```bash
python swe_pipeline/cpid_distill_v2.py --help
```

## 说明

这套实现目前是单文件 AST 掩码加独立验证脚本的轻量形态，方便多模型快速迭代和做严格对照实验。历史参考代码直接取自真实 git 提交，外面包了一层统一格式的 AGENTS.md 模板，这样四类题目在文本格式上保持一致，不会泄露该覆盖还是该保留的线索。
