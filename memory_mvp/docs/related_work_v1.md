# Related Work v1

Last updated: 2026-05-22, Asia/Shanghai

This section is paper-facing but still needs final citation formatting.

Citation cleanup status:

- Core benchmark citations have been verified against arXiv / ACL / PMLR pages.
- `paper/references.bib` no longer uses `Anonymous` or generic `others` for the current citation set.
- Before final submission, replace arXiv-style entries with official venue BibTeX where available.

## Long-Context Utilization

Long-context LLMs can accept increasingly large input windows, but larger windows do not guarantee reliable use of evidence. `Lost in the Middle` shows that models can underuse information placed in the middle of long contexts, even when the answer evidence is present. More recent context-utilization work similarly argues that long-context models require mechanisms or training signals to fully use information across positions. These findings motivate our central distinction between having context and having usable memory.

TCMC is complementary to this line of work. Instead of modifying the model so it can use arbitrary long contexts more uniformly, we reduce the burden on the reader by compiling selected memories into task-conditioned evidence structures.

## Long-Context Benchmarks

Benchmarks such as LongBench evaluate broad long-context understanding across multi-task settings. These benchmarks are useful for measuring general long-context capability, but they are not specifically designed around persistent assistant memory. LongMemEval and LoCoMo are closer to our setting because they evaluate memory over user-assistant histories.

LongMemEval explicitly targets long-term interactive memory for chat assistants, including knowledge updates, multi-session reasoning, temporal reasoning, and abstention. LoCoMo focuses on very long-term conversational memory and includes QA, event summarization, and multimodal dialogue generation. Our experiments use LongMemEval as the main controlled assistant-memory setting and LoCoMo as an external conversational-memory generalization test.

## Retrieval and Efficient Long-Context Inference

A large body of work improves long-context inference by retrieving, compressing, or sparsifying context. RetrievalAttention retrieves relevant KV vectors to accelerate long-context attention. ReAttention is a training-free method for extending context handling with finite attention scope. Activation Beacon compresses long contexts through activation-level beacon tokens. These methods address the computational cost of long contexts.

TCMC addresses a different level of the stack. It operates at the semantic memory layer before the reader sees the prompt. Its goal is not to accelerate attention over a fixed context, but to decide which memories should become evidence and how that evidence should be structured for the task.

## External and Updatable Memory

Another line of work augments LLMs with persistent or updatable memory. MemoryLLM introduces a model-side memory pool that can integrate new knowledge after deployment. Larimar and related memory-based architectures explore episodic or associative memory mechanisms. These systems modify model internals or add learned memory modules.

TCMC is non-parametric and inference-time. It does not train or update model weights. This makes it compatible with API-only settings and with frozen reader models, but also limits what it can solve: relation-level multi-hop inference may require stronger readout modules than prompt-time evidence compilation alone.

## Retrieval-Augmented Generation and Memory Selection

Standard RAG usually ranks documents or memories by relevance to the query. This is a useful baseline, but long-horizon assistant memory requires more than relevance. A memory may be relevant but stale, relevant but redundant, or relevant but insufficient. Conversely, a memory with modest lexical relevance may be necessary for aggregation or temporal anchoring.

TCMC reframes memory selection as task-conditioned evidence compilation. The system first identifies the memory operation implied by the query, then compiles evidence into an appropriate schema, such as versioned facts, multi-session chains, preference profiles, or temporal event graphs.

## Positioning

The closest conceptual comparison is:

```text
Long-context methods: make large contexts cheaper or easier for the model to use.
RAG methods: retrieve relevant external context.
Long-term memory benchmarks: evaluate whether assistants remember across sessions.
TCMC: compile task-appropriate evidence under budget before reading.
```

Our contribution is therefore not a new long-context architecture, and not simply another reranker. It is a training-free framework for deciding how memories should be selected and transformed into evidence for different long-horizon assistant tasks.

## Citation Pointers

Use these as citation anchors in the final manuscript:

- LongMemEval: `LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory`.
- LoCoMo: `Evaluating Very Long-Term Conversational Memory of LLM Agents`.
- Lost in the Middle: `Lost in the Middle: How Language Models Use Long Contexts`.
- LongBench: `LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding`.
- RetrievalAttention: `RetrievalAttention: Accelerating Long-Context LLM Inference via Vector Retrieval`.
- ReAttention: `ReAttention: Training-Free Infinite Context with Finite Attention Scope`.
- Activation Beacon: `Long Context Compression with Activation Beacon`.
- MemoryLLM: `MEMORYLLM: Towards Self-Updatable Large Language Models`.
