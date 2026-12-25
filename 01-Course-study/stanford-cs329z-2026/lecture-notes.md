## Lecture 3 RAG Explained: From BM25 to Agentic RAG
1. BM25 (TF-IDF based), DPR (Dense Passage Retrieval; dense embedding based)...
	1. DPR training: contrastive loss with in-batch negatives + *BM25 hard negatives* (non-relevant documents that share high keyword overlap with a search query,)
2. Hybrid search and rank fusion
	1. Why hybrid: BM25 misses paraphrase, DPR misses rare literals (e.g., error codes, product IDs)
	2. Reciprocal rank fusion
3. retrieval metrics: Hit@k, nDCG@k, MRR@k...
	1. Accuracy@k $\equiv$ Hit@k: whether at least one relevant doc appears in top k, while Precision@k counts how many.
4. Retrievers comparison
	1. Options (b) and (c) are token-on-token, much slower. Doc embedding in (c) cannot even be pre-computed.![[Pasted image 20261217073123.png|800]]
	2. ![[Pasted image 20261217073207.png]]
5. Failure modes
	1. Retrieval-side: recall ceiling, permission leak (content shouldn't be searched)
	2. Generator-side: lost in the middle, distraction, evidence conflicts
	3. Loop-side (R+G): compounding error, *prompt injection*

## Lecture 4 How AI Agents Use Tools: Function Calling & MCP
1. Change the model to fit the tools: every new API means another training (obsolete)
	1. Toolformer, ToolkenGPT, Gorilla etc
2. *Change how the tools are described so any model can use them.*	![[Pasted image 20261217163156.png|800]]
## Lecture 5 AI Agent Frameworks Explained
### High level
1. Went over popular frameworks for workflow and agent
2. Showed dimensions in agent design
3. Temporal as the example for observability
4. Best practices
### Notes
1. Engineering AI systems three core components: Data, system, evals
2. *Agency spectrum: model => workflows => agents*
	1. Models: user interacts with model API directly
	2. Workflows: model interaction abstracted away, but orchestration is still predefined (scripts).
	3. Agents: model controls the flow of work. 
	4. ![[Pasted image 20261218060939.png]]
3. Reliability and observability of the agents: best practices and tools from software engineering into *agent engineering*.
	1. Frameworks: *Temporal*, Langfuse, mlflow...
4. Best practices for building agents #TODO 
	1. Do you really need an agent, or a workflow would suffice?
	2. Start simple; justify every added complexity
	3. Eval

### Reference
1. [Scaling Managed Agents: Decoupling the brain from the hands](https://www.anthropic.com/research/managed-agents)
	1. A good read. The design of the meta-harness for "programs as yet unthought of" . I.e., "opinionated about the shape of these interfaces, not about what runs behind them."

## Lecture 6 AI Agent Design Patterns: ReAct, CodeAct & More
### High level
1. workflow design patterns, five of them (skimmed)
2. Agent design patterns
### Notes
1. workflow patterns
	1. prompt chaining, routing, parallelization, orchestrator-workers, evaluator-optimizer
2. Agent design
	1. ![[Pasted image 20261218154138.png|600]]
3. Agent: reasoning/acting design patterns
	1. ReAct: interleaved reasoning, action, observation — adaptive, the default loop 
	2. Reflexion: verbal self-reflection stored across trials; now absorbed into reasoning models 
	3. CodeAct: code as the action space — composability and control flow for free, needs a sandbox 
	4. ReWOO/LLMCompiler: plan all calls upfront, then execute (LLMCompiler: as a parallel DAG) — cheap but non-adaptive; fits known-structure subroutines
4. Agent: context design patterns
	1. why: so many information, we need to make sure the right info gets into the finite context window
	2. principles: 
		1. Focus 
		2. Continuity: requirements, goals, constraints, progress etc. Practically also means preserving the KV Cache (no pre-pending)
	3. patterns
		1. compaction
		2. observation masking: observation takes up majority of memory
5. Pi: minimalist agent