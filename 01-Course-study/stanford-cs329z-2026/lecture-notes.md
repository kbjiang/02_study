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
1. Engineering AI systems three core components: Data, system, evals
2. Agency spectrum: model => workflows => agents
	1. workflows: an abstraction on top of models, but flow is still determined by script. E.g., DSPy, LangGraph...
	2. agents: model decides the flow.
3. also frameworks dedicated to reliability and observability of the agents
	1. Temporal, Langfuse, mlflow...