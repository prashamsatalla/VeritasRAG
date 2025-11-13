# 🛡️ VeritasRAG - Truth-Verified Retrieval-Augmented Generation
[![Python 3.11](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Docker](https://img.shields.io/badge/docker-ready-brightgreen.svg)](https://www.docker.com/)

> *"Veritas" (Latin for "truth") - A production-ready RAG system that verifies every answer before presenting it to users.*

**VeritasRAG** transforms the traditional RAG paradigm by introducing **automatic fact-checking** and **self-correction** mechanisms. Unlike conventional RAG systems that simply retrieve and generate, VeritasRAG ensures accuracy through multi-stage verification.

### The Paradigm Shift

**Traditional RAG:**
```
Query → Retrieve → Generate → Output ❌ (Hope it's accurate)
```

**VeritasRAG:**
```
Query → Query Rewrite → Advanced Retrieval → Generate → Fact-Check → ✅ Verified Output
                                                            ↓
                                                    Score < 0.8?
                                                            ↓
                                                    🔄 Auto-Retry
```
### What Makes It Unique

1. **Query Rewriting** - Multi-strategy query expansion and reformulation
2. **Advanced Retrieval** - Hybrid search combining dense, sparse, and semantic retrieval
3. **Three-Agent Architecture** - Specialized agents with clear responsibilities
4. **LLM-as-a-Judge** - Intelligent relevance scoring beyond vectors
5. **Self-Correcting Loop** - Automatic retry on low quality scores
6. **BEIR Evaluation** - Standardized benchmarking on academic datasets
7. **Multi-Dimensional Scoring** - 5 quality metrics, not just pass/fail
8. **Full Transparency** - Complete source provenance and reasoning

## License
This project is licensed under the [MIT License](./LICENSE).
