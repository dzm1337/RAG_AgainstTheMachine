*This project has been created as part of the 42 curriculum by dde-paul.*

# RAG against the machine

## Description

A Retrieval-Augmented Generation system that answers questions about the
[vLLM](https://github.com/vllm-project/vllm) codebase.

The pipeline has four stages:

1. **Indexing** — read every useful file from the corpus, split it into
   chunks, and persist a lexical index on disk.
2. **Retrieval** — given a question, score every chunk with BM25 and return
   the top-k source locations (file path + character range).
3. **Augmenting** — read the retrieved spans back from the corpus and pack
   them into the model's context window.
4. **Generation** — hand that context to `Qwen/Qwen3-0.6B` and produce a
   grounded natural-language answer.

Retrieval quality is measured with recall@k against a ground-truth dataset.

## System architecture

```
data/raw/                        the vLLM corpus (provided, not committed)
   │
   ▼  src/chunking.py            two chunking strategies (Python / Markdown)
list[Chunk]
   │
   ▼  src/indexing.py            build_index → CSR inverted index
data/processed/                  postings.npz + vocab.json + sources.json
   │
   ▼  src/indexing.py            bm25(query) → ranked list[MinimalSource]
list[MinimalSource]
   │
   ├─▶ src/evaluation.py         recall_at_k against AnsweredQuestions
   │
   ▼  src/generation.py          build_prompt + Qwen/Qwen3-0.6B
answer: str
```

| File | Responsibility |
|---|---|
| `src/cli.py` | Python Fire commands; input validation and file I/O |
| `src/chunking.py` | turn raw files into `Chunk` objects |
| `src/indexing.py` | build / persist / query the BM25 index |
| `src/generation.py` | prompt construction and answer generation |
| `src/evaluation.py` | recall@k metric (for local iteration only) |
| `src/models.py` | pydantic models exchanged between stages |
| `src/__main__.py` | wires the commands into `python -m src` |

The stages only communicate through the pydantic models in `src/models.py`,
so each one can be run and tested on its own.

## Chunking strategy

A Python file and a Markdown page do not break apart the same way, so the
corpus is chunked with two dedicated strategies (`src/chunking.py`). Both
are bounded by `--max_chunk_size` (default **2000** characters — the
moulinette rejects any source longer than that) with a **12 %** overlap
between consecutive windows.

**Python (`.py`)** — the file is parsed with the `ast` module and split
into *semantic units*: every function, class and the module-level code
between them. Decorators and the comment block immediately above a
definition are kept with it. A class larger than the budget is recursed
into method by method. Every character of the file lands in exactly one
unit, so module constants and comments are never dropped. If the file does
not parse, it falls back to fixed-size windows rather than being skipped.

**Markdown / text (`.md`, `.txt`, `.rst`)** — the document is cut on its
header hierarchy (`#`, `##`, …), descending one level at a time while a
section is still oversized. Headers inside fenced code blocks are ignored
so a `# pip install …` line is not treated as a section boundary. Tiny
sections are merged into their neighbour. A file with no headers is kept
as a single section and then window-split.

**Indexing text.** Each chunk is indexed not on its raw text alone but on
`index_text`: the file path, the header breadcrumb / enclosing
`Class.method`, and the first line of the docstring, prepended to the body.
Questions rarely use the same words as the code; the breadcrumb and
identifiers give BM25 a second surface to match on.

## Retrieval method

**Lexical, BM25** (`k1 = 1.2`, `b = 0.75`).

The index is a **CSR (Compressed Sparse Row) inverted index**: postings are
sorted by term id so each term's `(doc_id, tf)` block is contiguous and
`idxptr` only stores where each block starts. `idf` and document lengths
are precomputed at build time. A query is tokenised the same way as the
corpus, each term's postings are looked up, and the BM25 contributions are
accumulated into a score vector with vectorised NumPy. The chunks are
ranked by score and the top-k are returned as `MinimalSource` (file path +
character span).

**Tokenisation.** Text is lower-cased and split on `[A-Za-z0-9_]+`.
Identifiers are additionally split into their parts
(`LoRAAdapter → lora, lo, ra, adapter`) and both the whole token and the
parts are indexed, so a query can match either `LoRAAdapter` verbatim or
the word "adapter".

**Degenerate inputs.** Empty query, `k = 0`, unknown terms, a missing index
and malformed JSON are all handled without a traceback.

## Instructions

Requires **Python 3.10+** and [**uv**](https://docs.astral.sh/uv/).

```bash
make install          # uv sync
```

Place the provided corpus under `data/raw/` and the question datasets under
`data/datasets/UnansweredQuestions/` and `data/datasets/AnsweredQuestions/`.

```bash
make lint             # flake8 . && mypy . <flags>
make index            # chunk data/raw/ → data/processed/
make pipeline         # index + search_dataset + evaluate (docs)
make evaluate-all     # recall for both docs and code
```

Every command is also available directly:

```bash
uv run python -m src <command> [options]
```

## Example usage

```bash
# build the index once
uv run python -m src index --max_chunk_size 2000

# single query
uv run python -m src search "How do I serve a LoRA adapter with the OpenAI server?" --k 5

# whole dataset → StudentSearchResults JSON
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions

# recall@k for your own iteration
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# grounded answer for one question
uv run python -m src answer "What is paged attention?" --k 5

# answers for a whole search-results file → StudentSearchResultsAndAnswer JSON
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

## Performance analysis

**Recall@k** on the public datasets (`data/datasets/AnsweredQuestions/`),
`max_chunk_size = 2000`:

| Dataset | R@1 | R@3 | R@5 | R@10 | Threshold (R@5) |
|---|---|---|---|---|---|
| docs | 0.63 | 0.79 | **0.81** | 0.86 | ≥ 0.80 |
| code | 0.61 | 0.82 | **0.85** | 0.92 | ≥ 0.50 |

Both datasets clear the required recall@5. The corpus produces roughly
**24 700 chunks** over **~60 000 terms** — about twice the reference figure,
because `tests/` and `benchmarks/` are indexed alongside `docs/` and the
package source.

The weak spot is low-k on docs (R@1 = 0.63): the right chunk is almost
always in the top-10 (R@10 = 0.86) but not always in the top-3. This is a
ranking limitation of pure lexical retrieval on paraphrased questions.

**Speed** (reproduce with `time make index` and `time make search-dataset`):

- Indexing the whole corpus: well under the 5-minute limit.
- Retrieval: well under the 90 s / 200-questions limit (BM25 scoring is a
  vectorised NumPy pass over the score vector; no model is loaded).

## Design decisions

- **BM25 over TF-IDF.** BM25's term-frequency saturation and length
  normalisation handle the mix of short config snippets and long prose
  sections in the corpus better than raw TF-IDF.
- **CSR arrays, not a `dict` of postings lists.** The index is built once
  and queried many times; contiguous NumPy arrays keep scoring vectorised
  and the on-disk format is a single `.npz`.
- **Index the breadcrumb and identifiers, not just the body.** The largest
  single lever on docs recall — section titles carry the query terms.
- **AST-based Python chunking with full coverage.** Splitting on real
  definitions keeps a function and its docstring together; covering the
  gaps between definitions means no code is silently unindexed.
- **Never drop a file.** Unparseable Python and header-less Markdown fall
  back to plain windows; a file missing from the index can never be
  retrieved, however good the rest of the chunking is.

## Challenges faced

- **Chunk boundaries vs. the IoU metric.** A gold span that straddles two
  chunks can be missed by both; the 12 % overlap and the small-section
  merge were tuned to reduce this.
- **camelCase / identifiers.** `LoRAAdapter` is not valid camelCase, so the
  splitter yields `lora, lo, ra, adapter`. Indexing the whole token *and*
  the parts was the fix — dropping the whole token measurably hurt code
  recall at low k.
- **Header detection inside code fences.** Shell comments (`# pip install`)
  were being read as Markdown headers and fragmenting sections; the parser
  now tracks fenced blocks.
- **A header-less-file guard that silently dropped ~14 docs files** and
  pushed docs R@5 down to exactly 0.80. Removing it restored R@5 = 0.81.
- **`Qwen/Qwen3-0.6B` abstention.** The model is small and does not
  reliably say "I don't know"; the prompt asks it to answer only from the
  excerpts and to say so plainly when they do not contain the answer.

## Resources

Retrieval-Augmented Generation
- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP
  Tasks* (2020) — <https://arxiv.org/abs/2005.11401>

Lexical retrieval
- Robertson & Zaragoza, *The Probabilistic Relevance Framework: BM25 and
  Beyond* (2009)
- *Introduction to Information Retrieval*, Manning, Raghavan, Schütze —
  <https://nlp.stanford.edu/IR-book/> (inverted index, TF-IDF, BM25,
  evaluation metrics)

Tooling
- vLLM documentation — <https://docs.vllm.ai/>
- Qwen3 — <https://qwenlm.github.io/blog/qwen3/>
- Python `ast` module — <https://docs.python.org/3/library/ast.html>
- uv — <https://docs.astral.sh/uv/>

### Use of AI

AI was used as a study and review aid, not as a code generator:

- **Understand Concepts** — explanations of BM25 scoring, CSR inverted indexes,
  recall@k / IoU, and chunking trade-offs.
