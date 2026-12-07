<div align="center">

# Semantic Product Search and RAG

### Search a shop by what people mean, not only by the words they type.

A product search engine on 5,000 real Amazon products, built step by step from keyword matching to
embeddings, vector search, hybrid search and RAG, and measured on a hand-labeled test set at every step.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-sentence--transformers-FFD21E?logo=huggingface&logoColor=black)](https://www.sbert.net/)
[![FAISS](https://img.shields.io/badge/Vector%20search-FAISS-0467DF)](#the-8-levels)
[![FastAPI](https://img.shields.io/badge/Web-FastAPI-009688?logo=fastapi&logoColor=white)](#web-app)
[![LLM](https://img.shields.io/badge/LLM-Qwen2.5-615CED)](#level-7-rag)
[![nDCG](https://img.shields.io/badge/nDCG%4010-0.73-1f883d)](#results)
[![Tests](https://img.shields.io/badge/tests-59%20passed-1f883d)](#testing)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

</div>

![RAG tab: an LLM answers "what do I need for a picnic?" with products found by the search](docs/images/level7_rag.png)
<sub>The Level 7 tab, running locally: the search finds products, the LLM checks each one and answers with numbered citations.</sub>

---

## Contents

- [The problem](#the-problem)
- [Results](#results)
- [How it works](#how-it-works)
- [Features](#features)
- [Screenshots](#screenshots)
- [Quick start](#quick-start)
- [Web app](#web-app)
- [Command line](#command-line)
- [The 8 levels](#the-8-levels)
- [Architecture](#architecture)
- [What I learned](#what-i-learned)
- [Testing](#testing)
- [Limitations](#limitations)
- [Next steps](#next-steps)
- [License](#license)

## The problem

**People don't search with product names.** They type "my car is dirty", "keep me warm when it
snows" or "gift for a 6 year old". A keyword search only matches words: for "gift for a 6 year old"
it shows a JBL Flip 6 speaker, because of the "6". A good shop search has to understand the need,
still find exact names like "Columbia jacket", and, if an LLM writes the answer, never recommend
products the shop doesn't have.

This project builds that search one idea at a time and measures every step, so each claim in this
README is a number, not an opinion.

## Results

Search quality on the labeled test set (nDCG@10, higher is better):

| Version | nDCG@10 |
|---|---|
| Keyword search (count matching words) | 0.35 |
| BM25 | 0.56 |
| Embeddings, all-MiniLM-L6-v2 | 0.65 |
| Embeddings, BGE-small | 0.67 |
| BGE-small fine-tuned on 15k synthetic queries | 0.65 |
| gte-small fine-tuned on 15k LLM-written queries | 0.69 |
| **Embeddings, gte-small (default)** | **0.73** |

RAG answers on 20 test questions (share of recommended products that are relevant):

| LLM | Product check | Precision | Says "nothing fits" when the shop has nothing |
|---|---|---|---|
| Qwen2.5-1.5B (laptop) | none | 58% | 0 of 2 |
| Qwen2.5-3B (Colab GPU) | LLM checks each product first | **91%** | **2 of 2** |

Hybrid search helped the weaker models but not gte-small. The 91% comes from two changes together:
a bigger LLM and the product check.

> About the numbers: there are 20 test queries. 2 of them (running shoes, dog toy) have no relevant
> product among the 5,000, so the search scores use the other 18, and the RAG test uses all 20 to see
> whether the LLM says "nothing fits". Every number in this README is measured on the final 870
> labeled query-product pairs. 18 queries is a small test set: one query can move the average by up
> to 0.056, so differences of a few hundredths are not reliable.

## How it works

```mermaid
flowchart TD
    subgraph INDEX["Once: prepare the products"]
        A["Amazon products<br/>5,000, cleaned"] --> B["Embed<br/>gte-small"]
        B --> C[("Vector cache<br/>+ FAISS index")]
        A --> K[("BM25<br/>inverted index")]
    end
    subgraph SEARCH["Every search"]
        Q["Query"] --> E["Embed query"]
        E --> C
        Q --> K
        C --> S["Semantic ranking"]
        K --> W["Keyword ranking"]
        S --> H["Hybrid: Reciprocal Rank Fusion"]
        W --> H
    end
    subgraph RAG["Every question (Level 7)"]
        S --> T["Top 5 products"]
        T --> J{"LLM: could this product<br/>be useful? yes / no"}
        J -- all no --> N["Nothing fits:<br/>no recommendation"]
        J -- kept --> L["LLM answer<br/>with [n] citations"]
    end
```

1. **Prepare:** download 5,000 Amazon products, drop empty, duplicate and digital-only ones.
2. **Embed:** turn every product into a vector once and cache it on disk, so the app starts in about 1 second.
3. **Search:** compare the query's vector with the product vectors (FAISS), and rank by keywords with BM25.
4. **Combine:** Reciprocal Rank Fusion mixes both rankings, so a product near the top of both wins.
5. **Answer (RAG):** the LLM says yes or no for each of the top 5 products, then writes a short
   answer that cites only the kept ones, or says nothing fits.
6. **Measure:** every version is scored on 870 hand-labeled query-product pairs.

| In plain words | What the code does |
|---|---|
| "Understand the meaning" | embeddings and cosine similarity (`semantic.py`) |
| "Still find exact names" | BM25 keyword ranking (`bm25.py`) |
| "Use both" | Reciprocal Rank Fusion (`hybrid.py`) |
| "Don't recommend the wrong thing" | LLM yes/no check per product (`rag.py`) |
| "Prove it works" | labeled test set and nDCG@10 (`evaluate.py`, `compare_models.py`) |

## Features

| Feature | What it does |
|---|---|
| Real data | 5,000 Amazon products from a public dataset, cleaned and sampled. |
| Semantic search | Embedding models from Hugging Face; gte-small is the default. |
| Fast vector search | Embedding cache, FAISS exact search and HNSW approximate search. |
| BM25 and hybrid | Classic keyword ranking with an inverted index, mixed with semantic results by RRF. |
| Evaluation | 20 test queries, 870 labeled pairs, P@5, R@10, MRR and nDCG@10, a labeling page. |
| Fine-tuning | Training on synthetic queries from T5 and from an LLM, with the results measured. |
| RAG | A local LLM answers with cited products and refuses when nothing fits. |
| Web app | FastAPI, one tab per level, so every version can be compared on the same query. |
| Every level kept | Each level's full code stays in its own folder and can still be run. |
| Runs on a laptop | Everything works on an 8 GB Mac; bigger LLMs were tested on a free Colab GPU. |

## Screenshots

| | |
|---|---|
| **1. RAG: an LLM answer with cited products**<br><img src="docs/images/level7_rag.png" width="420"> | **2. BM25, semantic and hybrid side by side**<br><img src="docs/images/level4_hybrid.png" width="420"> |

## Quick start

You need **Python 3.10+** and **[uv](https://docs.astral.sh/uv/)**. No account or API key.
Tested on macOS (8 GB).

```bash
git clone https://github.com/leilaalizadeh/Semantic_Search.git
cd Semantic_Search
curl -LsSf https://astral.sh/uv/install.sh | sh     # install uv, if you don't have it

uv sync                    # install dependencies
uv run prepare-data        # download and clean the Amazon products (~1 min)
uv run web                 # opens the web app at http://127.0.0.1:8000
```

The first run downloads the models: an embedding model of about 70 MB and, for RAG, an LLM of about 3 GB.

## Web app

```bash
uv run web          # Ctrl+C in the terminal stops it
```

One tab per level, each running that level's own code:

| Tab | What you see |
|---|---|
| Level 1 | 30 hand-written products, keyword vs. semantic |
| Level 2 | the same on 5,000 Amazon products |
| Level 3 | exact (Flat) vs. HNSW search, with times and an `efSearch` slider |
| Level 4 | BM25, semantic and hybrid side by side, with matched words highlighted |
| Level 5 | the results table, and the methods with BGE-small |
| Level 6 | BGE-small before and after fine-tuning, and gte-small |
| Level 7 | ask a question, get an LLM answer and see which products were kept or removed |
| Level 8 | gte-small and its two fine-tuned versions |

The labeling page is at `/label`. A link like `http://127.0.0.1:8000/?q=running+shoes#level2` opens
a search directly. The first search on the Level 2 tab takes about 25 seconds, because Level 2 had no
embedding cache yet.

## Command line

```bash
uv run semantic-search --amazon                 # search in the terminal (keyword, BM25, semantic, hybrid)
uv run ask "I'm going camping with my kids, what should I buy?"   # RAG answer
uv run ask --check "I need a toy for my dog"    # RAG answer with the product check
uv run benchmark                                # Flat vs. HNSW speed and recall
uv run python -m semantic_search.levels.level8.evaluate         # label agreement and scores
uv run python -m semantic_search.levels.level8.compare_models   # every model on the labeled queries
uv run python -m semantic_search.levels.level1.cli              # any old level still runs
```

<details>
<summary><b>Troubleshooting</b></summary>

| Message or problem | Fix |
|---|---|
| `Amazon data not downloaded` | `uv run prepare-data` |
| A fine-tuned model column is missing | the trained models are not in git; train them (Level 6, Level 8) or skip them |
| The program crashes on macOS when loading a model | FAISS and PyTorch must load in a set order; use the commands above, which handle it |
| Out of memory while training | lower `--batch-size` (16 works on 8 GB) and `--max-length` (128) |

</details>

## The 8 levels

The project is split into levels. Each level adds one idea and keeps the code of the earlier ones
in `src/semantic_search/levels/levelN/`, so every version can still be run and compared.
[docs/project_explained.md](docs/project_explained.md) explains every level from zero.

| Level | Adds | Main result |
|---|---|---|
| 1 | Keyword search vs. embeddings (all-MiniLM-L6-v2) on 30 hand-written products | meaning beats exact words |
| 2 | 5,000 real Amazon products, cleaning and sampling | real data is messy |
| 3 | Embedding cache, FAISS index, HNSW approximate search | start-up 23 s -> 1 s, search up to 300x faster |
| 4 | BM25 and hybrid search (Reciprocal Rank Fusion) | fixes the worst keyword mistakes |
| 5 | Labeled test set, P@5 / R@10 / MRR / nDCG@10, experiments | numbers instead of opinions |
| 6 | Fine-tuning with synthetic queries, comparing more models | gte-small wins, fine-tuning doesn't |
| 7 | RAG with a local LLM and an LLM product check | grounded answers, 91% precision with 3B |
| 8 | Fine-tuning again, with training queries written by an LLM (on Colab) | still below no training |

<details>
<summary><b>Level 1: keyword vs. semantic search</b></summary>

```
products.json ──► embedding model ──► product vectors (computed once)
                                               │
user query ────► embedding model ──► query vector ──► cosine similarity ──► top-k products
```

| Keyword search | Semantic search |
|---|---|
| Matches the exact words in the query | Matches what the query means |
| "gift for a 6 year old" finds the JBL Flip 6 speaker (because of the "6") | finds LEGO bricks and a Harry Potter box set |

</details>

<details>
<summary><b>Level 2: real Amazon data</b></summary>

```bash
uv run prepare-data                        # download, clean, keep 5,000 random products (~1 min)
uv run semantic-search --amazon            # search them
uv run prepare-data -n 20000 --files 2     # more products (slower to embed)
```

Data: [milistu/AMAZON-Products-2023](https://huggingface.co/datasets/milistu/AMAZON-Products-2023)
(117k products from the Amazon Reviews 2023 dataset). Only the needed Parquet columns are
downloaded; rows with empty or duplicate titles, very short descriptions, or digital-only
categories are dropped.

```
Search> keep me warm when it snows
  Keyword:
     4.000  Red White Blue Patriotic Dangle Earrings for Women Girls 4th of July ...
  Semantic:
     0.496  Tough Headwear Full Face Mask for Cold Weather for Men - Work Balaclava ...
     0.445  Columbia Men's Basin Trail Fleece Full Zip
```

</details>

<details>
<summary><b>Level 3: cache, FAISS and HNSW</b></summary>

- The product vectors are saved to disk, named by a hash of the products and the model, so the app
  starts in about 1 second instead of 23.
- A FAISS index replaces the numpy search. `IndexFlatIP` is exact; `IndexHNSWFlat` searches a graph
  of neighbours and checks only a small part of the products.
- On 200,000 vectors HNSW was 34x to 299x faster than exact search, with 48% to 90% recall depending
  on `efSearch` (`uv run python -m semantic_search.levels.level3.benchmark`).

</details>

<details>
<summary><b>Level 4: BM25 and hybrid search</b></summary>

- BM25 (`levels/level4/bm25.py`): keyword ranking where rare words count more (IDF),
  repeated words count less and less (k1), and long texts are normalized (b). An inverted
  index makes it about 1000x faster than the old keyword search (0.07 ms vs 75 ms).
- Hybrid (`levels/level4/hybrid.py`): combines BM25 and semantic rankings with
  Reciprocal Rank Fusion, `1/(60 + rank)` summed over both lists.

| Query | BM25 | Semantic | Hybrid |
|---|---|---|---|
| i have cold keep me warm | winter coat, mittens | face mask, fleece | mittens, face mask, coat |
| something to fix a leaking sink | an "I Fix Stuff" hat (wrong) | kitchen mat | sink caddy (BM25 #2, semantic #2) |
| going camping this weekend | a sweater dress (wrong, "weekend" is a rare word) | tent, sleeping bag | sleeping pad, sleeping bag (the tent drops out) |

Hybrid removes the worst mistakes of each method, but it is not better on every query.
Measuring that properly is the next step (evaluation).

</details>

<details>
<summary><b>Level 5: evaluation</b></summary>

Measure every method on labeled queries instead of looking at a few examples.

1. Test queries (`levels/level5/queries.py`): 20 queries of 4 types: intent, simple, exact, tricky.
2. Pooling (`pool.py`): the top 10 of every method are merged into `data/eval/pool.json`
   (684 pairs at first, 870 at the end, because the results of every model tested later were added
   too). Only these are labeled.
3. Labeling (`/label` page in the web app): each pair is marked relevant or not, without seeing
   which method found it. Two labelers (the author and an AI model) labeled everything separately
   and agreed on 91% of the pairs (Cohen's kappa 0.79).
4. Metrics (`evaluate.py`): P@5, R@10, MRR and nDCG@10.
5. Experiments: tuning hybrid (`tune.py`) and comparing embedding models (`compare_models.py`).

| Method | Model | nDCG@10 |
|---|---|---|
| Keyword | - | 0.354 |
| BM25 | - | 0.564 |
| Semantic | all-MiniLM-L6-v2 (Levels 1-4) | 0.654 |
| Semantic | all-mpnet-base-v2 (5x bigger) | 0.635 |
| Semantic | BAAI/bge-small-en-v1.5 | 0.674 |
| Hybrid | MiniLM, tuned (k=5, semantic weight 2) | 0.685 |
| Hybrid | BGE-small (k=60, equal weights) | 0.686 |

Level 5 uses BGE-small with plain hybrid by default. The bigger model was not better, and the
first model comparison looked wrong until the new models' results were labeled too (pool bias).
The two hybrid results are too close to call a winner.

```bash
uv run python -m semantic_search.levels.level5.evaluate          # agreement + metrics
uv run python -m semantic_search.levels.level5.tune              # Experiment 1: hybrid settings
uv run python -m semantic_search.levels.level5.compare_models    # Experiment 2: embedding models
uv run python -m semantic_search.levels.level5.pool --add-models # add new models' results to the pool
```

</details>

<details>
<summary><b>Level 6: fine-tuning</b></summary>

Train BGE-small on our products, then measure it on the Level 5 labels.

1. Training data without hand labels (`levels/level6/generate_queries.py`): a small T5 model
   (`doc2query/msmarco-t5-small-v1`) writes 3 queries per product: 14,850 (query, product) pairs.
2. Training (`train.py`): `MultipleNegativesRankingLoss`, batch 16, texts cut to 128 tokens,
   1 epoch, about 10 minutes on an 8 GB Mac. Batch 32 with 256 tokens ran out of memory.
3. Shopping-style data (`shopping_queries.py`): question words removed ("what is a hose nozzle" ->
   "hose nozzle") and short queries from titles ("water bottle"), shared by many products.

The 20 test queries are removed from all training data, also as plurals.

| Model | Training | nDCG@10 |
|---|---|---|
| BGE-small | none | 0.674 |
| BGE-small | T5 questions | 0.648 |
| BGE-small | shopping-style queries | 0.657 |
| bge-base-en-v1.5 (3x bigger) | none | 0.687 |
| thenlper/gte-small | none | 0.734 |

The loss on unseen products went down a lot (0.31 -> 0.10), but the search on our labeled queries
did not get better. The training task (find the one product a query was written from) was different
from ours (find every product of a kind). Shopping-style data fixed simple searches
(coffee mug 0.73 -> 0.86) but hurt others.

Then two other models were tested without training. gte-small, the same size and speed as BGE-small,
was better on 11 of the 18 queries and worse on 3, so Level 6 uses gte-small. Choosing a better
existing model helped more than training our own.

```bash
uv run python -m semantic_search.levels.level6.generate_queries            # ~5 min
uv run python -m semantic_search.levels.level6.shopping_queries
uv run python -m semantic_search.levels.level6.train --batch-size 16 --data t5        # ~10 min
uv run python -m semantic_search.levels.level6.train --batch-size 16 --data shopping  # ~10 min
uv run python -m semantic_search.levels.level6.compare_models   # all models on the labeled queries
```

Generated data (`data/train/`) and trained models (`models/`) are not in git.

</details>

<a id="level-7-rag"></a>
<details>
<summary><b>Level 7: RAG (Retrieval-Augmented Generation)</b></summary>

The search finds products, and an LLM writes an answer that uses only those products.

1. Search: gte-small finds the top 5 products for the question.
2. Check: the LLM answers yes/no for each product ("could it be useful for what the customer wants?").
3. Answer: the LLM gets the kept products, numbered [1]..[5], and writes a short answer that cites them.
   If the check removed everything, the answer is "the shop doesn't have anything that fits".

```bash
uv run ask "I'm going camping with my kids, what should I buy?"           # without the check
uv run ask --check "I need a toy for my dog"                              # with the product check
uv run python -m semantic_search.levels.level7.rag_eval --check          # all 20 labeled queries
```

The LLM is `Qwen/Qwen2.5-1.5B-Instruct` (about 3 GB, 15 to 30 seconds per answer on an 8 GB Mac).
`notebooks/level7_colab.ipynb` runs the same evaluation with `Qwen2.5-3B-Instruct` on a free Colab GPU.

| LLM | Product check | Precision | Refused when nothing fits | Refused although good products were found |
|---|---|---|---|---|
| Qwen 1.5B | none | 58% | 0 of 2 | 0 |
| Qwen 1.5B | yes | 65% | 1 of 2 | 0 |
| Qwen 3B | none | 66% | 0 of 2 | 0 |
| Qwen 3B | strict question | 94% | 2 of 2 | 7 |
| Qwen 3B | "could it be useful" | 91% | 2 of 2 | 3 |

Precision = recommended products that are relevant (Level 5 labels). No version invented a product.
Without the check, the LLM recommends whatever the search finds, even a dog statue for "dog toy".
Score thresholds could not decide when to refuse (for gte-small and for a cross-encoder reranker), but
an LLM check works if the model is big enough and the question is right.

The LLM can't be loaded in the web server (FAISS is loaded there first, and the LLM must come before
FAISS), so the web app runs RAG in its own process (`levels/level7/rag_service.py`).

</details>

<details>
<summary><b>Level 8: fine-tuning with LLM-written training queries</b></summary>

Level 6 showed that the T5 training queries ("what is a hose nozzle") did not look like real searches.
Here a bigger LLM writes them, and the best model, gte-small, is trained on them.

1. Training data (`levels/level8/generate_llm_queries.py`, on a Colab GPU): `Qwen2.5-3B-Instruct` writes
   3 searches per product: the kind of product, a need it solves, and a feature. 14,911 queries, for
   example "baby bedding for boys" or "gift idea for dad on his birthday". The test queries are removed.
2. Training (`train.py --data llm`): gte-small, batch 64, texts of 256 tokens, learning rate 2e-5 or 5e-6.
3. The first run broke: gte-small is stored in float16, training in float16 overflowed, and every weight
   became NaN. Training now loads the model in float32 and refuses to save a model with NaN weights.
   The embedding cache also checks when the weights were saved, so a retrained model is not mixed up
   with an older one that has the same folder name.

| Model | Training data | Learning rate | nDCG@10 | Same model without training |
|---|---|---|---|---|
| BGE-small | T5 questions | 2e-5 | 0.648 | 0.674 |
| BGE-small | shopping-style queries | 2e-5 | 0.657 | 0.674 |
| gte-small | LLM-written queries | 2e-5 | 0.688 | 0.734 |
| gte-small | LLM-written queries | 5e-6 | 0.680 | 0.734 |

The LLM-written queries were better than the T5 ones, and some needs got better (my kitchen is too
messy 0.39 -> 0.51), but exact searches got worse (phone charger 0.62 -> 0.32, LED light
0.86 -> 0.53). Queries like "gift idea for ..." taught the model that anything giftable fits "gift"
(gift for a 6 year old 0.31 -> 0.08). No fine-tuning beat the model it started from, so gte-small
without training stays the default. Fine-tuning usually needs real user searches and clicks.

```bash
# on Colab: notebooks/level8_colab.ipynb (writes the queries and trains)
uv run python -m semantic_search.levels.level8.compare_models --models gte-small,gte-small-llm,gte-small-llm-lr5e-06
```

</details>

## Architecture

```
web.py (FastAPI) ── one tab per level ──► levels/level1 … level8   (each level's own code)
      │                                         │
static/index.html, label.html            data.py ─► semantic.py ─► FAISS + embedding cache
                                                 ├─► bm25.py ─────► hybrid.py (RRF)
level7/rag_service.py ◄── separate process ──── rag.py ─► llm.py (Qwen)
```

| File (in `levels/level8/`, the latest level) | Purpose |
|---|---|
| `prepare_data.py` | download, clean and sample the Amazon products |
| `semantic.py` | embeddings, cache and FAISS / HNSW search |
| `bm25.py`, `hybrid.py` | BM25 keyword ranking and Reciprocal Rank Fusion |
| `queries.py`, `pool.py`, `labels.py` | test queries, the pool of pairs to label, the labels |
| `evaluate.py`, `compare_models.py`, `tune.py` | metrics and experiments |
| `generate_queries.py`, `generate_llm_queries.py`, `train.py` | synthetic training data and fine-tuning |
| `llm.py`, `rag.py`, `rag_eval.py` | the LLM, RAG with the product check, and its evaluation |

```
├── data/
│   ├── products.json             # tiny hand-made catalog (30 products)
│   ├── amazon_products.json      # real Amazon sample (created by `prepare-data`, not in git)
│   └── eval/                     # test set: pool of query-product pairs, labels, RAG answers
├── docs/                         # screenshots and the project explained from zero
├── notebooks/                    # Colab notebooks for Levels 7 and 8 (GPU)
├── src/semantic_search/
│   ├── web.py                    # web app
│   ├── static/                   # search page and labeling page
│   └── levels/level1 … level8/   # each level's full code
└── tests/
```

Built with Python, PyTorch, sentence-transformers, Hugging Face transformers and datasets, FAISS,
FastAPI, uv and pytest.

## What I learned

- **Measuring changes everything.** I labeled 870 query-product pairs by hand, and a second labeler
  (an AI model) labeled them too. We agreed on 91% of them (Cohen's kappa 0.79). Some changes that
  looked better at first did not hold up once I measured them.
- **Fine-tuning did not help.** I tried it 4 times, with 3 kinds of generated training queries and 2
  learning rates. The training loss always went down, but every trained model scored lower on my
  labeled queries than the model it started from. Generated queries about 5,000 products were too
  narrow, and the model forgot part of what it knew. Switching to another existing model helped more.
- **Bigger is not always better.** A 3x bigger embedding model scored lower than gte-small.
- **An LLM needs a check.** Without one, it recommended whatever the search found, for example a dog
  statue for "dog toy". A score threshold could not tell when to say "nothing fits", but asking the
  LLM yes or no for each product worked.
- **Pool bias is real.** New models looked worse at first, because the products only they found had
  never been labeled. After labeling those too, the comparison was fair.

## Testing

```bash
uv run pytest          # 59 tests
```

They cover keyword search, BM25, hybrid search, data cleaning, labels and metrics, the RAG answer
parsing, the LLM-written training queries, float32 training and the embedding cache, and the web app.
`tests/test_levels.py` checks that Levels 1 to 3 still match their git tags. Tests that need the
Amazon data or the fine-tuned models are skipped when those are missing.

## Limitations

- 20 test queries (18 for search scores) is a small test set: close results can't be told apart.
- The labels are one person's judgment of "relevant"; a second labeler agreed on 91%.
- 5,000 products is a sample; the shop has no real dog toys or running shoes, for example.
- The 1.5B LLM that fits on the laptop sometimes breaks the citation format; the 91% precision
  needs the 3B model, which ran on a Colab GPU.
- Fine-tuning used generated queries only; there are no real user searches or clicks.
- The web app is for one person on their own computer, not a multi-user server.

## Next steps

- Add more test queries, so close methods can be told apart.
- Fine-tune with real data: searches and clicks from users, instead of generated queries.
- Run RAG with a bigger LLM in the web app (for example through an API), since 3B does not fit in 8 GB.

## License

[MIT](LICENSE)

---

<div align="center">

**Built step by step to learn how search works from the inside: embeddings, vector search, BM25, evaluation, fine-tuning and RAG.**

</div>
