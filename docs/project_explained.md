# The project explained from zero

This file explains the whole project as if you have never seen it. It starts with the basic ideas,
then goes through the 8 levels one by one: what the problem was, what was built, what happened,
and what was learned. At the end there is a list of words and a short guide to running everything.

---

## The goal

Imagine the search box of an online shop like Amazon. A customer types something, and the shop
shows the products that fit. That sounds easy, but people don't type product names. They type things
like "my car is dirty" or "gift for a 6 year old". A good search has to understand what the person
needs, not only look for the same words.

The project builds such a search step by step, on 5,000 real Amazon products. Each level adds one
idea, and every level's code is kept in its own folder (`src/semantic_search/levels/level1` to
`level8`), so you can still run and compare all of them.

---

## Basic ideas you need first

### Keyword search
The simplest search: count how many words of the query appear in the product's text. The product with
the most matching words wins. It's fast and easy, but it only sees words, not meaning. "keep me warm"
does not contain the word "jacket", so a jacket is never found.

### Embeddings (vectors)
An embedding model is a neural network that turns a text into a list of numbers, for example 384
numbers. This list is called a vector or an embedding. The model was trained on huge amounts of text
so that texts with a similar meaning get similar vectors. "warm winter coat" and "keep me warm when
it snows" end up close together, even though they share almost no words.

You can think of each vector as a point in a space. Similar meaning means the points are near each
other.

### Cosine similarity
The way to measure how close two vectors are. It gives a number from about -1 to 1. Higher means
more similar. Semantic search computes the query's vector, compares it with every product's vector,
and shows the products with the highest score.

### Semantic search
Search by meaning: embeddings plus cosine similarity. The product vectors are computed once, and for
each search only the query's vector is new.

```
products ──► embedding model ──► product vectors (computed once)
                                         │
query ─────► embedding model ──► query vector ──► cosine similarity ──► best products
```

### Model
In this project "model" means a trained neural network that you download from Hugging Face (a website
that hosts models and datasets). Two kinds are used:
- embedding models, which turn text into vectors (MiniLM, BGE-small, gte-small, ...)
- LLMs (large language models), which write text (Qwen)

---

## Level 1: keyword search vs. semantic search

The problem: show the difference between searching by words and searching by meaning.

What was built:
- a tiny catalog of 30 products written by hand (`data/products.json`)
- a keyword search that counts matching words
- a semantic search with the embedding model `all-MiniLM-L6-v2`
- a small program in the terminal (`cli.py`) that shows both results for each query

What happened: for "gift for a 6 year old", keyword search showed a JBL Flip 6 speaker, only because
of the "6" in its name. Semantic search showed LEGO bricks and a Harry Potter book set, which is what
a person would expect.

Lesson: meaning beats exact words. But 30 hand-written products are too easy, so the next step was
real data.

---

## Level 2: real Amazon data

The problem: real product data is long, messy and full of mistakes. Does semantic search still work?

What was built: `prepare_data.py`, which downloads part of a public Amazon dataset from Hugging Face
(117,000 products), cleans it and keeps 5,000 random products in `data/amazon_products.json`.

Cleaning means removing products that are useless for search:
- products with an empty title, or a title that appears twice
- descriptions that are too short
- digital-only products like e-books or apps

Only the needed columns of the data files are downloaded, to save time.

What happened: semantic search still worked well. For "keep me warm when it snows" it found a
balaclava face mask and a fleece jacket, while keyword search found earrings, because a few words
matched by accident.

New problem: embedding 5,000 products took about 23 seconds every time the program started.

---

## Level 3: cache, FAISS and HNSW

The problem: starting is slow, and comparing the query with every product will get slow with many
more products.

What was built:
1. A cache. The product vectors are saved in a file on disk. The file name contains a fingerprint
   (a hash) of the products and the model, so if the products or the model change, a new file is
   made. Start-up went from about 23 seconds to about 1 second.
2. FAISS, a library from Meta for fast vector search. `IndexFlatIP` compares the query with every
   vector, so it's exact.
3. HNSW (`IndexHNSWFlat`), an approximate search. The vectors are connected in a graph of
   neighbours, and the search walks through the graph instead of checking every product. A setting
   called `efSearch` decides how much of the graph is checked: higher is slower but more accurate.

What happened: on 200,000 vectors HNSW was 34 to 299 times faster than exact search. The price is
recall: it found 48% to 90% of the true best results, depending on `efSearch`. For 5,000 products
exact search is already fast enough, so this level is about preparing for bigger data.

The web app has an `efSearch` slider on the Level 3 tab, so you can see the speed and the results
change.

---

## Level 4: BM25 and hybrid search

The problem: semantic search is good at meaning but sometimes misses exact words, for example brand
names like "Columbia". Keyword search is good at exact words but bad at meaning. Can we get both?

What was built:
1. BM25, a much better keyword ranking, used by search engines for decades. It has three rules:
   - rare words count more than common ones ("nozzle" is more useful than "for"). This is called IDF.
   - a word that appears many times counts a bit more, but less and less with every repeat (k1)
   - long texts are normalized, so a long description doesn't win only by being long (b)

   An inverted index (for each word, the list of products that contain it) made it about 1,000
   times faster than the old keyword search: 0.07 ms instead of 75 ms.
2. Hybrid search with RRF (Reciprocal Rank Fusion). It takes the BM25 ranking and the semantic
   ranking and mixes them. Each product gets `1 / (60 + rank)` from each list, and the scores are
   added. A product near the top of both lists wins.

What happened:
- "going camping this weekend": BM25 showed a sweater dress, because "weekend" is a rare word.
  Semantic search found a tent and a sleeping bag. Hybrid kept the good products.
- "something to fix a leaking sink": BM25 showed an "I Fix Stuff" hat. Hybrid found a sink caddy
  that was #2 in both lists.

Lesson: hybrid removes the worst mistakes of each method. But looking at a few examples is not
proof. Is hybrid really better overall? To answer that, we needed to measure.

---

## Level 5: evaluation (measuring)

The problem: until now "better" meant "looks better to me on a few queries". That's an opinion,
not a measurement.

What was built:
1. 20 test queries of 4 types:
   - intent: a need, like "my car is dirty"
   - simple: a product type, like "yoga mat"
   - exact: specific words, like "Columbia jacket"
   - tricky: like "shoes without laces"
2. Pooling (`pool.py`). Labeling all 5,000 products for every query is impossible. So the top 10 of
   every method are merged, and only these pairs (query, product) are labeled. At first there were
   684 pairs. Later, every new model's results were added too, and at the end there were 870.
3. Labeling. A labeling page (`/label` in the web app) shows each pair, and you click relevant or
   not relevant. You don't see which method found the product, so you can't favour one. You labeled
   everything, and an AI model labeled everything separately as a second labeler.
4. Agreement. The two labelers gave the same label on 91% of the pairs. Cohen's kappa, which also
   accounts for agreeing by chance, was 0.79 (above 0.6 is good, above 0.8 is very good). Your labels
   are the "truth", and the second labeler shows that the labels are not random.
5. Metrics (`evaluate.py`), all between 0 and 1, higher is better:
   - P@5 (precision at 5): how many of the first 5 results are relevant
   - R@10 (recall at 10): how many of all relevant products appear in the first 10
   - MRR: how high the first relevant result is (1 if it's first, 0.5 if second, ...)
   - nDCG@10: the main score. Relevant products near the top count more than relevant products
     further down, and the result is compared with the best possible order.
6. Experiments: tuning the hybrid settings (`tune.py`) and comparing embedding models
   (`compare_models.py`).

What happened (nDCG@10):

| Method | Score |
|---|---|
| Keyword | 0.354 |
| BM25 | 0.564 |
| Semantic, MiniLM | 0.654 |
| Semantic, MPNet (5x bigger) | 0.635 |
| Semantic, BGE-small | 0.674 |
| Hybrid, BGE-small | 0.686 |

- A 5 times bigger model (MPNet) was not better.
- BGE-small was better than MiniLM, and hybrid helped a bit.
- 2 of the 20 queries ("running shoes", "dog toy") have no relevant product among the 5,000, so the
  scores use the other 18.

Pool bias: the first time a new model was compared, it looked worse. The reason: the products only
it found had never been labeled, so they counted as wrong. After labeling them too, the comparison
was fair. That's why the number of labels grew over time.

Lesson: with only 18 queries, one query can move the average by up to 0.056. Small differences
like 0.685 vs 0.686 mean nothing.

---

## Level 6: fine-tuning

The problem: the embedding model was trained on general text from the internet, not on our
products. Can training it on our products make it better? This is called fine-tuning: you start from
a trained model and train it a bit more on your own data.

The obstacle: training needs many examples of (query, right product), thousands of them. Our 870
labels are too few, and they are the test, so they can't be used for training.

What was built:
1. Synthetic training data (`generate_queries.py`). A small T5 model reads each product and writes
   3 queries for it. This gave 14,850 (query, product) pairs without any hand labels.
2. Training (`train.py`) with `MultipleNegativesRankingLoss`. In each batch of 16 pairs, each
   query's own product is the right answer and the other 15 products are wrong answers. The model
   learns to move right pairs closer together and wrong pairs further apart. About 10 minutes on the
   laptop. Batch 32 with longer texts filled the 8 GB of memory.
3. A second version of the data (`shopping_queries.py`): question words removed ("what is a hose
   nozzle" became "hose nozzle"), plus short queries from titles.
4. The 20 test queries were removed from the training data (also as plurals), so the test stays
   fair. Training on the test would be like seeing the exam questions before the exam.

What happened:

| Model | Score |
|---|---|
| BGE-small, no training | 0.674 |
| BGE-small, trained on T5 questions | 0.648 |
| BGE-small, trained on shopping-style queries | 0.657 |
| gte-small, no training | 0.734 |

- The training loss went down a lot (0.31 to 0.10), which means the model learned the training
  task. But the search on our real test got worse.
- Why: the training task was "find the one product this query was written from". Our real task is
  "find every product of this kind". And the T5 queries looked like questions, not like what people
  type into a shop.
- Then two other existing models were tested without training. gte-small, the same size and speed
  as BGE-small, scored 0.734 and was better on 11 of the 18 queries. It became the default.

Lesson: choosing a better existing model helped more than training our own. Training data that
doesn't look like the real use can make a model worse.

---

## Level 7: RAG (an LLM answers with the search results)

The problem: a search shows a list. Sometimes a customer wants an answer, like "I'm going camping
with my kids, what should I buy?". An LLM can write answers, but on its own it might invent products
the shop doesn't sell.

RAG (Retrieval-Augmented Generation) means: first retrieve (search) the products, then let the LLM
generate an answer using only those products.

What was built:
1. `llm.py`: a small LLM (`Qwen2.5-1.5B-Instruct`, about 3 GB) running on the laptop. An LLM writes
   text one piece (token) at a time. It gets messages: a "system" message with instructions and a
   "user" message with the question.
2. `rag.py`:
   1. Search: gte-small finds the top 5 products.
   2. Check: the LLM answers yes or no for each product: "could it be useful for what the customer
      wants?". Products with "no" are removed.
   3. Answer: the LLM gets the kept products, numbered [1] to [5], and writes a short answer that
      cites them. If nothing is kept, the answer is "the shop doesn't have anything that fits".
3. `rag_eval.py`: runs all 20 test queries and uses the Level 5 labels to measure precision, which
   means how many of the products the LLM recommended are really relevant.
4. A Colab notebook (`notebooks/level7_colab.ipynb`) to run the same test with a bigger LLM (3B) on
   a free Google GPU.

What happened:

| LLM | Check | Precision | Said "nothing fits" when right |
|---|---|---|---|
| 1.5B | none | 58% | 0 of 2 |
| 1.5B | yes | 65% | 1 of 2 |
| 3B | none | 66% | 0 of 2 |
| 3B | strict question | 94% | 2 of 2, but refused 7 times when good products existed |
| 3B | "could it be useful" | 91% | 2 of 2, refused 3 times when good products existed |

- Without the check, the LLM recommended whatever the search gave it, for example a dog statue for
  "dog toy".
- No version invented a product that wasn't in the list.
- Using a score limit (only keep products above some similarity) did not work. There was no limit
  that separated good from bad results.
- The question asked in the check matters a lot. A strict question refused too much, and a softer
  one was a good balance.

A technical problem: on the Mac, FAISS and PyTorch both use a library called OpenMP, and loading them
in the wrong order crashes the program. The web app loads FAISS first, so it can't load the LLM
afterwards. The solution: the web app starts RAG as a separate program (`rag_service.py`) and talks
to it.

Lesson: RAG keeps the LLM honest about which products exist, and a yes/no check removes bad
recommendations, but only if the LLM is big enough.

---

## Level 8: fine-tuning again, with better training data

The problem: Level 6 failed partly because the T5 training queries didn't look like real searches.
What if a better LLM writes them?

What was built:
1. `generate_llm_queries.py`, run on a Colab GPU (`notebooks/level8_colab.ipynb`). `Qwen2.5-3B`
   writes 3 searches per product: the kind of product, a need it solves, and a feature. For example
   "baby bedding for boys" or "gift idea for dad on his birthday". 14,911 queries, with the test
   queries removed.
2. Training gte-small, the best model, on them, with two learning rates. The learning rate is how
   big each training step is: 2e-5 (normal) and 5e-6 (smaller, so the model changes less).

What went wrong first: gte-small is stored in float16, a number format with half the precision.
Training in float16 overflowed (numbers grew too big), and every weight of the model became NaN
("not a number"). The model was broken. Two fixes:
- `train.py` now loads the model in float32 for training, and refuses to save a model with NaN weights.
- The cache now also checks when the model file was saved, because the broken model's vectors had
  been cached under the same folder name and were used again.

What happened:

| Model | Training data | Learning rate | Score | Without training |
|---|---|---|---|---|
| gte-small | LLM-written queries | 2e-5 | 0.688 | 0.734 |
| gte-small | LLM-written queries | 5e-6 | 0.680 | 0.734 |

- The LLM queries were better than the T5 ones, and some needs improved ("my kitchen is too messy"
  0.39 to 0.51).
- But exact searches got worse ("phone charger" 0.62 to 0.32).
- Queries like "gift idea for ..." taught the model that anything giftable fits "gift" ("gift for a
  6 year old" 0.31 to 0.08).
- The model also forgot part of what it knew before. This is called catastrophic forgetting.

Lesson: in 4 tries, no fine-tuning beat the model it started from. Generated queries about 5,000
products are too narrow. Real fine-tuning usually needs real user data: what people searched and
what they clicked. gte-small without training stays the default.

---

## The web app

`web.py` is a small web server made with FastAPI. `static/index.html` is the page. There is one tab
per level, and each tab runs that level's own code, so you can compare them on the same query:

- Level 1: 30 products, keyword vs. semantic
- Level 2: Amazon data
- Level 3: exact vs. HNSW search, with times and the `efSearch` slider
- Level 4: BM25, semantic and hybrid side by side
- Level 5: the results table, and the methods with BGE-small
- Level 6: BGE-small before and after training, and gte-small
- Level 7: ask a question, get an LLM answer, and see which products were kept or removed
- Level 8: gte-small and its two fine-tuned versions

`static/label.html` is the labeling page from Level 5.

---

## The whole story in short

1. Keyword search only sees words. Embeddings understand meaning.
2. Real data is messy and must be cleaned.
3. A cache and FAISS make it fast. HNSW makes it fast at a large scale, at a small cost in accuracy.
4. BM25 is a much better keyword search, and hybrid combines both.
5. Measuring on labeled queries replaced opinions with numbers, and showed that some "obvious"
   improvements were not real.
6. Fine-tuning on generated data did not help. Choosing a better model (gte-small) did.
7. RAG lets an LLM answer with real products, and a yes/no check removes bad ones.
8. Even better generated training data did not beat the untrained model. Real user data is needed.

Final result: search quality (nDCG@10) went from 0.35 (keyword) to 0.56 (BM25) to 0.73 (gte-small),
and RAG precision went from 58% to 91%.

---

## Words

| Word | Meaning |
|---|---|
| Embedding / vector | A list of numbers that stands for the meaning of a text |
| Cosine similarity | A score for how similar two vectors are |
| Model | A trained neural network |
| LLM | Large language model, a model that writes text (Qwen here) |
| Token | A piece of a word. Models read and write tokens |
| Cache | Saved results, so they don't have to be computed again |
| FAISS | A library for fast vector search |
| HNSW | A graph that makes vector search fast but approximate |
| Recall | How many of the right results were found |
| BM25 | A classic keyword ranking with rare words counting more |
| Inverted index | For each word, the list of products that contain it |
| RRF | Reciprocal Rank Fusion, a way to mix two rankings |
| Query | What the user types |
| Label | Your decision: is this product relevant for this query or not |
| Pooling | Labeling only the top results of every method |
| Pool bias | A method looks worse because its unique results were never labeled |
| Cohen's kappa | Agreement between two labelers, corrected for chance |
| P@5, R@10, MRR, nDCG@10 | Scores for search quality, between 0 and 1 |
| Fine-tuning | Training an already trained model a bit more on your own data |
| Synthetic data | Training data made by a program or a model, not by people |
| Loss | The number training tries to make smaller |
| Batch | The group of examples the model learns from in one step |
| Learning rate | How big each training step is |
| float16 / float32 | Number formats with less or more precision |
| NaN | "Not a number", what you get when calculations break |
| Catastrophic forgetting | A model losing what it knew while learning something new |
| RAG | Search first, then let an LLM answer with the results |
| Precision (RAG) | How many recommended products are really relevant |
| Colab | Google's free online notebooks with a GPU |
| GPU | A chip that makes neural networks much faster |

---

## How to run

```bash
uv sync                    # install everything
uv run prepare-data        # download and clean the 5,000 products (about 1 minute)
uv run web                 # the web app: open http://127.0.0.1:8000
uv run semantic-search --amazon               # search in the terminal
uv run ask --check "I need a toy for my dog"  # a RAG answer in the terminal
uv run pytest              # run the tests
```

Level 5 measurements:
```bash
uv run python -m semantic_search.levels.level5.evaluate         # agreement and scores
uv run python -m semantic_search.levels.level8.compare_models   # all models, all scores
```

Levels 7 and 8 with bigger models: open the notebooks in `notebooks/` in Google Colab.
