# Animeison

Animeison is a multilingual **anime semantic search** embedding model fine-tuned for AniCube. It maps search queries and Shikimori catalog entries to 384-dimensional vectors for retrieval by title, plot, or remembered clues.

[Download model weights](https://github.com/by-n0ez/anicube-embed-small/releases/tag/v1.0.0) · [Shikimori catalog](https://shikimori.one/)

## Recommended search pipeline

Animeison works best as the retrieval step in a search pipeline. Used on its own, it can miss the intended title or season, especially when the query is vague or describes a scene.

1. **Start with an LLM.** Keep the original query, and ask the LLM to extract important clues, propose alternate title spellings, and identify explicit filters such as the release year, genre, or format.
2. **Search a Shikimori catalog index.** Build an index from anime records with Shikimori IDs, names and aliases, descriptions, and relevant metadata. Embed the catalog text as passages and search it with Animeison. Apply explicit filters during candidate retrieval.
3. **Combine the results.** Use text matching alongside the embeddings for exact names and aliases. If needed, rerank a short list of catalog candidates using the original query and show the verified catalog entries.

A **Shikimori-derived catalog** is required to reproduce the intended AniCube search. The release contains the model and tokenizer. You supply the catalog records and build the index locally. A saved catalog snapshot works for offline retrieval.

## Training query languages

| Language | Target share |
| --- | ---: |
| Russian (`ru`) | 90% |
| Ukrainian (`uk`) | 7% |
| English (`en`) | 3% |

These percentages are the target mix for training queries. Evaluation should reflect the languages and query types your users actually search in.

## Download

Download [Animeison v1.0.0](https://github.com/by-n0ez/anicube-embed-small/releases/tag/v1.0.0) and extract the ZIP. The archive contains the SafeTensors checkpoint, tokenizer, and Sentence Transformers configuration.

## Use locally

Install Sentence Transformers (`pip install sentence-transformers`). The checkpoint was exported with Sentence Transformers 6.3.0. Prefix search queries with `query: ` and catalog entries with `passage: `.

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("./animeison", local_files_only=True)
query = model.encode(["query: аніме про подорожі в часі"], normalize_embeddings=True)
passages = model.encode(
    [
        "passage: Врата Штейна — експерименти з повідомленнями в минуле.",
        "passage: Волейбол — історія шкільної волейбольної команди.",
    ],
    normalize_embeddings=True,
)
print((query @ passages.T)[0].tolist())
```

## Licensing and attribution

AniCube's fine-tuning contributions and release documentation are licensed under [Apache License 2.0](LICENSE). Animeison is derived from [intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small). The upstream components are distributed under [MIT](LICENSE-MIT) and retain Microsoft's copyright notice. See [NOTICE](NOTICE) for attribution and modification details.
