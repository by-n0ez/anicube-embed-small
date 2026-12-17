# Animeison

Animeison is a multilingual text embedding model fine-tuned for anime search in AniCube. It maps search queries and catalog passages to 384-dimensional vectors for similarity ranking.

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
