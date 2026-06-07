from openai import OpenAI
from sentence_transformers import SentenceTransformer
import numpy as np
import json
import os
import tiktoken
from config import API_KEY

DEFAULT_LOCAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class QueryEmbeddingGenerator:
    def __init__(
        self,
        api_key=None,
        backend: str = "remote",
        local_model_name: str = DEFAULT_LOCAL_MODEL,
        dimensions: int = 512,
        base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1",
        remote_model: str = "text-embedding-v3",
    ):
        """查询encoder,支持远程 API 与本地 sentence-transformers

        Args:
            api_key: 远程 API 密钥, backend="remote" 时使用
            backend: "remote" 使用远程 API ,"local" 使用本地模型
        """
        self.backend = backend
        self.dimensions = dimensions
        self.cache = {}

        if backend == "remote":
            if not api_key:
                api_key = API_KEY
            self.client = OpenAI(
                api_key=api_key,
                base_url=base_url,
            )
            self.model = remote_model
            self._tokenizer = tiktoken.get_encoding("cl100k_base")
            self._local_model = None
        elif backend == "local":
            self.local_model_name = local_model_name
            self._local_model = None
            self._tokenizer = None
        else:
            raise ValueError(f"Unknown embedding backend: {backend!r}, expected 'remote' or 'local'")

    def _get_local_model(self):
        if self._local_model is None:
            self._local_model = SentenceTransformer(self.local_model_name)
            self._tokenizer = self._local_model.tokenizer
        return self._local_model

    def _normalize_dim(self, embedding: np.ndarray) -> np.ndarray:
        if embedding.shape[0] == self.dimensions:
            return embedding
        if embedding.shape[0] > self.dimensions:
            return embedding[: self.dimensions]
        return np.pad(embedding, (0, self.dimensions - embedding.shape[0]))

    def _compute_embedding(self, text: str) -> np.ndarray:
        if self.backend == "remote":
            response = self.client.embeddings.create(
                input=text,
                model=self.model,
                dimensions=self.dimensions,
                encoding_format="float",
            )
            return np.array(response.data[0].embedding)

        model = self._get_local_model()
        embedding = model.encode(text, normalize_embeddings=True)
        return self._normalize_dim(np.asarray(embedding, dtype=np.float32))

    def _load_cache_from_file(self, cache_file):
        cache = {}
        if os.path.exists(cache_file):
            with open(cache_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        entry = json.loads(line)
                        cache.update(entry)
        return cache

    def get_embedding(self, sql_query: str, cache_file: str = None) -> np.ndarray:
        if cache_file and not self.cache:
            self.cache = self._load_cache_from_file(cache_file)

        if sql_query in self.cache:
            return np.array(self.cache[sql_query])

        embedding = self._compute_embedding(sql_query)

        self.cache[sql_query] = embedding.tolist()

        if cache_file:
            cache_entry = {sql_query: embedding.tolist()}
            with open(cache_file, "a") as f:
                if os.path.getsize(cache_file) > 0:
                    f.write("\n")
                f.write(json.dumps(cache_entry))

        return embedding
