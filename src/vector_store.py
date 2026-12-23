"""BigQuery Vector Search — document storage, indexing, and retrieval."""

from __future__ import annotations

import json
import uuid

from google.cloud import bigquery
from google.oauth2 import service_account

from .retrieval_mode import IVF_MIN_ROWS, select_search_mode


class BigQueryVectorStore:
    """
    Stores document embeddings in BigQuery and retrieves them via parameterized
    VECTOR_SEARCH (cosine similarity), optional small-corpus exact fallback, and
    hybrid lexical+semantic Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        project_id: str,
        dataset_id: str,
        table_id: str,
        credentials_path: str | None = None,
        location: str = "US",
    ):
        self.project_id = project_id
        self.dataset_id = dataset_id
        self.table_id = table_id
        self.full_table_id = f"{project_id}.{dataset_id}.{table_id}"
        self.location = location

        if credentials_path:
            credentials = service_account.Credentials.from_service_account_file(
                credentials_path,
                scopes=["https://www.googleapis.com/auth/bigquery"],
            )
            self.client = bigquery.Client(project=project_id, credentials=credentials)
        else:
            self.client = bigquery.Client(project=project_id)

    # ── Schema ────────────────────────────────────────────────────────────────

    def create_table(self) -> None:
        schema = [
            bigquery.SchemaField("id", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("content", "STRING", mode="REQUIRED"),
            bigquery.SchemaField("source", "STRING", mode="NULLABLE"),
            bigquery.SchemaField("metadata", "STRING", mode="NULLABLE"),
            bigquery.SchemaField("embedding", "FLOAT64", mode="REPEATED"),
        ]
        table = bigquery.Table(self.full_table_id, schema=schema)
        self.client.create_table(table, exists_ok=True)
        print(f"  Table ready: {self.full_table_id}")

    def create_vector_index(self) -> None:
        index_name = f"{self.table_id}_embedding_idx"
        query = f"""
        CREATE VECTOR INDEX IF NOT EXISTS `{index_name}`
        ON `{self.full_table_id}`(embedding)
        OPTIONS (distance_type = 'COSINE', index_type = 'IVF')
        """
        self.client.query(query).result()
        print(f"  Vector index ready: {index_name}")

    # ── Write ─────────────────────────────────────────────────────────────────

    def upsert_documents(self, documents: list[dict]) -> None:
        rows = [
            {
                "id": doc.get("id", str(uuid.uuid4())),
                "content": doc["content"],
                "source": doc.get("source", ""),
                "metadata": json.dumps(doc.get("metadata", {})),
                "embedding": doc["embedding"],
            }
            for doc in documents
        ]
        errors = self.client.insert_rows_json(self.full_table_id, rows)
        if errors:
            raise RuntimeError(f"BigQuery insert errors: {errors}")

    # ── Read ──────────────────────────────────────────────────────────────────

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        auto_fallback: bool = False,
    ) -> list[dict]:
        """
        Retrieve top-k semantically similar chunks via parameterized VECTOR_SEARCH.

        Set ``auto_fallback=True`` to query ``count_documents()`` and force
        exact brute-force search when the table has fewer than ``IVF_MIN_ROWS`` rows.
        """
        options_sql = ""
        if auto_fallback:
            mode = select_search_mode(row_count=self.count_documents(), ivf_min_rows=IVF_MIN_ROWS)
            if mode == "exact":
                options_sql = ",\n                options        => '{\"use_brute_force\": true}'"
            else:
                options_sql = (
                    ",\n                options        => '{\"fraction_lists_to_search\": 0.05}'"
                )

        query = f"""
        SELECT
            base.id,
            base.content,
            base.source,
            base.metadata,
            distance
        FROM
            VECTOR_SEARCH(
                TABLE `{self.full_table_id}`,
                'embedding',
                (SELECT @query_embedding AS embedding),
                top_k          => @top_k,
                distance_type  => 'COSINE'{options_sql}
            )
        ORDER BY distance ASC
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ArrayQueryParameter("query_embedding", "FLOAT64", query_embedding),
                bigquery.ScalarQueryParameter("top_k", "INT64", top_k),
            ]
        )
        results = self.client.query(query, job_config=job_config).result()
        return [
            {
                "id": row.id,
                "content": row.content,
                "source": row.source,
                "metadata": json.loads(row.metadata or "{}"),
                "distance": row.distance,
            }
            for row in results
        ]

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 5,
        rrf_k: int = 60,
    ) -> list[dict]:
        """
        Dual-stage hybrid retrieval combining lexical keyword search and semantic
        vector search, unified via Reciprocal Rank Fusion (RRF, k=60).
        """
        semantic_results = self.similarity_search(query_embedding, top_k=top_k * 2)

        lexical_query = f"""
        SELECT
            id,
            content,
            source,
            metadata
        FROM
            `{self.full_table_id}`
        WHERE
            LOWER(content) LIKE CONCAT('%', LOWER(@term), '%')
        LIMIT @limit
        """
        job_config = bigquery.QueryJobConfig(
            query_parameters=[
                bigquery.ScalarQueryParameter("term", "STRING", query_text),
                bigquery.ScalarQueryParameter("limit", "INT64", top_k * 2),
            ]
        )
        lexical_results = [
            {
                "id": row.id,
                "content": row.content,
                "source": row.source,
                "metadata": json.loads(row.metadata or "{}"),
                "distance": 0.5,
            }
            for row in self.client.query(lexical_query, job_config=job_config).result()
        ]

        scores: dict[str, float] = {}
        doc_map: dict[str, dict] = {}

        for rank, doc in enumerate(semantic_results, start=1):
            doc_id = doc["id"]
            doc_map[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

        for rank, doc in enumerate(lexical_results, start=1):
            doc_id = doc["id"]
            if doc_id not in doc_map:
                doc_map[doc_id] = doc
            scores[doc_id] = scores.get(doc_id, 0.0) + (1.0 / (rrf_k + rank))

        ranked_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)[:top_k]
        fused_results = []
        for doc_id in ranked_ids:
            item = dict(doc_map[doc_id])
            item["rrf_score"] = round(scores[doc_id], 6)
            fused_results.append(item)

        return fused_results

    def count_documents(self) -> int:
        query = f"SELECT COUNT(*) AS n FROM `{self.full_table_id}`"
        result = self.client.query(query).result()
        return next(iter(result)).n
