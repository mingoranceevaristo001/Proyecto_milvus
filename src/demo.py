from pathlib import Path
import json
import time
import argparse
import statistics
from datetime import datetime, timezone
from uuid import uuid4

from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "milvus_demo.db"
DATA = ROOT / "data" / "apuntes_240.json"
TESTS = ROOT / "data" / "consultas.json"
COLLECTION = "apuntes_ciclo"
QUERY_HISTORY_COLLECTION = "historial_consultas"
EMBEDDING_DIMENSION = 384
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encode(model, texts):
    return model.encode(texts, normalize_embeddings=True).astype("float32")


def unique_results(results, limit):
    unique = []
    seen_texts = set()

    for result in results:
        text = " ".join(result.get("entity", {}).get("text", "").split()).casefold()
        if text and text in seen_texts:
            continue
        if text:
            seen_texts.add(text)
        unique.append(result)
        if len(unique) == limit:
            break

    return unique


def save_interactive_queries(output, queries):
    output.parent.mkdir(parents=True, exist_ok=True)
    report = load_json(output) if output.exists() else {}
    report["consultas_interactivas"] = queries
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def ensure_query_history_collection(client):
    if not client.has_collection(collection_name=QUERY_HISTORY_COLLECTION):
        client.create_collection(
            collection_name=QUERY_HISTORY_COLLECTION,
            dimension=EMBEDDING_DIMENSION,
            id_type="string",
            max_length=128,
            metric_type="COSINE",
        )


def save_query_record(
    client,
    model,
    query,
    top5_ids,
    latency_ms,
    source,
    expected_id=None,
    hit=None,
):
    record_id = uuid4().hex
    record = {
        "id": record_id,
        "vector": encode(model, [query])[0].tolist(),
        "query": query,
        "top5_ids": top5_ids,
        "latency_ms": latency_ms,
        "source": source,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    if expected_id is not None:
        record["expected_id"] = expected_id
    if hit is not None:
        record["hit"] = hit

    client.insert(
        collection_name=QUERY_HISTORY_COLLECTION,
        data=[record],
    )
    return record_id


def search(client, model, query, k=5, category=None):
    vector = encode(model, [query])[0].tolist()
    kwargs = {}
    if category:
        safe = category.replace("\\", "\\\\").replace("'", "\\'")
        kwargs["filter"] = f"category == '{safe}'"

    if k <= 0:
        return []

    results = client.search(
        collection_name=COLLECTION,
        data=[vector],
        anns_field="vector",
        limit=k,
        search_params={"metric_type": "COSINE"},
        output_fields=["title", "text", "category", "author", "date"],
        **kwargs,
    )[0]
    return unique_results(results, k)


def evaluate(client, model):
    tests = load_json(TESTS)
    latencies = []
    hits = []
    detail = []

    for test in tests:
        start = time.perf_counter()
        results = search(client, model, test["query"], 5)
        elapsed = (time.perf_counter() - start) * 1000

        ids = [result["id"] for result in results]
        found = test["expected_id"] in ids
        latencies.append(elapsed)
        hits.append(int(found))
        detail.append({
            "query": test["query"],
            "expected_id": test["expected_id"],
            "top5_ids": ids,
            "hit": found,
            "latency_ms": round(elapsed, 3),
        })
        save_query_record(
            client,
            model,
            test["query"],
            ids,
            round(elapsed, 3),
            "evaluacion",
            expected_id=test["expected_id"],
            hit=found,
        )

    return {
        "recall_at_5": round(sum(hits) / len(hits), 4) if hits else 0.0,
        "precision_at_5": round(
            sum(hits) / (5 * len(hits)), 4
        ) if hits else 0.0,
        "latencia_media_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "consultas": detail,
        "nota": (
            "La evaluación usa un documento relevante esperado por consulta. "
            "Recall@5 indica si ese documento aparece en los cinco primeros. "
            "Precision@5 se calcula como documentos esperados recuperados / "
            "total de posiciones evaluadas."
        ),
    }


def crud_demo(client, model):
    row = {
        "id": "crud_temporal",
        "title": "Registro temporal CRUD",
        "text": "Texto inicial para comprobar las operaciones CRUD.",
        "category": "Prueba",
        "author": "Demo",
        "date": "2026-12-04",
    }
    row["vector"] = encode(model, [row["text"]])[0].tolist()

    # Create
    client.upsert(collection_name=COLLECTION, data=[row])
    print("CREATE: documento temporal insertado.")

    # Read
    created = client.get(collection_name=COLLECTION, ids=["crud_temporal"])
    print("READ: documento recuperado:", created)

    # Update (upsert reemplaza el registro con el mismo ID)
    row["text"] = "Contenido actualizado mediante upsert para demostrar CRUD."
    row["vector"] = encode(model, [row["text"]])[0].tolist()
    client.upsert(collection_name=COLLECTION, data=[row])
    updated = client.get(collection_name=COLLECTION, ids=["crud_temporal"])
    print("UPDATE: documento actualizado:", updated)

    # Delete
    client.delete(collection_name=COLLECTION, ids=["crud_temporal"])
    print("DELETE: documento temporal eliminado.")


def main():
    parser = argparse.ArgumentParser(description="Buscador local Milvus Lite")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Recrear colección y cargar los 240 apuntes",
    )
    parser.add_argument(
        "--crud",
        action="store_true",
        help="Demostrar operaciones CRUD",
    )
    parser.add_argument(
        "--category",
        default=None,
        help="Filtro opcional por categoría, por ejemplo: Redes",
    )
    args = parser.parse_args()

    print("Cargando modelo de embeddings...")
    model = SentenceTransformer(MODEL_NAME)
    client = MilvusClient(uri=str(DB))

    try:
        exists = client.has_collection(collection_name=COLLECTION)

        if exists and args.rebuild:
            print("Eliminando colección anterior...")
            client.drop_collection(collection_name=COLLECTION)
            exists = False

        indexing_seconds = None

        if not exists:
            print("Creando colección...")
            client.create_collection(
                collection_name=COLLECTION,
                dimension=EMBEDDING_DIMENSION,
                id_type="string",
                max_length=128,
                metric_type="COSINE",
            )

        if args.rebuild or not exists:
            documents = load_json(DATA)
            start_index = time.perf_counter()
            vectors = encode(model, [doc["text"] for doc in documents])
            records = [
                {**doc, "vector": vector.tolist()}
                for doc, vector in zip(documents, vectors)
            ]

            for offset in range(0, len(records), 64):
                client.upsert(
                    collection_name=COLLECTION,
                    data=records[offset:offset + 64],
                )

            indexing_seconds = time.perf_counter() - start_index
            print(
                f"Indexados {len(records)} documentos "
                f"en {indexing_seconds:.2f} segundos."
            )
        else:
            print("Colección local existente: se reutilizan los datos persistidos.")

        # FIX PRINCIPAL:
        # Una colección puede existir pero estar en estado RELEASED.
        # Hay que cargarla antes de search(), get() o query().
        print("Cargando la colección en Milvus...")
        client.load_collection(collection_name=COLLECTION)
        print("Colección cargada correctamente.")
        ensure_query_history_collection(client)

        if args.crud:
            crud_demo(client, model)

        output = ROOT / "resultados" / "evaluacion.json"
        interactive_queries = []

        while True:
            query = input("\nConsulta (o 'salir'): ").strip()
            if query.lower() in {"salir", "exit", "quit"}:
                break
            if not query:
                continue

            start = time.perf_counter()
            results = search(client, model, query, 5, args.category)
            elapsed = (time.perf_counter() - start) * 1000
            interactive_queries.append({
                "query": query,
                "top5_ids": [result["id"] for result in results],
                "latency_ms": round(elapsed, 3),
            })
            save_query_record(
                client,
                model,
                query,
                interactive_queries[-1]["top5_ids"],
                round(elapsed, 3),
                "interactiva",
            )
            save_interactive_queries(output, interactive_queries)

            if not results:
                print("No se han encontrado resultados.")
                continue

            for rank, hit in enumerate(results, 1):
                entity = hit.get("entity", {})
                print(
                    f"\n{rank}. {entity.get('title')} "
                    f"| similitud={hit['distance']:.4f}"
                )
                print(
                    f"   Categoría: {entity.get('category')} "
                    f"| Autor: {entity.get('author')}"
                )
                print(f"   {entity.get('text', '')[:300]}")

        print("\nEjecutando evaluación de las 10 consultas...")
        report = evaluate(client, model)
        report["tiempo_indexacion_segundos"] = (
            round(indexing_seconds, 3)
            if indexing_seconds is not None
            else None
        )
        report["nota_indexacion"] = (
            "Incluye generación de embeddings e inserción; "
            "null si se abrió una colección ya existente."
        )
        report["consultas_interactivas"] = interactive_queries
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        print(f"\nRecall@5: {report['recall_at_5']:.1%}")
        print(f"Precision@5: {report['precision_at_5']:.1%}")
        print(f"Latencia media: {report['latencia_media_ms']:.2f} ms")
        print(
            "Tiempo de indexación:",
            f"{report['tiempo_indexacion_segundos']} s",
        )
        print("Informe guardado en:", output)

    finally:
        client.close()


if __name__ == "__main__":
    main()
