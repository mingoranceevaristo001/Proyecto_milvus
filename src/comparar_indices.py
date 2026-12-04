from pathlib import Path
import json, time, statistics
from sentence_transformers import SentenceTransformer
from pymilvus import MilvusClient

ROOT = Path(__file__).resolve().parents[1]
DATA = json.loads((ROOT/"data/apuntes_240.json").read_text(encoding="utf-8"))
TESTS = json.loads((ROOT/"data/consultas.json").read_text(encoding="utf-8"))
DB = ROOT/"data/comparacion_indices.db"
MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

def main():
    model = SentenceTransformer(MODEL_NAME)
    client = MilvusClient(uri=str(DB))
    vectors = model.encode([d["text"] for d in DATA], normalize_embeddings=True).astype("float32")
    records = [{**d, "vector": v.tolist()} for d, v in zip(DATA, vectors)]
    report = {}
    for index_type in ("FLAT", "HNSW"):
        name = f"demo_{index_type.lower()}"
        if client.has_collection(name):
            client.drop_collection(name)
        params = client.prepare_index_params()
        index_options = {} if index_type == "FLAT" else {"M": 16, "efConstruction": 100}
        params.add_index(field_name="vector", index_type=index_type,
                         index_name="vector_index", metric_type="COSINE",
                         params=index_options)
        start_build = time.perf_counter()
        client.create_collection(collection_name=name, dimension=384,
            id_type="string", max_length=128, metric_type="COSINE",
            index_params=params)
        for offset in range(0, len(records), 64):
            client.insert(collection_name=name, data=records[offset:offset+64])
        build_seconds = time.perf_counter() - start_build
        latencies, hits = [], []
        for test in TESTS:
            q = model.encode([test["query"]], normalize_embeddings=True).astype("float32")[0].tolist()
            start = time.perf_counter()
            search_params = {"metric_type":"COSINE"}
            if index_type == "HNSW":
                search_params["params"] = {"ef": 64}
            found = client.search(collection_name=name, data=[q], anns_field="vector",
                limit=5, search_params=search_params)[0]
            latencies.append((time.perf_counter()-start)*1000)
            hits.append(int(test["expected_id"] in [r["id"] for r in found]))
        report[index_type] = {
            "recall_at_5": round(sum(hits)/len(hits),4),
            "latencia_media_busqueda_ms": round(statistics.mean(latencies),3),
            "tiempo_creacion_indice_y_carga_segundos": round(build_seconds,3),
            "parametros": index_options if index_options else {}
        }
    out=ROOT/"resultados"/"comparacion_indices.json"
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(json.dumps(report,ensure_ascii=False,indent=2))
    print("Guardado en",out)
    client.close()

if __name__=="__main__":
    main()
