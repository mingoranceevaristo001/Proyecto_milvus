# Milvus Lite: buscador semántico local de apuntes

**Autor:** Evaristo Mingorance Ruiz  
**Opción:** Milvus Lite (n.º 6)  
**Caso de uso:** buscador semántico de apuntes del ciclo.

## Objetivo
Cargar 240 fragmentos en español con metadatos y consultar por significado. Incluye top-k, filtro escalar, persistencia, actualización, borrado y evaluación de diez consultas.

## Ficha técnica (CR.2.2)
- **Tipo:** base de datos vectorial embebida/local.
- **Implementación:** motor Milvus principalmente Go/C++; interfaz Python mediante PyMilvus.
- **Licencia:** Apache 2.0.
- **Índices:** varían según versión. Versiones anteriores de Lite documentaban FLAT; documentación actual enumera FLAT, HNSW, IVF y otras opciones. Verifica tu build instalada.
- **Métricas:** COSINE, L2 y producto interno (IP) para vectores densos.
- **Filtros:** filtros escalares por metadatos, por ejemplo `category == "Milvus"`.
- **Persistencia:** fichero local `data/milvus_demo.db`.
- **Búsqueda híbrida:** Milvus Lite 3.2.2 documenta búsqueda híbrida densa + dispersa; esta demo no la implementa, se centra en búsqueda densa.
- **Escalado:** Lite es local; Standalone/Distributed permiten despliegue servidor y clúster.
- **Clientes:** PyMilvus/Python y SDKs para Java, Go, Node.js y REST según modalidad.

## Caso de uso (CR.2.3)
Un estudiante formula preguntas en lenguaje natural para localizar explicaciones en sus apuntes. Se elige Milvus Lite por su instalación sencilla y persistencia local. El modelo `paraphrase-multilingual-MiniLM-L12-v2` admite español y genera embeddings de 384 dimensiones. Se usa COSINE con embeddings normalizados para comparar su orientación semántica.

## Instalación
Recomendado: Python 3.10 o superior.

**Windows PowerShell**
```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
**Linux/macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```
Comprueba versiones:
```bash
python --version
pip show pymilvus milvus-lite sentence-transformers
```
No hace falta Docker. Versiones fijadas para la base: PyMilvus 3.0.4 y Milvus Lite 3.2.2, siguiendo la guía oficial. La primera ejecución necesita Internet para descargar el modelo; después la inferencia se ejecuta localmente. En Windows, instala también `milvus-lite` explícitamente (ya está incluido en `requirements.txt`).

## Ejecución (CR.2.4)
Desde la raíz:
```bash
python src/demo.py --rebuild
```
Se cargan los 240 documentos y se abre una consola interactiva; escribe `salir` para terminar. Filtro:
```bash
python src/demo.py --category "Milvus"
```
CRUD:
```bash
python src/demo.py --crud
```
Comparación opcional FLAT frente a HNSW (Milvus Lite 3.2.2):
```bash
python src/comparar_indices.py
```
Genera `resultados/comparacion_indices.json` con Recall@5, latencia media y tiempo de creación del índice/carga.
Se inserta un registro temporal, se actualiza con `upsert`, se recupera y se elimina. Para demostrar persistencia, cierra y vuelve a ejecutar `python src/demo.py` sin `--rebuild`. La colección está en `data/milvus_demo.db`.

## Evaluación (CR.2.5)
`data/consultas.json` incluye diez consultas y un documento esperado por consulta. El programa calcula:
- **Recall@5:** fracción de consultas cuyo documento esperado aparece en los cinco primeros resultados.
- **Latencia media:** incluye embedding de consulta y búsqueda.
- **Tiempo de indexación:** generación de embeddings e inserción de los 240 registros.

Los resultados reales se escriben en `resultados/evaluacion.json`, incluyendo tiempo de indexación (embedding + inserción). Ejecuta en tu ordenador para obtener medidas reales; no se inventan cifras. Para comparar índices, ejecuta además `python src/comparar_indices.py`; FLAT es exacto y HNSW es aproximado, con parámetros `M=16`, `efConstruction=100` y `ef=64`.

### Fila para la tabla comparativa
| Opción | Tipo | Licencia | Índices | Filtros | Persistencia | Recall@5 | Latencia media | Cuándo elegirla |
|---|---|---|---|---|---|---|---|---|
| Milvus Lite | Embebida/local | Apache 2.0 | FLAT, HNSW, IVF_FLAT, IVF_SQ8, HNSW_SQ, AUTOINDEX (según Lite 3.2.2) | Sí, metadatos escalares | Fichero .db | Completar tras ejecutar | Completar tras ejecutar | Prototipos locales y transición a Milvus servidor |

## Guion de demo (4 minutos)
1. `python src/demo.py --rebuild`: mostrar la carga de 240 documentos.
2. Consultar “¿Qué es HNSW?” y explicar los resultados semánticos.
3. Reiniciar sin `--rebuild` para demostrar persistencia.
4. `python src/demo.py --crud`: demostrar actualización y borrado.
5. `python src/comparar_indices.py`: enseñar comparación FLAT/HNSW (si ya está ejecutada).
6. Enseñar JSON de evaluación y comparación.

## Limitaciones
Lite está orientado a desarrollo y cargas locales; no sustituye un clúster distribuido. El corpus es sintético y académico. Como ampliación: búsqueda híbrida o RAG con LLM local.

## Fuentes oficiales
- https://milvus.io/docs/milvus_lite.md
- https://milvus.io/docs/metric.md
- https://milvus.io/docs/single-vector-search.md
- https://huggingface.co/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
- https://github.com/milvus-io/pymilvus

**Antes de entregar:** instala dependencias, ejecuta la demo, guarda métricas reales y comprueba el funcionamiento en el ordenador de la presentación.


## Versiones reproducibles
- PyMilvus: 3.0.4
- Milvus Lite: 3.2.2
- Python: 3.10 o superior (usar una versión compatible con las ruedas de dependencias de tu sistema).
- Sentence Transformers: rango `>=3.0.0,<6.0.0`; NumPy: `>=1.26.0,<3.0.0`.
La versión exacta instalada de las dos últimas se registra con `pip show` o `pip freeze`.
