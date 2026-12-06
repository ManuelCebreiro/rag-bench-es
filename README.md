# rag-bench-es

**Comparativa abierta de técnicas RAG sobre documentos en español.**
Mismo corpus, mismas preguntas y mismas métricas para todos los métodos, para saber con números cuál funciona mejor y por qué.

Corpus inicial: el **Estatuto de los Trabajadores** (Real Decreto Legislativo 2/2015), descargado de la [API de datos abiertos del BOE](https://www.boe.es/datosabiertos/api/api.php).

## Resultados

<!-- RESULTADOS:INICIO -->
![resultados](results/resultados.png)

| Método | Acierto | Ganancia vs. sin RAG | Acierto en lo que no sabía | Recall@k | MRR | Fidelidad | Alucinación ↓ | No responde ↓ | Llamadas LLM | Seg/pregunta |
|---|---|---|---|---|---|---|---|---|---|---|
| `hybrid_rerank` | 100 % | +80 pts | 100 % | 100 % | 1.00 | 100 % | — | 0 % | 1 | 35.81 |
| `bm25` | 80 % | +60 pts | 75 % | 100 % | 0.87 | 75 % | — | 20 % | 1 | 15.98 |
| `closed_book` | 20 % | — | 0 % | — | — | — | — | 60 % | 1 | 17.51 |

**Acierto por tipo de pregunta**

| Método | simple |
|---|---|
| `hybrid_rerank` | 100 % |
| `bm25` | 80 % |
| `closed_book` | 20 % |

_Modelo: qwen2.5:7b · preguntas: 5 · k = 5_

_"Acierto en lo que no sabía" se calcula solo sobre las 4 preguntas que el modelo falló sin documentos (`closed_book`): ahí todo acierto se debe al RAG._
<!-- RESULTADOS:FIN -->

## Cómo funciona

Cada pregunta recorre el mismo camino, y solo cambia el paso 2:

```
1. Ingesta        BOE (XML) → artículos limpios → trozos          ragbench/ingest/
2. Recuperación   cada método busca a su manera                     ragbench/retrievers/
3. Generación     el LLM responde SOLO con lo recuperado            ragbench/generate.py
4. Evaluación     recall, acierto, fidelidad, alucinación, coste    ragbench/eval/metrics.py
5. Informe        tabla + gráfica + este README                     ragbench/report.py
```

## Métodos incluidos

| Método | Idea |
|---|---|
| `closed_book` | Sin documentos. Mide lo que el modelo ya sabe: si un RAG no lo supera, no aporta nada. |
| `bm25` | Búsqueda por palabras clásica, con stemming en español. |
| `dense_naive` | El RAG "de tutorial": trozos de 1000 caracteres sin respetar artículos + vectores. |
| `dense` | Vectores con trozos que respetan los artículos de la ley. |
| `hybrid` | BM25 + vectores fusionados con Reciprocal Rank Fusion. |
| `hybrid_rerank` | Híbrida + un cross-encoder que reordena los 30 mejores candidatos. |
| `hyde` | El LLM inventa una respuesta con estilo de ley y se busca por parecido a ella. |
| `multiquery` | El LLM reformula la pregunta 3 veces y se fusionan las búsquedas. |
| `parent_article` | Busca con trozos pequeños pero entrega el artículo completo. |
| `crossref_graph` | GraphRAG ligero: añade los artículos citados por los encontrados ("según el artículo 49…"). |
| `agentic` | El LLM decide qué buscar en un bucle de hasta 3 búsquedas. |
| `full_context` | Sin búsqueda: la ley entera en el prompt (solo modelos de contexto largo; no se ejecuta por defecto). |

## Métricas

| Métrica | Qué responde |
|---|---|
| **Acierto** | ¿La respuesta es correcta? Lo decide un LLM juez comparando con la respuesta de referencia. |
| **Ganancia vs. sin RAG** | Acierto del método menos el de `closed_book`. Lo que aporta el RAG por encima de lo que el modelo ya sabía. |
| **Acierto en lo que no sabía** | Acierto solo en las preguntas que el modelo falló sin documentos. Ahí cualquier acierto se debe al RAG. |
| **Recall@k** | De los artículos necesarios, ¿qué parte estaba entre los k primeros resultados? |
| **MRR** | ¿En qué posición salió el primer resultado bueno? |
| **Fidelidad** | ¿Todo lo que dice sale del contexto, o añade cosas de fuera? |
| **Alucinación ↓** | En preguntas sin respuesta en la ley, % de veces que se inventa algo en vez de decir NO CONSTA. |
| **No responde ↓** | En preguntas con respuesta, % de veces que dice NO CONSTA por exceso de prudencia. |
| **Llamadas LLM / Seg** | El coste: un método un 2 % mejor pero 5 veces más caro puede no merecer la pena. |

Tipos de pregunta: `simple` (el dato está en un sitio), `multisalto` (hay que unir varios artículos) y `sin_respuesta` (la ley no lo dice).

## Corpus

| Corpus | Para qué sirve |
|---|---|
| Estatuto de los Trabajadores (BOE) | **Control.** Los modelos ya lo conocen: mide cuánto aporta el RAG cuando el modelo "ya sabe". |
| Convenio de hostelería de A Coruña 2025-2029 (BOP, nov. 2026) | **Prueba real.** Publicado después del entrenamiento de casi todos los modelos, y en gallego: preguntas en castellano sobre un texto en gallego. |

## Puesta en marcha

Requisitos: Python 3.10+. Para el LLM, [Ollama](https://ollama.com) en local o cualquier API compatible con OpenAI.

```bash
pip install -r requirements.txt
cp .env.example .env            # elige modelo y endpoint

ollama pull qwen2.5:7b          # si usas Ollama

make data                       # descarga el Estatuto del BOE y lo trocea
make test                       # prueba de humo, sin LLM ni internet
make run LIMIT=5                # prueba rápida con 5 preguntas
make run                        # benchmark completo
```

Los modelos de embeddings y de reranking se descargan solos la primera vez y funcionan en CPU.

### Revisar y ampliar las preguntas

Las preguntas de `data/preguntas_et.jsonl` vienen con `"revisada": false`. **Hay que comprobarlas contra el texto vigente** antes de publicar resultados:

```bash
make review                     # te enseña cada pregunta con su artículo al lado
make questions N=20             # genera 40 preguntas nuevas con el LLM (luego, a revisar)
python -m ragbench.run --only-reviewed
```

### Usar otro documento

```bash
BOE_ID=BOE-A-1994-26003 make data              # cualquier norma consolidada (esta es la Ley de Arrendamientos Urbanos)
python -m ragbench.ingest.pdf mi_documento.pdf # o un PDF propio
```

## Añadir tu propio método

1. Crea una clase que herede de `Method` en `ragbench/retrievers/` e implementa `retrieve(question) -> list[Passage]`.
2. Regístrala en `ragbench/retrievers/__init__.py`.
3. `python -m ragbench.run --methods tu_metodo,hybrid_rerank` y compara.

## Limitaciones conocidas (léelas antes de sacar conclusiones)

- **Contaminación.** El Estatuto es muy conocido y los LLM lo han visto al entrenar, por eso existe `closed_book`. Para medir RAG "de verdad" conviene añadir normas recientes o poco conocidas.
- **El juez es un LLM.** Puede equivocarse. Usa como juez un modelo más potente que el que responde (`JUDGE_MODEL`) y revisa a mano una muestra de `results/raw/*.jsonl`.
- **Pocas preguntas = mucho ruido.** Con 30 preguntas, 3 puntos de diferencia no significan nada. Hacen falta cientos para afirmar que un método gana.
- El texto consolidado del BOE no tiene valor jurídico oficial, y nada de esto es asesoramiento legal.

## Licencia

Código: MIT. Texto de la norma: reutilización según las [condiciones del BOE](https://www.boe.es/datosabiertos/).
