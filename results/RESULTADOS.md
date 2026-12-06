# Resultados

![resultados](resultados.png)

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
