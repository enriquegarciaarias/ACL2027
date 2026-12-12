# H5 · Contraste de orden claims → decision (E15)

**Fecha de fijación:** 2026-12-12, antes de generar ninguna respuesta
claims-first.
**Estado:** especificación cerrada; prompt, runner y tests implementados. El
P0 mecánico se comprobó en local (`prompt=1.000`, `order=1.000` en `C0` y
`C4` para los dos modelos). **Las llamadas del corpus no se han ejecutado**: el
job debe lanzarse en el servidor (ver §7). Solo se hizo un smoke aislado de una
llamada con `qwen2.5:7b` en `/tmp/opencode/order_smoke`, sin usar esos datos
como resultado. No se ha modificado H5, su veredicto, el prompt publicado, la
firma, las condiciones ni `config.json`.
**Complementa a:** [`h5_claims_only.md`](h5_claims_only.md) §7, donde se
declara que el piloto sin token de decisión **no** es equivalente a invertir el
orden, y al párrafo de fidelidad de `paper/ACL2027` §4.2.

---

## 1. Pregunta

El prompt publicado pide la salida en este orden: `decision`, `confidence`,
`claims`, `reasoning`. En un decoder autorregresivo, las afirmaciones se
generan después de la decisión. El paper interpreta la coherencia como una
relación de **apoyo normativo**, no causal, y evita afirmar que la decisión
preceda causalmente a las afirmaciones. La frase «racionalización posterior»
describe una hipótesis sobre el orden interno, no un resultado identificado.

La pregunta de este contraste es operativa:

> **Si se piden primero las afirmaciones y después la decisión, ¿cambian la
> decisión, su acierto o la coherencia entre afirmaciones y decisión?**

El contraste no observa el cómputo interno. Manipula el **orden de la salida**
y mide si esa manipulación cambia el comportamiento observable. Es una
condición necesaria, no suficiente, para sostener una lectura causal.

## 2. Por qué no basta el piloto claims-only

El piloto [`h5_claims_only.md`](h5_claims_only.md) elimina el token de
decisión y reconstruye la clase con la firma externa. Muestra que las
afirmaciones no contienen por sí solas la decisión publicada, sobre todo bajo
degradación. Pero **no deja que el modelo decida después de sus afirmaciones**:
la reconstrucción la hace una regla fija. Por eso no responde a la pregunta de
este documento. El contraste de orden conserva la decisión en la salida y
cambia solo su posición.

## 3. Diseño

- **Modelos primarios:** `qwen2.5:7b` (brazo primario) y `qwen3:14b` (brazo
  secundario).
- **Condiciones:** `C0_clean` y `C4_total_eda`.
- **Sujetos:** los 12 de evaluación (`S5`–`S17`, sin `S12`).
- **Representación:** numérica, variante binaria `schmidt` sin temperatura,
  idéntica al corpus primario.
- **Unidad:** una llamada por ventana elegible y condición. Son **847**
  llamadas en el 7b (424 en `C0`, 423 en `C4`) y **787** en el 14b (424 en
  `C0`, 363 en `C4`): **1.634** en total.
- **Manipulación:** se conserva el prefijo del prompt publicado byte a byte
  (tarea, few-shot, features y ventana). Solo cambia el bloque final:

  ```json
  {
    "claims": [
      {"metric": "<feature>", "channel": "<modality>", "direction": "increase|decrease|stable", "magnitude": "low|medium|high"}
    ],
    "decision": "stress" | "non-stress" | "abstain",
    "confidence": <integer 0-100>,
    "reasoning": "<brief explanation>"
  }
  ```

  Se añaden dos reglas: «Write the claims first» y «Only after the claims,
  choose the decision that follows from them». Las demás reglas son las mismas.
- **Muestreo:** mismo `seed=42`, temperatura 0,3 y `num_ctx` del corpus
  primario; sin cascada.
- **P0 mecánico:** el prompt reconstruido debe coincidir con el publicado y la
  clave `claims` debe aparecer antes que `decision` en el prompt. Se comprueba
  sin LLM y aborta antes de gastar llamadas.
- **P0 de manipulación:** en la salida cruda, `"claims"` debe aparecer antes
  que `"decision"`. Se registra `claims_before_decision` por respuesta y se
  reporta la tasa. Si el modelo no respeta el orden, la manipulación es débil y
  se declara.

## 4. Métricas

Todas son **pareadas por ventana** contra la respuesta publicada de la misma
ventana y condición.

1. **Decisión.** Acuerdo con la publicada, `bal` con abstención como error,
   cobertura y tabla de confusión de lados (`stress`/`non-stress`).
2. **Cambio de lado.** Número y tasa de ventanas en que la decisión claims-first
   cambia de lado respecto de la publicada; se conserva la dirección del cambio.
3. **Coherencia propia.** Claims-first: afirmaciones claims-first frente a la
   decisión claims-first. Publicada: afirmaciones publicadas frente a decisión
   publicada. Es la misma regla de firma congelada de H5.
4. **Coherencia cruzada.** Afirmaciones claims-first frente a la decisión
   publicada. Separa «cambian las afirmaciones» de «cambia la decisión».
5. **Reconstrucción.** Aplicar la regla de firma a las afirmaciones
   claims-first y comparar con la decisión claims-first y con la publicada.
6. **Inferencia.** Para `Δbal`, `Δaccuracy` y `Δcoherencia` se usa bootstrap
   por **sujeto** (2.000 remuestreos, semilla 20261212), no por ventana. El
   intervalo es descriptivo: este contraste es exploratorio y no altera el
   veredicto de H5.

## 5. Lecturas posibles (fijadas antes de ver los datos)

| Patrón | Lectura |
|---|---|
| Decisiones y coherencia estables | El orden de salida no explica el comportamiento; la lectura de «racionalización posterior» queda sin apoyo y no debe usarse como conclusión |
| Decisiones cambian y `bal`/coherencia claims-first mejoran | La decisión-first podría estar restringiendo las afirmaciones; compatible con un coste de la justificación posterior, sin probar el mecanismo interno |
| Decisiones cambian y `bal`/coherencia claims-first empeoran | El orden es una fuente de sensibilidad del instrumento; no autoriza a leer la contradicción publicada como fallo posterior |

No se fija una predicción direccional: las tres respuestas son informativas y
tienen implicaciones distintas. El contraste no se usa para confirmar H5.

## 6. Falsadores y límites

- **F1 (manipulación):** menos del 90 % de las salidas con `claims` antes de
  `decision` → la manipulación no se sostiene; se reporta y no se interpreta.
- **F2 (input):** el prompt reconstruido no coincide con el publicado → se
  aborta antes de llamar al modelo.
- **F3 (coherencia):** si el denominador de coherencia es menor que el mínimo
  (`MIN_CLAIMS_FOR_RATE`), la tasa se marca insuficiente y no se compara.
- **Límite de alcance:** se manipula el orden de la **salida**, no el orden del
  cómputo interno. Aunque el orden cambie el comportamiento, no se puede
  concluir que la decisión se formara antes en el modelo.
- **Límite de cobertura:** solo dos modelos, dos condiciones y representación
  numérica. No se generaliza a textual, a `C1`, `C2`, `C3` o `C5`.
- **Sin validación humana:** la coherencia se mide con la regla de firma; no es
  una auditoría humana de la explicación.

## 7. Ejecución

El runner tiene tres fases: `export`, `generate` y `evaluate`. `generate`
ejecuta `export` si los manifiestos no existen o no coinciden con el modelo,
las condiciones y los sujetos. El comando de generación ya incluye el P0.

En el servidor, desde el repositorio actualizado, los jobs se lanzan con el
lanzador (no con `python main.py` en el nodo de login):

```bash
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc GENERATE --experiment order --subject WESAD --model qwen2.5:7b
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc EVALUATE --experiment order --subject WESAD --model qwen2.5:7b
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc GENERATE --experiment order --subject WESAD --model qwen3:14b
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc EVALUATE --experiment order --subject WESAD --model qwen3:14b
```

Para un piloto de una sola ventana por condición antes del barrido:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh -- --proc GENERATE --experiment order --subject WESAD --model qwen2.5:7b --max-windows 1
```

El `--dry-run` del plan (sin LLM) se puede consultar con:

```bash
python scripts/run_h5_order.py --phase generate --model qwen2.5:7b --dry-run
```

En el servidor, ese `--dry-run` debe ir a un nodo de cálculo (importa numpy);
no al nodo de login.

## 8. Artefactos

- `results/output/WESAD/PHASE2/claims_first/qwen2_5_7b/`
- `results/output/WESAD/PHASE2/claims_first/qwen3_14b/`
- `p0_export.json`: P0 mecánico y hashes del prompt.
- `summary.json`: llamadas, caché y errores por sujeto.
- `claims_first_report.json`: métricas por condición, pooled y bootstrap.
- `claims_first_rows.jsonl`: filas pareadas para auditoría.

## 9. Relación con el paper

Mientras este contraste no se ejecute, el paper **no** presenta la
«racionalización posterior fallida» como conclusión: el resumen y la discusión
la formulan como una hipótesis sobre el orden causal interno y remiten a este
contraste como extensión. Si los resultados se incorporan, se hará como
análisis exploratorio preespecificado, con su IC y su límite de alcance, sin
cambiar el veredicto de H5.
