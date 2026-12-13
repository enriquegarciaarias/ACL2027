# H5 · Contraste de orden claims → decision (E15)

**Fecha de fijación:** 2026-12-12, antes de generar ninguna respuesta
claims-first.
**Estado:** ejecutado (2026-12-12). Prompt, runner y tests implementados. El
P0 mecánico se comprobó en local (`prompt=1.000`, `order=1.000` en `C0` y
`C4` para los dos modelos) y el P0 de manipulación se cumplió en las 1.634
llamadas (`claims_before_decision=1.000`). Los resultados están en §9. No se ha
modificado H5, su veredicto, el prompt publicado, la firma, las condiciones ni
`config.json`.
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

## 9. Resultados (2026-12-12)

**Ejecución.** Se completaron las 1.634 llamadas: 847 en el 7b (424 en `C0`,
423 en `C4`) y 787 en el 14b (424 en `C0`, 363 en `C4`). El 7b dejó 840 filas
pareadas válidas (7 respuestas generadas inválidas y 1 ventana publicada no
elegible); el 14b dejó 787 filas válidas. En el 14b, 61 abstenciones publicadas
de `C4` quedan fuera del pareado. El P0 mecánico pasó (`prompt_match=1.000`,
`prompt_order=1.000`) y el P0 de manipulación también
(`claims_before_decision=1.000`): F1 y F2 no se activan. Los denominadores de
coherencia van de 1.907 a 2.001, así que F3 tampoco se activa
(`MIN_CLAIMS_FOR_RATE=30`).

La tabla siguiente resume las métricas pareadas. `bal` incluye la abstención
como error; la coherencia es la propia de cada respuesta (afirmaciones
claims-first frente a decisión claims-first, o publicadas frente a publicadas).

| Brazo | Cond. | n | `bal` pub.→cf (Δ) | Coherencia pub.→cf (Δ) | Cambios de lado |
|---|---|---|---|---|---:|
| 7b  | `C0` | 424 | 0,907→0,866 (−0,041) | 0,631→0,676 (+0,045) | 45 (10,6 %) |
| 7b  | `C4` | 416 | 0,635→0,777 (+0,142) | 0,568→0,627 (+0,059) | 157 (37,7 %) |
| 7b  | Total | 840 | 0,773→0,822 (+0,049) | 0,600→0,652 (+0,052) | 202 (24,0 %) |
| 14b | `C0` | 424 | 0,888→0,901 (+0,014) | 0,631→0,664 (+0,033) | 14 (3,3 %) |
| 14b | `C4` | 363 | 0,522→0,507 (−0,015) | 0,683→0,710 (+0,027) | 2 (0,6 %) |
| 14b | Total | 787 | 0,765→0,770 (+0,005) | 0,657→0,684 (+0,027) | 16 (2,0 %) |

**Acierto y decisión.** En el 7b, el `bal` agregado sube +0,049
[−0,001; +0,098] y la accuracy +0,095 [0,043; +0,151]; en el 14b, el `bal`
cambia +0,005 [−0,015; +0,026] y la accuracy −0,003 [−0,016; +0,010]. La
coherencia sube +0,052 [0,031; +0,072] en el 7b y +0,027 [0,010; +0,044] en el
14b. El cambio del 7b se concentra en `C4`: 146 ventanas pasan de `stress`
publicado a `non-stress` claims-first y 11 al revés; en `C0` el saldo es 12 y
33. El 14b cambia poco: 3 `stress`→`non-stress` y 13
`non-stress`→`stress` en total, con 2 y 0 en `C4`. La reconstrucción con la
firma reproduce la decisión claims-first en 0,728 (7b, `C4`) y 0,994 (14b,
`C4`); frente a la publicada, 0,510 y 0,989. En `C0`, las parejas son
0,774/0,724 y 0,778/0,759.

**Lectura.** El 7b se ajusta a la segunda fila de §5: las decisiones cambian y
`bal`/coherencia claims-first mejoran, sobre todo en `C4`. Eso es compatible con
que la decisión-first esté restringiendo las afirmaciones, pero no prueba que la
decisión se formara antes en el modelo. El `bal` agregado no es concluyente
(el IC incluye cero) aunque la accuracy sí; la mejora no es uniforme porque en
`C0` el 7b empeora. El 14b no encaja en una sola fila: decisiones casi
estables, `bal` sin cambio y coherencia +0,027; se reporta como efecto menor.
En conjunto, E15 **no confirma ni refuta** la «racionalización posterior»; deja
el orden de salida como una fuente de sensibilidad del instrumento en el 7b
degradado y mantiene el veredicto de H5 sin cambios.

## 10. Relación con el paper

El contraste se incorporó al paper §4.2 como análisis exploratorio
preespecificado, con su IC y su límite de alcance: no identifica el orden
interno ni cambia el veredicto de H5. La formulación anterior, que lo dejaba
como extensión pendiente, se sustituyó por los resultados de §9.
