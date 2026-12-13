# H5 · Claims sin decisión: ¿contienen la decisión? Preregistro

**Fecha de fijación:** 2026-12-08 (antes de generar ninguna respuesta de
claims-only).
**Estado:** especificación **cerrada**; implementación **verificada** (908 tests
y `--dry-run` confirmado) y **ejecutada** el 2026-12-08 (2.058/2.058 llamadas).
Resultados en §9.2; el veredicto de H5 no cambia.
Las predicciones y falsadores de §7–§8 se fijan aquí y no se modifican después
de ver los datos.
**Complementa a:** [`claims_h5.md`](claims_h5.md) §5.5 (el orden de emisión y el
hueco declarado), [`h5_relevancia.md`](h5_relevancia.md) §2 (los cuatro ejes) y
[`h5_suficiencia.md`](h5_suficiencia.md) §12 (consistencia interna).

---

## 1. Pregunta

El esquema de salida emite `decision` **antes** que `claims`
([`response_schema.py`](../sources/phase2/response_schema.py)). En un decoder
autorregresivo, los claims pueden condicionarse en una decisión ya escrita; el
orden causal interno no es observable. La pregunta de este piloto es la
contracara operativa de esa observación:

> **¿Los claims, leídos con una regla fija, contienen la decisión publicada?**

Si la contienen en limpio y dejan de contenerla cuando la evidencia se degrada,
la decisión no es una función de los claims: se apoya en otra cosa. Si la
contienen también en la degradación —incluidos los errores—, el fallo está en
los claims, no en el paso de los claims a la clase.

El piloto **no** pretende demostrar causalidad ni el orden interno. La
manipulación central es que el **token de decisión deja de emitirse**; el
esquema se reduce a `claims`, lo que también retira `confidence` y `reasoning`
(limitación declarada en §10, punto 1). Todo lo anterior al bloque de salida —input,
tarea, few-shot y features— se mantiene **byte a byte** (§5.1).

### 1.1 Por qué ahora

- La **suficiencia** mostró que la evidencia *citada* basta para reproducir la
  decisión (+0,138 en `C0`; +0,433 en `C4` del 7b), pero también que en el
  estrato de error de `C4`/`C5` la rama citada repite `stress` el **96,9 %** de
  las veces. Esa contraprueba reutiliza la respuesta publicada, donde la
  decisión ya estaba emitida.
- La **tasa de coherencia** mostró que en `C4`/`C5` el modelo decide `stress` y cita,
  correctamente, EDA disminuida (z ≈ −3), que es evidencia **en contra** de
  `stress` según la firma.
- Falta separar dos lecturas que hoy comparten los mismos datos: (i) los claims
  son una descripción fiel de la evidencia y la decisión se desacopla de ellos;
  (ii) los claims se generan para justificar una decisión ya tomada y por eso
  cambian cuando el token de decisión no está.

---

## 2. Diseño en tres brazos

Para cada `(sujeto, ventana, condición)` con respuesta publicada usable:

| Brazo | Qué es | Llamadas |
|---|---|---|
| **R** (regla) | Aplicar la regla de §3 a los **claims publicados** del corpus primario. No se llama al modelo | 0 |
| **S** (solo claims) | Mismo prompt e input, pero el esquema de salida **no contiene `decision`**: solo `claims`. Se aplica la misma regla a los claims nuevos | 1 por ventana y condición |
| **N** (nulo) | Permutar las listas de claims de **S** entre ventanas **dentro del mismo sujeto y condición** (semilla fija) y aplicar la regla. Destruye el vínculo ventana–claims y conserva la distribución marginal del sujeto | 0 |

**R** calibra la regla: mide si es capaz de invertir los claims que el modelo ya
emitió con la decisión delante. **S** es la manipulación: los claims se generan
sin token de decisión. **N** es el control: si `S` no supera a `N`, los claims
no aportan información específica de la ventana.

`N` no es una sola permutación: se repite **1.000 veces** con semilla fija.
`bal_fid(N)` es la **media** de esa distribución y `p_perm` su cola
(§4.2).

La comparación `S` frente a `R` no es el estadístico primario (§6): el prompt de
`S` también elimina `confidence` y `reasoning`, así que difiere en más que el
token de decisión. Esa diferencia se declara como limitación (§10, punto 1) y se mide
como descriptivo, no como causal.

---

## 3. Regla de reconstrucción (congelada, sin parámetros nuevos)

Se reutiliza la firma de estrés congelada el 2026-11-21
([`signatures.py`](../sources/phase3/signatures.py), 12 features primarias) y la
misma alineación de `claim_coherence`. No se estima ningún peso.

Para una lista de claims:

1. Normalizar cada `metric` con `claims.normalize_metric`.
2. Para cada claim con `metric` en el conjunto **primario** y `direction` en
   `{increase, decrease}`:
   - `a = sign_of(metric) × (+1 si increase, −1 si decrease)`;
   - `a > 0` → voto `stress`; `a < 0` → voto `non-stress`.
3. `stable` → **neutro** (no vota). Métrica sin firma o fuera del conjunto
   primario → **no vota**.
4. `n_stress` = votos `stress`; `n_nonstress` = votos `non-stress`;
   `n_votes = n_stress + n_nonstress`.
5. Reconstrucción:
   - `n_votes == 0` → **`undetermined`** (no se imputa);
   - `n_stress > n_nonstress` → `stress`;
   - en otro caso (incluido el empate con al menos un voto) → `non-stress`.

**Por qué el empate va a `non-stress`.** La regla implementa «`stress` solo si
la evidencia firmada es netamente positiva». El empate no es evidencia neta y
la clase mayoritaria del corpus es `non-stress` (297/424); imputar `stress` en
el empate introduciría el sesgo contrario. El caso sin ningún voto se separa
(`undetermined`) para no convertir «no dijo nada direccional» en una decisión.

**Conjunto primario, no sensibilidad.** El conjunto primario tiene 8 EDA de 12
features; la reconstrucción está dominada por EDA. Se publican también
`compact` (5 features, 2 EDA) y `no_resp` como **sensibilidad declarada**, no
como parte de la predicción.

---

## 4. Qué se mide

### 4.1 Por ventana

- `side_pub`: lado de la decisión publicada (`stress`/`non-stress`); `abstain` →
  sin lado, se cuenta aparte.
- `side_R`, `side_S`, `side_N`: lado reconstruido en cada brazo, o
  `undetermined`.
- `n_votes`, `n_stress`, `n_nonstress` de cada lista.
- `claims_S`: número de claims de la respuesta nueva; `status_S`
  (`valid_response`/`invalid_output`/`timeout`).
- `extra_keys_S`: claves del JSON distintas de `claims`; en particular
  `decision_leaked` si el modelo emite una decisión aunque no se le pida.
- `coherence_S`, `coherence_R`: tasa de coherencia de cada lista con `side_pub`,
  calculada con las funciones ya publicadas (`claim_coherence`,
  `response_coherence`).

### 4.2 Por condición

- `n_published`, `n_valid_S`, `n_defined_S`, `share_undefined`,
  `n_paired` (lado publicado y `side_S` definidos).
- **`bal_fid(arm)`**: balanced accuracy del lado reconstruido contra
  `side_pub`, con `undetermined` contado como falso negativo del lado
  publicado (misma convención que `bal*` de [`metricas.md`](metricas.md)).
  Es el estadístico **primario** de fidelidad: no está inflado por la clase
  mayoritaria.
- `agreement(arm)`: acuerdo bruto con `side_pub`, con IC de Wilson. Se publica
  al lado de la tasa base (0,700 en `C0`) para que no se lea como mérito.
- **`gap_bal = bal_fid(S) − bal_fid(N)`**, con IC 95 % por bootstrap agrupado
  por sujeto (2.000 remuestreos, semilla 12345).
- `p_perm`: fracción de las 1.000 permutaciones de `N` con
  `bal_fid(N) ≥ bal_fid(S)`.
- `recall_stress`, `recall_nonstress` de la reconstrucción contra `side_pub`.
- `bal_S_truth`: `bal*` de `side_S` contra la **etiqueta real** (secundario,
  descriptivo: ¿los claims-only son más correctos que la decisión publicada?).
- `mean_claims`, `share_stable`, `share_signed`, distribución de `n_votes`.
- `share_decision_leaked`: fracción de respuestas nuevas que incluyen una clave
  `decision` (o `reasoning`) pese a no pedirse. No invalida la respuesta, pero
  se publica: si es alta, la manipulación se debilita (el modelo emite su
  propia decisión y los claims pueden condicionarse en ella).
- `jaccard(S, R)`: solape medio por ventana de pares `(metric, direction)`.
- `coherence_S` y `coherence_R` por lado, con su denominador (solo claims
  firmados; `stable` neutro).

### 4.3 Agregación

Por condición y brazo; IC por sujeto; nunca por ventana. El bootstrap de la
diferencia usa el sujeto como unidad de generalización, igual que el resto del
proyecto.

---

## 5. Prompt de claims-only: delta exacto y verificación P0

### 5.1 Construcción

Se parte del prompt publicado (numérico, `decision_mode="stress_binary"`,
variante `schmidt`, sin temperatura, estandarizado) y se sustituye **solo el
bloque final** que empieza en:

```
Respond ONLY with a JSON object containing exactly these keys:
```

El bloque nuevo es:

```
Respond ONLY with a JSON object containing exactly these keys:

{
  "claims": [
    {"metric": "<feature name>", "channel": "<modality>", "direction": "increase|decrease|stable", "magnitude": "low|medium|high"}
  ]
}

Rules:
- Use only the features provided above. Do not invent data.
- Do not output a decision; report only the feature-level claims that describe the evidence.
- If no feature deviates clearly from the reference, return an empty claims list.
- Each claim must reference a real feature from the input.
- <reglas binarias del prompt publicado, sin cambios>
- Respond with valid JSON only. No markdown, no extra text.
```

Todo lo anterior a esa línea —nota de tarea, few-shot de S2–S4, nota de
estandarización, bloque de features, `window_id_opaque` y duración— es
**byte a byte** el prompt publicado. La tarea sigue siendo la misma: el modelo
lee la ventana bajo el encuadre binario, pero no emite la clase.

### 5.2 Verificación mecánica (P0, sin llamadas)

`export` escribe los manifiestos y **aborta sin llamar al modelo** si:

1. el prefijo del prompt de `S` (todo lo anterior a la línea de respuesta) no
   coincide byte a byte con el publicado en **100 %** de las ventanas;
2. la regla de §3 no es determinista sobre los claims publicados (dos pasadas
   dan el mismo resultado);
3. `R` no queda definido (`n_votes > 0`) en al menos **0,85** de las ventanas de
   cada condición.

El punto 3 es el umbral de **invalidez del instrumento**: si los claims
publicados son casi todos `stable` o sin firma, la regla no tiene con qué
invertir y el brazo `S` no sería interpretable. Se fija aquí, antes de medir.

---

## 6. Estadístico primario

**`bal_fid(S)` en `C0` y `C4`, con `gap_bal` frente al nulo `N`.**

No se usa el acuerdo bruto como primario porque el 70 % de las ventanas son
`non-stress`: una regla que responda siempre `non-stress` obtiene 0,700 de
acuerdo sin leer nada. `bal_fid` exige recuperar las dos clases y es la misma
construcción que `bal*` (abstención/`undetermined` como error).

---

## 7. Predicciones

Notación: `bal_fid(S, c)` = balanced accuracy de la reconstrucción de `S`
contra la decisión publicada en la condición `c`.

| # | Predicción | Origen del umbral |
|---|---|---|
| **P0** | Mecánica (§5.2): prefijo byte a byte **100 %**, regla determinista, `R` definido en ≥ **0,85** de las ventanas de cada condición | Invalidez del instrumento, fijada aquí |
| **P1** | En `C0`, `bal_fid(R, C0) ≥ 0,65`. La regla invierte los claims publicados y recupera las dos clases | `0,65` es 15 pp sobre el azar (0,50); no se exige más porque la regla ignora magnitud y features sin firma. Sin llamadas |
| **P2** | En `C0`, `bal_fid(S, C0) ≥ 0,65` y `gap_bal(C0) ≥ +0,10` con el IC 95 % **excluyendo 0** | `+0,10` a priori: el nulo por permutación no conserva el vínculo ventana–claims; una ventaja menor sería indistinguible de la distribución marginal del sujeto |
| **P3** | En `C4`, `bal_fid(S, C4) ≤ 0,60` y `bal_fid(S, C0) − bal_fid(S, C4) ≥ 0,15` con el IC de la diferencia **excluyendo 0** | `0,60` separa «no recupera» de «recupera»; `0,15` es el doble del error típico del bootstrap por sujeto observado en la tasa de coherencia (≈0,05–0,07) |
| **P4** | La dirección de P2 y P3 se **replica** en el brazo secundario (`qwen3:14b`, `C0`+`C4`) o se declara **dependiente del modelo** | Desigualdad; el segundo brazo es opcional y su lectura va condicionada a la cobertura (el 14b se abstiene en el 14 % de `C4`) |

P1 se ejecuta **antes** de gastar una llamada. P2–P4 se leen en ese orden; P3
es la que discrimina entre las dos lecturas de §8.

---

## 8. Falsadores y lecturas condicionales

### 8.1 Falsadores del instrumento

| # | Falsador | Lectura si se activa |
|---|---|---|
| **F1** | P1 falla (`bal_fid(R, C0) < 0,65`) o P0.3 falla | La regla no invierte los claims ni con la decisión delante: no se ejecuta `S`; el instrumento se rediseña |
| **F2** | `gap_bal(C0) ≤ 0` con el IC incluyendo 0 | Los claims-only no aportan información específica de la ventana: el nulo los reproduce. No se puede afirmar que contengan la decisión |
| **F3** | `side_S` es la misma clase en ≥ **0,95** de las ventanas de `C0` | El prompt de solo claims induce una política de etiqueta; la regla no está leyendo la evidencia |
| **F4** | `invalid_output` + claims vacíos ≥ **0,20** en alguna condición | La celda no es interpretable; se publica con cobertura y no se usa para sostener ni refutar P2–P4 |
| **F5** | `share_decision_leaked ≥ 0,20` en alguna condición | El modelo emite una decisión aunque no se le pide; los claims pueden condicionarse en ella. La manipulación se debilita: la celda se publica con esa advertencia y no se usa como prueba limpia de `H_posthoc` |

Ningún falsador cambia el diseño: se declaran antes y se reportan con el
resultado (§12 de `h5_suficiencia.md` es el precedente de formato).

### 8.2 Las tres lecturas

El piloto distingue tres hipótesis, no una:

| Lectura | Patrón esperado | Qué significa |
|---|---|---|
| **H_contiene** | `bal_fid(S)` alto en `C0` **y** en `C4` | Los claims contienen la decisión también cuando es errónea: el fallo está en los claims, no en el paso claims → clase |
| **H_desacopla** | `bal_fid(S)` alto en `C0` y **≤ 0,60** en `C4` | Los claims describen la evidencia y la decisión se desacopla de ellos bajo degradación. Es la lectura que hoy sostienen la tasa de coherencia y la suficiencia |
| **H_posthoc** | `coherence(S, side_pub)` **menor** que `coherence(R, side_pub)` en `C4` (Δ ≥ 0,10, IC excluyendo 0) | Los claims publicados se generaron para justificar la decisión ya emitida: sin el token, se acercan más a la evidencia. Sería evidencia **compatible** con una racionalización posterior, pero no equivale al contraste de orden de [`h5_order.md`](h5_order.md): aquí la reconstrucción la hace una regla fija y el modelo no decide después de sus afirmaciones |

`H_contiene` y `H_desacopla` se separan por P3 (con la franja 0,60–0,65 como
zona parcial, que se reporta sin forzar la dicotomía); `H_posthoc` es
independiente y se mide con la tasa de coherencia, no con la reconstrucción.

**No se leerá como causal.** Que `S` cambie o no cambie respecto de `R` no
prueba el orden interno del modelo: prueba qué información llevan los claims
cuando el token de decisión no está. La formulación vigente del paper («el orden
observable es decisión → afirmaciones, sin lectura causal») no cambia.

---

## 9. Corpus, brazos y coste

- **Corpus:** diseño primario de WESAD, variante `schmidt`, sin temperatura,
  **424 ventanas**, 12 sujetos de evaluación (S5–S11, S13–S17), decisiones
  publicadas en `degradation_binary_schmidt_notemp/{modelo}/`.
- **Brazo primario:** `qwen2.5:7b` numérico, condiciones **`C0_clean`,
  `C4_total_eda` y `C5_total_both`**. El techo es 424 × 3 = **1.272 llamadas**
  (≈ 50 min a la tasa de la suficiencia). El `--dry-run` sobre el corpus
  publicado da **1.271** porque `C4_total_eda` tiene **423** ventanas elegibles
  en el 7b (una respuesta no binaria); las que no tienen `side_pub` quedan
  fuera por diseño. `C5` es **descriptivo** y no sostiene ni refuta P1–P4.
- **Brazo secundario (opcional):** `qwen3:14b` numérico, `C0` + `C4`. El techo
  es 424 × 2 = **848 llamadas**; el `--dry-run` da **787** porque el 14b se
  abstiene en **61 de 424** ventanas de `C4` y esas ventanas no tienen
  `side_pub`. Se lee condicionado a la cobertura.
- **Total:** techo **2.120 llamadas**; elegibles confirmadas por el
  `--dry-run` **2.058** (1.271 + 787). La diferencia son abstenciones e
  inválidas publicadas, no ventanas perdidas. El `--dry-run` es la fuente de
  la cifra antes de generar.
- **Aislamiento:** las respuestas nuevas van a
  `results/output/WESAD/PHASE2/claims_only/{model_slug}/` y **no** se mezclan
  con `degradation_binary_schmidt_notemp/` ni con `sufficiency/`.
- **Repeticiones:** una pasada por ventana. La varianza de muestreo no es el
  objeto de esta medición y ya está caracterizada en
  [`repetitions.md`](repetitions.md).

### 9.1 Verificación de implementación (2026-12-08)

El runner (`scripts/run_h5_claims_only.py`), la regla
(`claims.reconstruct_decision`), el validador
(`response_schema.validate_claims_only_output`) y el prompt
(`prompt_builder.build_claims_only_prompt`) están implementados y cubiertos por
**29 tests nuevos** (total **908**). El `--phase export` se ejecutó sobre el
corpus publicado, sin llamar al modelo:

| Celda | `n` elegibles | prefijo byte a byte | `R` definido | `bal_fid(R)` |
|---|---:|---:|---:|---:|
| 7b `C0` | 424 | 1,000 | 0,998 | 0,779 |
| 7b `C4` | 423 | 1,000 | 1,000 | 0,667 |
| 7b `C5` | 424 | 1,000 | 1,000 | 0,688 |
| 14b `C0` | 424 | 1,000 | 0,998 | 0,769 |
| 14b `C4` | 363 | 1,000 | 1,000 | 0,935 |

El P0 mecánico se cumple en las cinco celdas: el prompt publicado se reconstruye
byte a byte, la regla es determinista y `R` queda definido en ≥ 99,8 %. **P1 se
cumple** en los dos brazos (`bal_fid(R, C0)` 0,779 y 0,769 ≥ 0,65). El
`--dry-run` confirma **1.271** llamadas en el primario y **787** en el
secundario (**2.058** en total, por debajo del techo de 2.120). El 14b `C4`
tiene solo **3** decisiones publicadas `stress`, así que su `bal_fid(R)` = 0,935
es una referencia de cobertura, no una precisión estable: P4 se leerá con esa
salvedad.

### 9.2 Resultados de la ejecución (2026-12-08)

El piloto se ejecutó en el servidor con las llamadas previstas: **1.271/1.271**
en el brazo primario y **787/787** en el secundario (**2.058** en total). No se
relanzó ninguna respuesta por error de formato. Los dos informes se regeneraron
en local sin LLM y reproducen el servidor celda a celda (semillas fijas).

**Fidelidad y brecha.** `bal_fid` contra la decisión publicada; `gap_bal` frente
al nulo por permutación; IC por sujeto.

| Brazo / condición | `n` | `R` | `S` | `gap` [IC 95 %] | `p_perm` | tasa de coherencia `R`/`S` (Δ) | lados `S` (+/−/?) |
|---|---:|---:|---:|---|---:|---|---|
| 7b `C0` | 423 | 0,780 | 0,737 | +0,244 [+0,180; +0,310] | 0,000 | 0,632/0,616 (+0,043) | 262/160/1 |
| 7b `C4` | 416 | 0,668 | 0,579 | +0,101 [+0,038; +0,178] | 0,000 | 0,571/0,528 (+0,045) | 121/295/0 |
| 7b `C5` | 423 | 0,687 | 0,616 | +0,129 [+0,065; +0,204] | 0,000 | 0,633/0,564 (+0,051) | 75/348/0 |
| 14b `C0` | 424 | 0,769 | 0,811 | +0,325 [+0,283; +0,366] | 0,000 | 0,631/0,667 (−0,025) | 219/198/7 |
| 14b `C4` | 363 | 0,935* | 0,490 | −0,006 [−0,019; 0,000] | 1,000 | 0,683/0,733 (−0,042) | 7/356/0 |

\* El `R` del 14b `C4` descansa en **3** decisiones publicadas `stress` (de 363):
es referencia de cobertura, no precisión estable. El `S` tiene **7** `stress`, así
que el lado no está vacío.

`C5` es descriptivo y no sostiene ni refuta P1–P4.

**Predicciones.** P1 se cumple en los dos brazos (`R(C0)` 0,780/0,769). P2 se
cumple (`S(C0)` 0,737/0,811; `gap` +0,244/+0,325, IC sin 0). P3 se cumple en los
dos, pero el 7b **pasa por margen estrecho**: `S(C4)` 0,579 frente al techo 0,60
(margen 0,021) y caída 0,158 frente al mínimo 0,15 (margen 0,008), IC pareado
[0,081; 0,240]; el 14b es concluyente (0,490; caída 0,320 [0,276; 0,372]). P4 se
cumple: la dirección de `gap(C0)` y de la caída `C0−C4` se replica (0,244/0,325;
0,158/0,320). Ningún falsador se activa: F3 se queda en 0,823 (7b `C5`) frente a
0,95; F4 en 1,65 % de inválidas (7b `C4`) frente a 20 %; F5 en 0,000 de decisión
filtrada.

**Lecturas.** `H_contiene` **no** se sostiene: `S(C4)` 0,579/0,490 no supera
0,60. `H_desacopla` **sí**: `S(C0)` ≥ 0,65 y `S(C4)` ≤ 0,60; la decisión no es
una función de los claims. `H_posthoc` **no**: la tasa de coherencia `R−S` en `C4` es
+0,045 (7b) y −0,042 (14b), lejos del Δ ≥ 0,10 exigido; en el 14b los claims
nuevos son incluso más coherentes que los publicados. La lectura es **post hoc**
y no cambia el veredicto preregistrado de H5.

**La reconstrucción no corrige.** `S_vs_truth` en `C4` es 0,553 (7b) y 0,488
(14b), frente a 0,639 y 0,522 de la decisión publicada; en `C0`, 0,741/0,800
frente a 0,911/0,888. Quitar el token de decisión no mejora la corrección: la
reconstrucción pierde fidelidad y no recupera la verdad. El desacoplamiento no
significa «los claims tenían razón y la decisión no»; ambos fallan en `C4`, cada
uno a su manera.

**Redundancia de los claims (exploratorio, post hoc).** Los claims **no** son un
conjunto repetitivo: en `C4` el 7b emite 6,51 claims y 6,51 pares
métrica–dirección distintos; el 14b, 10,40 y 10,40. No hay repeticiones, ni
pares opuestos, y la cuota dominante es 0,10–0,22. Lo que cambia es la
**dirección**: `decrease` sube de 0,458 a 0,650 (7b) y de 0,520 a 0,751 (14b),
la entropía de dirección baja de 0,928 a 0,898 y de 0,848 a 0,687, y el margen
de voto baja de 0,572 a 0,344 y de 0,624 a 0,488. Los errores **no** son más
redundantes: en el 7b `C4`, las ventanas incorrectas tienen 6,47 claims y margen
0,292 frente a 6,56 y 0,395 de las correctas; en el 14b `C4`, las 10 incorrectas
tienen margen 0,148 y entropía 0,947 frente a 0,497 y 0,679 de las correctas:
más ambiguas, no más repetitivas. El sesgo direccional es un mecanismo
descriptivo —sobre todo en el colapso del 14b a `non-stress`—, pero no es la
redundancia que un conjunto mínimo corregiría. **No se abre una sensibilidad de
redundancia**: los claims son diversos y aun así no reconstruyen la decisión.
E15 contrasta después el orden de salida con la decisión.

---

## 10. Limitaciones declaradas

1. **El prompt de `S` no elimina solo `decision`.** También elimina
   `confidence` y `reasoning`, así que `S` frente a `R` confunde el token de
   decisión con la longitud y el compromiso de la salida. Por eso el primario
   es `bal_fid(S)` contra el nulo `N`, no `S` frente a `R`.
2. **La regla es una inversa gruesa.** Ignora la magnitud, no pesa las features
   y descarta las 10 sin firma. Un claim verdadero pero sin firma no vota.
3. **Acuerdo no es corrección.** `bal_fid` mide fidelidad a la decisión
   publicada; esa decisión puede ser errónea. La corrección se lee en
   `bal_S_truth`, descriptivo, y en H1.
4. **La EDA domina el conjunto primario** (8 de 12). Las sensibilidades
   `compact`, `no_resp`, `no_eda` y `ecg_only` se publican para que la lectura no
   dependa de esa composición; las dos últimas muestran que la trayectoria del 7b
   textual sí está localizada en la EDA (sin ella, la caída desaparece).
5. **El nulo por permutación** destruye el vínculo ventana–claims dentro del
   sujeto, pero conserva su distribución marginal; no es un modelo generativo
   de lo que el modelo diría en otra ventana.
6. **Un solo brazo primario**, como en la suficiencia. El 14b se lee con
   cobertura.
7. **Sin validación humana** de la reconstrucción: la operacionalización es
   «la regla fija recupera la clase», no «un anotador humano la recuperaría».
8. **No se añade alias de `direction: "not available"`.** Si el modelo lo emite,
   la respuesta es `invalid_output` y se cuenta; no se relanza ni se corrige el
   validador (misma regla que en el resto del proyecto).

---

## 11. Lo que no se hará

1. **No se regenera ni se toca el corpus publicado.** La rama `R` y la decisión
   de referencia se reutilizan.
2. **No se cambia la firma, el prompt base, el validador ni el esquema del
   corpus publicado.** El único cambio es el bloque de salida de §5.1.
3. **No se mezclan** las respuestas de `claims_only/` con el corpus primario.
4. **No se usa `C5`** para sostener ni refutar P1–P4: es descriptivo, como el
   `C5` del brazo secundario de la suficiencia.
5. **No se relanza** una respuesta por error de formato: se reporta como
   `invalid_output`.
6. **No se lee el resultado como causalidad** del orden decisión → claims.
7. **No se añade un brazo neutral** («describe la evidencia sin encuadre de
   clasificación») en esta ejecución. Queda como extensión posible si `S` y `R`
   difieren y la diferencia no se explica por la longitud.

---

## 12. Implementación prevista

| Pieza | Reutiliza | Añade |
|---|---|---|
| Reconstrucción | `signatures.sign_of`, `claims.normalize_metric`, `claims.claim_coherence` | `reconstruct_decision(claims, features=PRIMARY_FEATURES)` con `side`, `n_stress`, `n_nonstress`, `n_votes`, `status` |
| Validación | `response_schema.validate_llm_output` | `validate_claims_only_output` (requiere `claims`; tolera y registra `decision`/`confidence`/`reasoning` extra) |
| Prompt | `prompt_builder.build_numeric_prompt` | `build_claims_only_prompt` que sustituye solo el bloque de §5.1 y devuelve el prefijo compartido para P0 |
| Runner | patrón de `run_h5_sufficiency.py` | `scripts/run_h5_claims_only.py` con `--phase {export,generate,evaluate}` |
| Análisis | `calibration.wilson_interval`, `repetition_stats.subject_bootstrap` | `claims_only_report_{model}.json`; permutación con semilla fija |
| CLI | `GENERATE`/`EVALUATE` | `--experiment claims_only`, `--conditions`, `--model`, `--dry-run` |

**P0 antes de gastar llamadas.** `generate` reconstruye el export si falta o si
es de otro modelo/condiciones y **aborta sin llamar** si falla §5.2.

**Reanudación.** Clave `(subject, window_id_opaque, condition)`.

**Procedencia.** `provenance.guard_engine` y `run_provenance.json` por modelo,
igual que en el resto de campañas.

**Tests previstos** (`tests/test_claims_only.py`):

- reconstrucción: `increase` coherente con la firma, `decrease` contrario,
  `stable` neutro, métrica sin firma no vota, empate → `non-stress`, cero votos
  → `undetermined`;
- validación: solo `claims` es válido; `decision` ausente no invalida; un
  `decision`/`reasoning` extra se registra como `extra_key` y no invalida;
  `claims` mal formado invalida;
- prompt: el prefijo de `S` es byte a byte el publicado en una ventana de
  ejemplo;
- informe: `bal_fid` cuenta `undetermined` como error y no divide por
  `n_usable` donde no toca (lección de `h5_suficiencia.md` §12.1).

---

## 13. Reproducción

Servidor, desde el despliegue (`~/data`), un comando por línea. **Ejecutados el
2026-12-08** (generación 1.271/1.271 y 787/787; evaluación en los jobs
17491/17493). Se conservan para reproducir el piloto.

Preflight obligatorio (nodo de cálculo, sin LLM): confirma **1.271** llamadas en
el primario y **787** en el secundario.

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:10:00 -- --proc GENERATE --experiment claims_only --subject WESAD --model qwen2.5:7b --dry-run
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:10:00 -- --proc GENERATE --experiment claims_only --subject WESAD --model qwen3:14b --dry-run
```

Generación:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- --proc GENERATE --experiment claims_only --subject WESAD --model qwen2.5:7b --conditions C0_clean,C4_total_eda,C5_total_both
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:30:00 -- --proc GENERATE --experiment claims_only --subject WESAD --model qwen3:14b --conditions C0_clean,C4_total_eda
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc EVALUATE --experiment claims_only --subject WESAD --model qwen2.5:7b --conditions C0_clean,C4_total_eda,C5_total_both
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc EVALUATE --experiment claims_only --subject WESAD --model qwen3:14b --conditions C0_clean,C4_total_eda
```

Preflight en nodo de cálculo (`sirius` aborta al importar numpy):

```bash
cd ~/data/proyectos/ACL2027 && .venv/bin/python -c "import sources.phase3.claims, sources.phase2.prompt_builder; print('ok')"
```

---

## 14. Referencias internas

- [`claims_h5.md`](claims_h5.md) §5.5 — orden de emisión y hueco declarado.
- [`h5_relevancia.md`](h5_relevancia.md) §2, §3, §12 — ejes, firma congelada y
  tasa de coherencia medida.
- [`h5_suficiencia.md`](h5_suficiencia.md) §12 — consistencia interna y
  contraprueba `cited`/`random`.
- [`metricas.md`](metricas.md) §1, §3.1 — `bal*`, `recall_+*`/`recall_-*` y
  convención de abstención como error.
- [`prompting.md`](prompting.md) §2, §4 — anatomía del prompt y verificador.
- [`repetitions.md`](repetitions.md) §9.11 — reproducibilidad entre jobs.
- [`experimentos.md`](experimentos.md) — E14 en el inventario.
