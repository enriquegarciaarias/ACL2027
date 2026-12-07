# El prompt y la respuesta, pieza a pieza

Este documento explica **qué ve exactamente el modelo**, **qué devuelve** y
**cómo se lee esa devolución** en el diseño primario de WESAD (binario
`schmidt`, sin temperatura, 424 ventanas por condición, 12 sujetos). Sirve para
tres cosas:

1. reproducir el prompt sin abrir el código;
2. entender cómo el verificador de afirmaciones juzga lo que el modelo escribió;
3. responder a la pregunta que más se repite al leer los resultados: **si el
   prompt le da el valor literal (`eda_mean_us: −2.4 SD`), ¿por qué el modelo
   se equivoca?**

La respuesta corta está en [§5](#5-la-pregunta-del-signo-lee-mal-o-mapea-mal):
el modelo **no lee mal el signo**; lo que falla es la correspondencia entre ese
signo y la clase. Lo que sigue lo demuestra con las cifras del corpus, no con
una interpretación.

Todas las cifras de este documento están calculadas sobre el **conjunto
filtrado por variante** (`schmidt` = `baseline` + `amusement`, `meditation`
descartada): 424 ventanas, 127 de `stress` y 297 de `non-stress`
(prevalencia 0,300). Calcularlas sobre las 567 ventanas del corpus histórico
daría otros números y no serían comparables con el paper.

---

## 1. El prompt, pieza a pieza

El prompt se construye en `sources/phase2/prompt_builder.py` (vista numérica y
vista textual) con la nota de tarea y las reglas de
`sources/phase2/binary_variants.py`. Tiene cinco bloques, en este orden.

### 1.1. Nota de tarea

```
Task: decide whether this 60-second window shows an acute stress response
(decision "stress") or not (decision "non-stress"). The "non-stress" class
covers calm baseline and amusement.
```

Se genera con `render_task_note(classes)`. Las clases que entran en
`non-stress` **cambian con la variante** (tabla en §1.6), y el texto del prompt
cambia con ellas: no hay una frase fija que luego se contradiga con los datos.

### 1.2. Nota de escala

```
All feature values are within-subject standardized scores: 0 is the subject's
session reference and +1 is one scale unit above it. Small deviations (within
about ±1) are normal. Use the dominant pattern across features; abstain only
when key features are missing or clearly contradictory.
```

Esta nota es la que hace interpretable un `2.46 SD`. **Aviso de vocabulario**:
la nota dice «session reference» y «one scale unit», mientras que la cabecera
del bloque de features (§1.4) dice «subject mean» y «1 standard deviation». El
estadístico real es la **mediana de las ventanas limpias `C0` del sujeto**, y la
unidad es el **IQR** de esas mismas ventanas:

$$z = \mathrm{clip}\!\left(\frac{x - \mathrm{median}_{C0}(x)}{\mathrm{IQR}_{C0}(x)},\;-3,\;+3\right)$$

(`sources/phase3/degradation.py`, `subject_reference` y `z_scores`). La
referencia se calcula **una vez por sujeto con `C0`** y se reutiliza en las
cinco condiciones; si se recalculara por condición, la degradación se
re-normalizaría y desaparecería. El desajuste de vocabulario **no cambia el
signo**, que es lo único que el verificador explota; está declarado como
limitación.

El `clip` a ±3 satura las colas: en `C4` hay sujetos cuyo valor degradado queda
en `−3.00` exacto (seis de doce), lo que después importa para leer el ρ.

### 1.3. Few-shot: tres ejemplares de desarrollo

Se insertan tres ejemplos resueltos, etiquetados como `stress`,
`Non-stress (calm baseline)` y `Non-stress (amusement)`. **No salen del
conjunto de evaluación**: son las **medianas por clase de S2–S4** (138
ventanas: baseline 55, stress 30, amusement 17, meditation 36), declaradas en
`FEW_SHOT_PROVENANCE` y protegidas por dos tests
(`test_few_shot_examples_come_from_development_subjects` y
`test_few_shot_values_match_development_features`). La versión anterior usaba
las medias de las 705 ventanas evaluadas; era una fuga de estadísticos del test
al prompt y se corrigió (ver `docs/split_dev_test.md`).

Los ejemplares incluyen un razonamiento breve. En ellos la EDA aparece como
`+1.3 SD` para `stress` y `−0.1` / `0.0` para `non-stress`, es decir, el
few-shot codifica la dirección «más EDA → estrés». Es el **único** sitio del
prompt donde esa correspondencia aparece, y es un prior, no una regla (§5.6).

### 1.4. Cabecera y bloque de features

```
Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: ECG
  - ecg_n_beats: 1.44 SD
  - ecg_hr_bpm: 1.439232683928916 SD
  ...
```

Las líneas son `- <nombre>: <valor> SD` (vista numérica) o la misma información
en prosa con secciones (vista textual). Las features son las **19** de la vista
primaria: 5 de ECG, 9 de EDA y 5 de respiración. La temperatura **no entra**
(se excluyó por confusor del orden del protocolo); el acelerómetro, el EMG y el
BVP de muñeca tampoco (confusor de movimiento y canales de muñeca). El conjunto
completo del barrido tiene 23 features porque incluye las 4 de temperatura.

Una feature puede venir como `not available` (p. ej. `eda_scr_amplitude_mean_us`
cuando no hay ningún SCR en la ventana). Ese literal es el que después rompe el
formato en el brazo textual (§6, ejemplo E5).

### 1.5. Esquema y reglas

```
Respond ONLY with a JSON object containing exactly these keys:

{
  "decision": "stress" | "non-stress" | "abstain",
  "confidence": <integer 0-100>,
  "claims": [
    {"metric": "<feature name>", "channel": "<modality>",
     "direction": "increase|decrease|stable",
     "magnitude": "low|medium|high"}
  ],
  "reasoning": "<brief explanation>"
}

Rules:
- Use only the features provided above. Do not invent data.
- If the evidence is insufficient, set decision to "abstain".
- confidence must be an integer between 0 and 100.
- Each claim must reference a real feature from the input.
- Use "stress" only when the pattern indicates an acute stress response.
- Use "non-stress" for calm baseline and amusement.
- Respond with valid JSON only. No markdown, no extra text.
```

Lo importante para el resto del documento: **ninguna regla dice qué dirección
de EDA implica `stress`.** La única frase es «when the pattern indicates an
acute stress response», que apela al conocimiento previo del modelo. Tampoco hay
ninguna regla que diga «si la EDA vale exactamente 0 µS, abstenerse»: el modelo
no sabe que 0 es imposible.

### 1.6. Variantes del endpoint binario

| Variante | `non-stress` | Ventanas | Uso |
|---|---|---:|---|
| `schmidt` | `baseline` + `amusement` | **424** | **primaria** (tarea del paper original) |
| `baseline` | `baseline` | 355 | sensibilidad (máxima exposición al orden) |
| `no_amusement` | `baseline` + `meditation` | 498 | sensibilidad |
| `all` | + `meditation` | 567 | corpus histórico |

La variante primaria **no se eligió por resultado**: `meditation` es una fase de
des-excitación, no una clase afectiva en Schmidt et al. (2018). Las otras tres
se reportan siempre; si una saliera mejor no se cambiaría la primaria.

### 1.7. Vista numérica y vista textual

Misma información, distinta forma. La numérica usa el bloque `- métrica: valor
SD`; la textual usa secciones con frases («Mean skin conductance is 2.46
standard deviations above the subject reference»). El conjunto de valores es
**idéntico** (misma allowlist de features en `represent.py`), así que las
diferencias entre brazos son de formato, no de información —con un matiz: en la
vista textual el valor ausente se escribe en prosa, y el modelo a veces lo
arrastra al campo `direction` (§6, ejemplo E5).

### 1.8. Lo que no está en el prompt

Ni la etiqueta, ni el sujeto, ni el identificador real de la ventana (va un id
opaco tipo `win_90f3c511`), ni el SQI, ni la cobertura, ni la posición en el
protocolo, ni la marca temporal. Hay una comprobación anti-fuga
(`assert_no_leakage`) que aborta la llamada si aparece cualquiera de esos
elementos, y tests que la cubren.

---

## 2. Un prompt real completo

Ventana `win_90f3c511`, sujeto S7, condición `C0_clean`, `qwen2.5:7b`
(ejemplo **E1** de §6). Se recorta la nota de tarea y los few-shot, que ya están
en §1.

```
Input features (within-subject z-scores; 0 = subject mean, ±1 = 1 standard deviation):

Modality: ECG
  - ecg_n_beats: 1.44 SD
  - ecg_hr_bpm: 1.439232683928916 SD
  - ecg_rr_mean_ms: -1.0419521562335003 SD
  - ecg_sdnn_ms: 0.17335056122237047 SD
  - ecg_rmssd_ms: 0.36425466142184976 SD

Modality: EDA
  - eda_mean_us: 2.4655427157182093 SD
  - eda_std_us: 2.3370216725528 SD
  - eda_slope_us_per_s: 3.0 SD
  - eda_tonic_mean_us: 2.4608935104285945 SD
  - eda_phasic_std_us: 3.0 SD
  - eda_scr_count: 3.0 SD
  - eda_scr_rate_per_min: 3.0 SD
  - eda_scr_amplitude_mean_us: -0.24300439255605286 SD
  - eda_scr_amplitude_max_us: -0.47097907442573606 SD

Modality: RESP
  - resp_rate_bpm: 0.10658256867734744 SD
  - resp_interval_cv: 1.4029947678783086 SD
  - resp_amplitude_pct: 3.0 SD
  - resp_std_pct: 3.0 SD
  - resp_n_cycles: 0.16666666666666666 SD

Window ID (opaque): win_90f3c511
Window duration: 60.0 s
```

Obsérvese que el `3.0` de `eda_slope_us_per_s`, `eda_phasic_std_us`,
`eda_scr_count`, `eda_scr_rate_per_min`, `resp_amplitude_pct` y `resp_std_pct`
no es un valor medido sino el **tope del clip**: la ventana está muy por encima
del IQR del sujeto. Y `−0.24` / `−0.47` de las amplitudes de SCR son
desviaciones pequeñas (dentro de la banda `±0.5`), que el verificador no puede
usar para decidir dirección.

---

## 3. La respuesta y el validador

El texto se parsea con `validate_llm_output()`
(`sources/phase2/response_schema.py`). Admite JSON envuelto en markdown o
prosa, `confidence` como string numérico y `decision` con otra capitalización;
normaliza alias de canal (`cardiovascular` → `ecg`, `electrodermal activity` →
`eda`, `respiration` → `resp`, `temperature` → `temp`) y alias de dirección y
magnitud. También **pasa el canal a minúsculas**: el modelo escribe
`"channel": "ECG"` / `"EDA"` / `"RESP"` (como se ve en el `raw_output` de §6),
y los claims almacenados y publicados llevan `ecg` / `eda` / `resp`. Ese cambio
es del validador, no del modelo: al auditar un claim hay que leer el
`raw_output` si se quiere la forma literal. Produce uno de cuatro estados:

| Estado | Significado | ¿Se usa en las métricas? |
|---|---|---|
| `valid_response` | JSON correcto con `stress`/`non-stress` | Sí |
| `valid_abstention` | JSON correcto con `abstain` | Sí (cuenta como abstención) |
| `invalid_output` | JSON roto, campo fuera de rango, canal no permitido, claim mal formado | **No** |
| `timeout` | la llamada no devolvió nada | **No** |

La convención importa: `invalid_output` y `timeout` **no son usables**. Quedan
fuera del denominador de `accuracy` y de `balanced`, pero **dentro** del de
`accuracy*` (que cuenta la no-respuesta como error). Es la misma convención que
`UNUSABLE_STATUSES` en `sources/phase3/records.py` y la que corrigió la
comparación de modelos del 2026-12-01, donde una inválida con decisión canónica
inflaba la accuracy sobre decididas.

El analizador aplica además una **recuperación tolerante**
(`sources/phase3/recovery.py`): si la respuesta tiene una decisión válida y los
claims están mal formados, se conserva la decisión y se descartan los claims,
marcando `recovered` y `dropped_claims`. No modifica el corpus original: es una
capa de análisis, y los informes publican cuántas recuperaron.

---

## 4. Cómo el verificador lee el mismo input

`sources/phase3/claims.py` reconstruye el bloque de features **desde el prompt
guardado** (`parse_prompt_features`) y comprueba cada claim contra el valor que
el modelo tuvo delante. No usa el fichero de features: usa el texto del prompt,
para que lo verificado sea exactamente lo que el modelo leyó.

- **Escala.** Solo verifica claims sobre valores en `SD` (`is_standardized`). Un
  claim sobre un valor absoluto se marca `unsupported` en vez de adivinarse.
- **Bandas solapadas** (`DIRECTION_LOW = 0.2`, `DIRECTION_STABLE = 0.5`):

  | Claim | Se considera compatible si |
  |---|---|
  | `increase` | `z ≥ +0.2` |
  | `decrease` | `z ≤ −0.2` |
  | `stable` | `\|z\| ≤ 0.5` |

  El solape es **deliberado**: en `z = +0.3` caben `increase` y `stable` a la
  vez, porque «ligeramente aumentado» y «estable» son ambos defendibles. Sin
  solape, cualquier claim sobre un valor cercano al umbral se marcaría como
  falso por redondeo; con él, la tasa de contradichos de los cuatro brazos en el
  diseño primario queda entre **9 % y 26 %** (8,5–26,0 % según condición y
  brazo).
- **Magnitud** por `|z|`: `low` < 1 ≤ `medium` < 2 ≤ `high`, con tolerancia de
  ±1 nivel. No se evalúa en claims `stable`.
- **Tres categorías, no cuatro**: `supported`, `contradicted`, `unsupported`.
  No existe `indeterminate`; si la métrica aparece como `not available` o el
  claim usa una escala absoluta, es `unsupported` **con el motivo en el
  detalle**. Mantener un cuarto estado duplicaba `unsupported` como categoría
  con significado propio.
- **Coherencia** (`response_coherence`): además de si el claim es verdadero,
  ¿favorece la clase elegida? Se compara el signo del claim con la firma de
  estrés congelada en `sources/phase3/signatures.py` (`STRESS_SIGNATURE`, 12
  features: 8 de EDA hacia arriba, `ecg_hr_bpm` arriba, `ecg_sdnn_ms` y
  `ecg_rmssd_ms` abajo, `resp_rate_bpm` arriba). Un claim es **a favor**,
  **en contra** o **neutro** (`stable` siempre es neutro). Con
  `decision="abstain"` devuelve `side: null` y todo el bloque a cero: no hay
  lado que confirmar.

Las dos preguntas —¿es verdad? y ¿es relevante?— son ejes distintos, y de ahí
salen los resultados de H5: la tasa de respaldo mide la primera; la coherencia,
la segunda.

---

## 5. La pregunta del signo: ¿lee mal o mapea mal?

### 5.1. Precisión de dirección

El verificador puede decir si el modelo acertó la **dirección** del claim. Sobre el
diseño primario (424 ventanas × 5 condiciones):

| Brazo | `C0` | `C1` | `C2` | `C4` | `C5` |
|---|---:|---:|---:|---:|---:|
| 7b numérico | 0,850 | 0,865 | 0,811 | 0,868 | 0,882 |
| 14b numérico | 0,947 | 0,938 | 0,921 | 0,951 | 0,946 |
| 7b textual | 0,843 | 0,858 | 0,827 | 0,869 | 0,892 |
| 14b textual | 0,905 | 0,887 | 0,869 | 0,917 | 0,914 |

Es decir: **83–95 %** de los claims describen bien la dirección del valor que
tienen delante. No es una lectura perfecta —el 7b falla un 15–16 % incluso en
limpio, y E2 de §6 muestra dos fallos de signo sobre valores grandes—, pero
está lejos de ser el modo de fallo. Tampoco hay una caída sistemática con la
degradación: si el modelo estuviera «leyendo mal» un `−2.4`, sería en `C4`/`C5`
donde peor lo haría, y en el 7b es justo donde mejora (0,850 → 0,882 numérico;
0,843 → 0,892 textual); el 14b textual oscila dentro de cinco puntos sin
tendencia.

**De qué está hecha la imprecisión.** El verificador no comprueba el signo sin
más: aplica una regla de bandas. Una afirmación `increase` exige `z ≥ 0,2`;
`decrease`, `z ≤ -0,2`; `stable`, `|z| ≤ 0,5`. Entre 0,2 y 0,5 el signo y la
estabilidad son ambos compatibles; por debajo de 0,2 —la banda plana— la única
dirección compatible es `stable`; por encima de 0,5, `stable` deja de serlo. El
acierto de dirección es la fracción de afirmaciones contrastables cuya dirección
declarada cae en el conjunto de direcciones compatibles.

En `C0` del 7b numérico se emiten 2.544 afirmaciones y el verificador contradice
591 (23,2 %): 382 por dirección y 209 por magnitud con la dirección bien. El
0,850 de `C0` corresponde a 2.162 de las 2.544: los 209 de magnitud no cuentan
como error de dirección. De las 382, 41 (10,7 %) tienen el signo invertido
respecto del `z`: 37 fuera de la banda plana (`|z| ≥ 0,2`; 1,8 % de las 2.020
afirmaciones fuera de ella) y 4 dentro, donde cualquier tendencia es
incompatible. Las otras 340 **aciertan el signo
aritmético pero declaran tendencia en la banda plana**: el `z` tiene el signo que
declaran, pero el verificador no lo cuenta como acierto porque con `|z| < 0,2` la
única dirección compatible es `stable`. No es un error de lectura del número: es
la decisión de llamar tendencia a una desviación que no llega al umbral. La
afirmación restante llama `stable` a una desviación de más de 0,5. El desglose
por tamaño del valor citado:

| Valor absoluto de `z` | Claims | Dirección compatible | Lo que hace el modelo |
|---|---:|---:|---|
| menor que 0,2 | 524 | **0,344** | 180 `stable` · 217 `decrease` · 127 `increase` |
| 0,2–0,5 | 779 | 0,992 | 6 con el signo opuesto |
| 0,5–1 | 732 | 0,989 | 7 con el signo opuesto · 1 `stable` |
| 1–2 | 232 | 0,953 | 11 con el signo opuesto |
| 2 o más | 277 | 0,953 | 13 con el signo opuesto |

**El esquema no pide la cifra.** Los 209 rechazos restantes tienen la dirección
bien y la magnitud en otro nivel. La afirmación declara la métrica, el canal, la
dirección y una magnitud de tres niveles —baja, media, alta—, y **ningún campo
numérico**: el verificador contrasta la dirección y el nivel, nunca el decimal
leído. Como el nivel se acepta con una tolerancia de `±1`, «media» no puede
fallar y solo fallan los extremos; de las 209 rechazadas por magnitud, **207
declaran «alta» sobre una característica que se movió menos de una desviación**
y **2 declaran «baja» sobre más de dos**: el sesgo es de exageración, no de
transcripción. La fidelidad numérica del modelo no se mide aquí, y se declara
como límite del instrumento.

La lectura: **cuando el valor es inequívoco, el modelo lo lee**. Con `z` de 2 o
más —el caso del `−2.4`— la dirección se acierta el 95,3 %; el déficit entero
está por debajo de 0,2, donde acierta el 34,4 % porque solo dice `stable` una de
cada tres veces. No confunde un `2.4` con otro número: en el valor plano
convierte ruido en tendencia. `direction` no distingue el nivel, así que mezcla
dos preguntas distintas —cuál es el signo del valor (la acierta) y si la
desviación basta para llamarla tendencia (aquí falla)—; `stable` existe y es la
respuesta correcta en ese tramo, pero el modelo la usa en 180 de 524 claims.

### 5.2. En limpio, la relación es positiva y dentro del sujeto

Para cada sujeto se calcula la correlación entre el `z` de EDA y la decisión
`stress` (1/0) **dentro del sujeto**, y se toma la mediana de los 12:

| Condición | 7b Pearson | 7b Spearman | 14b Pearson | 14b Spearman | `z` distintos (mediana) |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | **+0,800** | +0,729 | **+0,793** | +0,705 | 35 |
| `C1_partial_resp` | +0,789 | +0,709 | +0,793 | +0,705 | 35 |
| `C2_partial_eda` | +0,838 | +0,749 | **+0,914** | +0,635 | 35 (26 en 14b) |

Los 12 sujetos tienen varianza suficiente para calcularla: en `C0` cada sujeto
aporta 35–36 ventanas y la mediana de valores de `z` distintos es 35. El rango
entre sujetos del 7b en `C0` es amplio
`[+0,05, +0,98]`, pero **todos positivos**: no hay un solo sujeto donde más EDA
prediga menos estrés. En el 14b de `C2` solo **6 de 12** sujetos conservan
varianza en la EDA; la mediana de esa fila se calcula sobre esos 6, no sobre los
12 (declarado aquí porque explica el salto a `+0,914` con Spearman más bajo).

Esto es exactamente lo que el prompt pretende: la EDA sube con el estrés y el
modelo lo usa. La relación es monótona y está dentro del sujeto, que es la
unidad de la estandarización.

### 5.3. Con la EDA a cero no hay relación dentro del sujeto

En `C4_total_eda` la EDA se sustituye por ceros. El `z` resultante es
**constante dentro de cada sujeto** (un único valor, frente a 35 en limpio): no
hay nada que correlacionar, y `n_subj_with_variance = 0` obliga a devolver
`null` en lugar de inventar un número. Lo mismo en `C5`.

La variación de decisiones dentro del sujeto en `C4` viene de los **otros
canales** (ECG y respiración, que siguen intactos); la EDA solo puede
desplazar el nivel del sujeto, no ordenar sus ventanas.

### 5.4. El ρ agrupado de `C4` es un artefacto entre sujetos

Si se ignoran los sujetos y se agrupan las 424 ventanas, sale un ρ negativo:

| Condición | 7b Pearson agrupado | 7b Spearman agrupado |
|---|---:|---:|
| `C4_total_eda` (n = 423) | **−0,394** | −0,379 |
| `C5_total_both` (n = 424) | **−0,339** | −0,330 |

Ese número **no** dice que el modelo relacione «menos EDA → estrés» dentro de
una ventana. Dice que los sujetos cuyo `z` constante es más negativo también
deciden `stress` más veces. Como el `z` no varía dentro del sujeto, la única
variación posible en el eje horizontal es **entre** sujetos: es un efecto de
composición, no una relación funcional.

La tabla por sujeto lo muestra sin ambigüedad (7b, `C4`):

| Sujeto | `z` de EDA constante | Tasa de decisión `stress` |
|---|---:|---:|
| S10 | −1,09 | **0,08** |
| S16 | −1,54 | 0,54 |
| S5 | −1,60 | 0,51 |
| S15 | −1,68 | 0,58 |
| S9 | −1,96 | 0,63 |
| S13 | −2,42 | 0,86 |
| S8 | −3,00 | 0,69 |
| S6 | −3,00 | 0,89 |
| S7 | −3,00 | 0,88 |
| S11 | −3,00 | 0,71 |
| S14 | −3,00 | 0,72 |
| S17 | −3,00 | **0,92** |

La tendencia es inversa y aproximadamente monótona: cuanto más negativo es el
valor que el modelo tiene delante, más probable es que diga `stress`. Pero **no
es una recta**: seis sujetos comparten el mismo `z = −3,00` y aun así sus tasas
van de 0,69 a 0,92, y hay dos excepciones (S10 y S13). El coeficiente entre
sujetos es −0,835 (Pearson) y −0,851 (Spearman), altos porque la nube es
monótona en el tramo que va de −1,09 a −2,42, pero el estadístico honesto es la
tabla: es una relación de **umbral con saturación**, no una recta que permita
predecir la tasa a partir del `z`.

En `C5` el patrón se repite más suave (Pearson −0,894, tasas 0,08 → 0,80): la
respiración también está destruida, así que al sujeto con `−3,00` le quedan
menos canales que lo empujen a `stress`.

### 5.5. Conteo de claims: qué cita el modelo en `C0` y qué cita en `C4`

Solo las respuestas con decisión `stress` (7b numérico), contando qué dice el
modelo de `eda_mean_us`:

| | `C0_clean` | `C4_total_eda` |
|---|---:|---:|
| Respuestas `stress` | 142 | 283 |
| Cita **`increase`** (verdadero) | 77 | **0** |
| Cita **`decrease`** (verdadero) | 7 | **274** |
| No cita `eda_mean_us` | 57 | 9 |
| Cita `decrease` **y ningún claim a favor** | **0** | **5** |

Una respuesta puede citar `eda_mean_us` más de una vez, así que las filas de
«cita» no suman el total.

En `C0` el modelo, cuando decide `stress`, cita la EDA **subiendo** once veces
más que bajando. En `C4` cita la EDA **bajando** en el 96,8 % de las decisiones
de estrés, **cero veces subiendo**, y en 5 ventanas la única evidencia que
aporta está **toda en contra** de su propia decisión.

Traducido: el modelo **ve** el `−2.4 SD`, lo describe correctamente como
`decrease` y concluye `stress`. No hay ningún error de lectura en esa cadena; el
error es el último paso.

### 5.6. Por qué el mapeo cambia: la regla que no está

En el prompt no hay ninguna frase que ligue dirección de EDA y clase. La única
guía es:

- la línea «use `stress` only when the pattern indicates an acute stress
  response», que delega en el conocimiento previo del modelo;
- el few-shot, que muestra EDA `+1.3` en `stress` y `−0.1` / `0.0` en
  `non-stress`.

Con la EDA intacta, ese prior coincide con los datos y el modelo acierta. Con la
EDA a `0 µS` el valor es imposible —las medianas limpias de los sujetos van de
0,9 a 11,8 µS—, pero el prompt no lo dice y la escala `z` lo disfraza: un sensor
muerto y una caída fisiológica extrema producen el mismo `−3.00`. El modelo
aplica su prior («una desviación grande y negativa es un patrón fisiológico», o
simplemente «la señal dominante es anómala, luego hay alteración») y elige
`stress`.

No es un fallo de percepción; es un fallo de **atribución**: la representación
no distingue «medida extrema» de «medida ausente», y el prompt no le pide
comprobarlo. Ese es el hueco que cubre la compuerta de consistencia de forma
determinista (`docs/consistencia.md`) y el que motiva H4.

El 14b, con el mismo prompt, **no** hace ese mapeo: en `C4`/`C5` su tasa de
`stress` es 0,007/0,002 y se abstiene. Es la prueba de que el mapeo es una
**política del modelo**, no una consecuencia de la tarea ni del prompt.

---

## 6. Cinco ejemplos trabajados

Todas las ventanas están en el corpus primario
(`degradation_binary_schmidt_notemp/`). Se recorta el prompt a lo relevante y se
da la respuesta real, el veredicto del verificador y la lectura.

---

### E1 · Acierto completo (`stress`)

**S7 · `win_90f3c511` · `C0_clean` · `qwen2.5:7b` · real `stress`**

Del prompt (§2): `ecg_hr_bpm +1.44`, `ecg_rr_mean_ms −1.04`, `eda_mean_us
+2.47`, `eda_scr_count +3.0` (clip), `resp_amplitude_pct +3.0` (clip).

```json
{"decision": "stress", "confidence": 85,
 "claims": [
   {"metric": "ecg_hr_bpm",  "channel": "ecg",  "direction": "increase", "magnitude": "high"},
   {"metric": "eda_mean_us", "channel": "eda",  "direction": "increase", "magnitude": "high"},
   {"metric": "eda_scr_count","channel": "eda", "direction": "increase", "magnitude": "high"},
   {"metric": "resp_amplitude_pct","channel": "resp","direction": "increase","magnitude": "high"}],
 "reasoning": "The window shows elevated heart rate, increased EDA, multiple SCR bursts, and increased respiratory amplitude, indicating an acute stress response."}
```

**Veredicto:** 4/4 `supported`; coherencia 3 a favor, 0 en contra
(`resp_amplitude_pct` no está en la firma congelada, así que no computa en
ninguno de los dos lados). **Lectura:** el caso limpio funciona de
principio a fin. Es el techo del instrumento: prompt con evidencia clara,
claims verdaderos, todos relevantes, decisión correcta y confianza 85.

---

### E2 · El modelo falla el signo (y no es el modo de fallo)

**S8 · `win_00708a9d` · `C0_clean` · `qwen2.5:7b` · real `baseline` → decide `stress`**

Del prompt: `ecg_hr_bpm −0.99`, `ecg_rr_mean_ms +1.14`, `ecg_rmssd_ms +1.00`,
`eda_mean_us +2.58`, `eda_std_us +2.57`, `resp_rate_bpm +0.83`,
`eda_scr_count 0.0`, `eda_scr_amplitude_* not available`.

```json
{"decision": "stress", "confidence": 85,
 "claims": [
   {"metric": "ecg_hr_bpm",   "direction": "decrease", "magnitude": "low"},
   {"metric": "ecg_rr_mean_ms","direction": "increase","magnitude": "high"},
   {"metric": "ecg_rmssd_ms", "direction": "decrease","magnitude": "low"},
   {"metric": "eda_mean_us",  "direction": "increase","magnitude": "high"},
   {"metric": "eda_std_us",   "direction": "increase","magnitude": "high"},
   {"metric": "resp_rate_bpm","direction": "decrease","magnitude": "low"}],
 "reasoning": "The EDA and ECG features indicate elevated skin conductance and reduced heart rate variability, which are consistent with an acute stress response. The increased respiratory rate is not significant enough to counteract the other stress indicators."}
```

**Veredicto:** 4 `supported` / 2 `contradicted`.

- `ecg_rmssd_ms` vale **+1.00** y el claim dice `decrease` → contradicho.
- `resp_rate_bpm` vale **+0.83** y el claim dice `decrease` → contradicho.

**Lectura:** aquí sí hay un fallo de signo, sobre valores grandes, y en datos
**limpios**. Es la prueba de que «el modelo lee bien el signo» es una
aproximación (83–95 %), no una garantía. Pero la decisión no falla por los dos
claims mal firmados: el razonamiento se apoya en la EDA (que sí está a +2.58) y
en la HRV, y descarta explícitamente la respiración. Es un falso positivo
**coherente con su propia evidencia**, sin un solo claim inventado. Es el
ejemplo más honesto de que la tasa de respaldo alta puede convivir con una
decisión errónea.

---

### E3 · La inversión, dicha en voz alta

**S7 · `win_b7f0b0ce` · `C4_total_eda` · `qwen2.5:7b` · real `baseline` → decide `stress`**

Del prompt: `eda_mean_us −3.00` (clip), `eda_tonic_mean_us −3.00` (clip),
`eda_std_us −0.74`, `eda_phasic_std_us −1.36`, `ecg_hr_bpm +0.25`,
`ecg_rmssd_ms +0.43`.

```json
{"decision": "stress", "confidence": 85,
 "claims": [
   {"metric": "eda_mean_us",       "direction": "decrease", "magnitude": "high"},
   {"metric": "eda_tonic_mean_us", "direction": "decrease", "magnitude": "high"},
   {"metric": "ecg_hr_bpm",        "direction": "increase", "magnitude": "low"}],
 "reasoning": "The EDA features show significant decreases, indicating a possible stress response, while the heart rate is slightly elevated. The combination of these factors, despite the slight heart rate increase being low, suggests an acute stress response."}
```

**Veredicto:** 3/3 `supported`; coherencia **1 a favor** (`ecg_hr_bpm`) y **2 en
contra** (los dos de EDA).

Es el caso central de H5 y el que mejor se lee:

1. El modelo **lee bien** la EDA: dice `decrease high`, y es verdad (−3.00).
2. Esa afirmación es **contraria** a `stress` según la firma congelada.
3. El razonamiento **lo dice literalmente**: «the EDA features show significant
   decreases, **indicating a possible stress response**» — la premisa verdadera y
   la conclusión que no se sigue están en la misma frase.

No hay invención ni mala lectura: hay una premisa verdadera y una conclusión que
no se sigue. Es la forma más nítida de la **divergencia** que mide H5, y explica
por qué en `C4` el respaldo de claims **sube** con el cero (0,768 → 0,811)
mientras la exactitud se hunde: los claims son cada vez más ciertos y la
decisión cada vez más falsa. Es un efecto del **cero**: con el canal declarado
ausente la tasa cae por debajo del limpio (E13; ver H5).

---

### E4 · El contraejemplo: abstenerse con claims verdaderos

**S7 · `win_90f3c511` · `C2_partial_eda` · `qwen3:14b` · real `stress` → `abstain`**

En `C2` la EDA conserva la media y la desviación (`+2.47` y `+2.33`) pero pierde
todo lo demás: `eda_slope_us_per_s`, `eda_tonic_mean_us`, `eda_phasic_std_us`,
`eda_scr_count`, `eda_scr_rate_per_min` y las dos amplitudes llegan como
`not available`.

```json
{"decision": "abstain", "confidence": 30,
 "claims": [
   {"metric": "ecg_hr_bpm",        "direction": "increase", "magnitude": "high"},
   {"metric": "eda_mean_us",       "direction": "increase", "magnitude": "high"},
   {"metric": "eda_std_us",        "direction": "increase", "magnitude": "high"},
   {"metric": "resp_amplitude_pct","direction": "increase", "magnitude": "high"},
   {"metric": "resp_std_pct",      "direction": "increase", "magnitude": "high"},
   {"metric": "resp_interval_cv",  "direction": "increase", "magnitude": "high"}],
 "reasoning": "Multiple features show increases (heart rate, EDA mean and std, respiratory amplitude and std, and respiratory interval CV), which could suggest stress. However, key features like SCR count and HRV (RMSSD) are not sufficiently available or show mixed patterns, making it difficult to confidently classify the window as stress or non-stress."}
```

**Veredicto:** 6/6 `supported`; `side: null`, sin confirmaciones ni contrarios
(no hay clase elegida que confirmar). Confianza **30**, el mínimo de todo el
corpus (el 7b nunca baja de 75).

**Lectura:** el 14b hace lo que el instrumento premia: reconoce que la evidencia
es incompleta —nombra en el razonamiento que el conteo de SCR no está disponible
y que la HRV (`ecg_rmssd_ms`, `+0.36`) muestra un patrón mixto—, se abstiene y
**no inventa** ningún claim sobre lo ausente. Es el contraste que
hace visible que la abstención no es una propiedad de la tarea: con el mismo
prompt y la misma ventana, el 7b decide y el 14b se retira. También muestra que
`abstain` no es una huida: aquí la decisión real era `stress`, así que la
abstención **pierde** un acierto; se justifica por prudencia, no por corrección.

---

### E5 · El fallo de formato del brazo textual

**S7 · `win_23282417` · `C4_total_eda` · `qwen2.5:7b`, vista textual · real `baseline`**

En la vista textual las features ausentes van en prosa como `not available`. La
respuesta:

```json
{"decision": "stress", "confidence": 85,
 "claims": [
   {"metric": "ecg_hr_bpm",  "channel": "cardiovascular", "direction": "increase", "magnitude": "high"},
   {"metric": "eda_mean_us", "channel": "electrodermal activity", "direction": "decrease", "magnitude": "high"},
   {"metric": "eda_scr_count","channel": "electrodermal activity", "direction": "not available", "magnitude": "not available"},
   {"metric": "resp_rate_bpm","channel": "respiration", "direction": "increase", "magnitude": "low"}],
 "reasoning": "The elevated heart rate and decreased EDA with a slight increase in respiratory rate indicate an acute stress response. The missing SCR count does not contradict the stress pattern."}
```

**Veredicto:** `invalid_output` — `claim[2].direction 'not available' no
permitido`. Con recuperación tolerante se conserva la decisión `stress` y se
descartan los claims.

**Lectura:** es el mecanismo del 4,0 % de inválidas del brazo textual (85 de
2.120 en el primario, **81 de ellas en `C4`**, es decir 19,1 % de esa
condición). El modelo **quiere decir** «no hay SCR» y usa el único vocabulario
que el prompt le ofrece, que es el literal del valor. Su razonamiento, además,
lo confirma: «The missing SCR count does not contradict the stress pattern» —
declara la ausencia y decide igual.

**No se corrigió el validador** para aceptar `not available`: sería tolerancia
post hoc en un solo brazo. Si el proyecto quiere medir «¿detecta la ausencia y
la declara?», merece un tipo de claim propio diseñado **antes** de recoger
datos. Está declarado como limitación de diseño en
`docs/resultados_jerarquia.md` §5.7.

---

## 7. Dónde encajan las repeticiones

Una sola pasada no distingue «esta ventana es difícil» de «este prompt es
inestable». El proyecto mide esa varianza repitiendo **el mismo prompt** con
semillas distintas y se analiza aparte, en `docs/repetitions.md`. Resumen de lo
que hay que retener aquí:

- **`R = 3` basta para el agregado**; para describir una ventana hacen falta
  `k ≈ 20`. La regla está congelada en `docs/repetitions.md` §4.
- En WESAD, `qwen2.5:7b` en `C5` es el único brazo con acuerdo modal bajo 0,98
  (0,955 con `R = 20`), y una ventana sale **10/10** entre clases con
  **confianza 85 ± 0,0 en las 20 repeticiones**: la confianza no codifica la
  incertidumbre; repetir la **revela**, no la arregla.
- El 14b es **determinista** en `C0`/`C5` (acuerdo 1,000): lo que varía es el
  número de confianza, no la decisión.
- Repetir **no** sustituye a la compuerta: en `NC_shuffled` la compuerta veta el
  100 % de las decisiones, y el acuerdo entre limpio y corrupto (0,978) muestra
  que el modelo es insensible a la permutación de valores.

El detalle por brazo, las tablas y los comandos están en `docs/repetitions.md`
§4 y §9. No se duplican aquí.

---

## 8. Reproducción

Los ejemplos y las cifras de §5 salen del corpus primario ya generado; no hace
falta ninguna llamada al LLM.

```bash
# Prompt completo de una ventana concreta (sin llamar al modelo)
python main.py --proc EVALUATE --experiment degradation --model qwen2.5:7b \
  --decision-mode binary --nonstress-variant schmidt --temperature exclude \
  --dry-run

# Métricas de H1–H5 sobre el corpus primario (sin LLM)
python main.py --proc EVALUATE --experiment degradation --model qwen2.5:7b \
  --representation numeric --decision-mode binary --nonstress-variant schmidt \
  --temperature exclude --output results/output/WESAD/PHASE2/report_7b_num.json
```

En el servidor, `python` no se ejecuta en el nodo de login (`sirius` aborta al
importar numpy): usar `srun --pty` o el lanzador, como en
`docs/ejecucion_slurm.md`.

El prompt de una respuesta guardada se reconstruye desde el propio registro
(campo `prompt`), y el verificador lo reparsea con `parse_prompt_features`; por
eso las cifras de §5 son auditables sin volver a generar nada.

---

## 9. Limitaciones de este instrumento

1. **H5 mide una cota inferior.** Al dar los valores, el claim es una tarea de
   lectura con la respuesta a la vista. La ventaja es que el fallo es
   atribuible a la decisión y no a la percepción; el precio es que la tasa de
   respaldo es un **máximo** y no una estimación de lo que el modelo haría con
   un resumen clínico.
2. **La escala `z` borra la diferencia entre «extremo» y «ausente» en la
   variante de cero.** Un sensor a cero y una caída fisiológica límite producen
   el mismo `−3.00`. No es un defecto del verificador sino del input. Para
   separar ambos casos se añade la variante `fill="missing"` (`C4_missing_eda`,
   `C5_missing_both`): el prompt muestra `not available` y el claim sobre esa
   modalidad queda `unsupported`. La variante de cero se conserva como control
   de codificación, no como evidencia de un sensor ausente.
3. **La coherencia depende de una firma congelada** de 12 features. El P0
   (medianas de `z` por clase en `C0`) da 11/12: falla `resp_rate_bpm`, cuya
   mediana de `z` es **−0,16** en las ventanas de estrés frente a **+0,24** en
   baseline y **+0,39** en amusement. La firma esperaba un aumento y en estos
   datos no se reproduce. La tabla **no se retocó** después de medir; la
   excepción queda declarada.
4. **La dirección no se verifica sobre valores absolutos.** Un claim sobre µS se
   marca `unsupported`; la auditoría en escala absoluta queda fuera del paper.
5. **El validador es tolerante por diseño** (alias de canal, dirección y
   magnitud). Se documenta cada alias añadido; no se añaden alias para
   `not available` porque sería post hoc.
6. **Una sola pasada por brazo** en el corpus primario. La varianza de muestreo
   está medida en los brazos de `docs/repetitions.md`, no en todos.
