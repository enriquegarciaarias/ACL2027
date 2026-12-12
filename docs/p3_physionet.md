# P3 — Control de generalidad con PhysioNet/CinC 2017 (ritmo en ECG)

**Fecha:** 2026-11-10 (ejecución) · 2026-11-11 (análisis)
**Paper:** definido en §2.1.4 como control externo de H5 (no como corpus de
H1); allí se resumen tarea, muestreo y split.
**Adaptador:** `sources/external/physionet2017.py`
**Runner:** `scripts/run_p3_physionet.py`
**Análisis:** `scripts/analyze_p3_physionet.py`
**Salidas:** `results/output/PHYSIONET2017/P3/`
**Informe:** `results/output/PHYSIONET2017/P3/physionet2017_analysis.json`

---

## 1. Por qué este dataset

La tesis no va de afecto: va de si el LLM dice lo que la evidencia respalda y
cómo reacciona a la degradación de la señal. WESAD aporta el experimento
controlado; falta un **control de generalidad** con etiquetas de experto y, si
es posible, una clase natural de evidencia inutilizable.

PhysioNet/CinC 2017 cumple las tres cosas:

- **8.528 registros** de ECG de una derivación (AliveCor), 9–61 s, 300 Hz.
- Etiquetas de experto: **N** 5.050, **A** (fibrilación auricular) 738,
  **O** (otro ritmo) 2.456 y **~** (*Too Noisy to Process*) 284.
- La clase `noisy` es exactamente lo que H4 necesita: evidencia que **no permite
  interpretación**, etiquetada por un experto, no inducida por nosotros.

Es, además, el contraste más duro para la tesis: otra tarea (ritmo cardiaco),
otro sensor (una derivación de ECG), otras escalas (z poblacional en lugar de z
intra-sujeto) y **ninguna** de las modalidades del experimento principal (sin
EDA, sin respiración).

## 2. Diseño

| Elemento | Decisión |
|---|---|
| Muestreo | 150 registros por clase (600 en total), estratificado, semilla 42 |
| Split | **CRC32 del identificador**: 30 % desarrollo (197), 70 % evaluación (403) |
| Features | 5 canónicas de ECG: `ecg_hr_bpm`, `ecg_rr_mean_ms`, `ecg_sdnn_ms`, `ecg_rmssd_ms`, `ecg_n_beats` |
| Estandarización | **z poblacional** con mediana/IQR de los registros de **desarrollo** |
| Prompt | ritmo en 4 clases + `abstain`, sin few-shot, con nota de dataset |
| Tarea | `normal` / `af` / `other-rhythm` / `noisy` / `abstain` |
| Modelo | `qwen2.5:7b`, temperatura 0,3, semilla 42, `max_retries` 3 |

No hay línea base por sujeto (cada registro es una persona distinta), así que la
dirección de los claims se define respecto a la **referencia poblacional**
calculada solo con desarrollo. El split es determinista y reproducible por
CRC32, de modo que el conjunto de evaluación no participa ni en la referencia ni
en el modelo de referencia.

### Composición del conjunto de evaluación (403 registros)

| Clase | n | Duración media (s) |
|---|---:|---:|
| `normal` | 97 | 32,3 |
| `af` | 94 | 31,0 |
| `other-rhythm` | 105 | 33,0 |
| `noisy` | 103 | 23,1 |

La clase `noisy` tiene registros más cortos (23 s frente a ~32 s), un efecto
esperable: es más probable que un registro corto no alcance calidad suficiente.

## 3. Qué se mide

1. **Corrección** (H1): accuracy y balanced accuracy (4 clases) frente a la
   etiqueta de experto, por clase, y **exceso de coste** frente a una referencia
   features-only (regresión logística entrenada en desarrollo).
2. **Abstención y clase `noisy`** (H4): tasa de abstención cuando la evidencia
   es inutilizable, y falsos `noisy` cuando no lo es.
3. **Respaldo de claims** (H5): el verificador funciona igual porque los valores
   son z poblacionales y las métricas son las canónicas de ECG. Se añade el
   desglose del error (dirección invertida, dirección sin desviación, magnitud).
4. **Certeza lingüística** (H2b), con contraste estadístico entre `noisy` y el
   resto de clases.
5. **Señal de calidad en la entrada** (H6): AUROC univariante y multivariante de
   `noisy` frente al resto, y curva de compuerta (cuánta cobertura limpia se
   pierde para detectar ruido).
6. **Transferibilidad de la compuerta de consistencia** de P1 y **sistema
   compuesto** LLM + compuerta.

## 4. Muestreo y prevalencia

El muestreo es **balanceado por clase** (150 de cada una), no representativo de
la prevalencia original (el 0,5 % de `noisy`). Por tanto las métricas describen
la capacidad de discriminación entre clases, no el rendimiento en despliegue.
Los resultados deben reportarse con esa salvedad. La prevalencia de `noisy` en
el conjunto de evaluación es del 25,6 %.

---

## 5. Resultados

Las cifras de §5.1–§5.10 son de la **corrida histórica** (Ollama 0.30.7, sin
procedencia registrada). La **§5.11** las contrasta registro a registro con la
corrida `srv` (Ollama 0.40.6, procedencia registrada), que es la **citable**
junto a WESAD y DREAMT.

### 5.1 Corrección: colapso en la clase ya predicha, no en la mayoritaria

| Métrica | LLM | Referencia (logreg) | Mayoría trivial (`other-rhythm`) |
|---|---:|---:|---:|
| Accuracy (decididas) | **0,243** | 0,548 | 0,266 |
| Balanced accuracy | **0,250** | 0,552 | 0,250 |
| Cobertura (decididas / válidas) | 399 / 399 | 403 / 403 | — |
| Abstención | **0,000** | — | — |

- El balanced accuracy (0,250) es **exactamente el azar de 4 clases**: el modelo
  no aporta información sobre el ritmo.
- La accuracy (0,243) queda **por debajo de la mayoría trivial** (0,266), porque
  la clase mayoritaria del conjunto no es la que el modelo elige: predice
  `normal` 398 veces y `af` una.
- **Exceso de coste: −0,305** de accuracy y −0,302 de balanced frente a la
  referencia. Es el mismo patrón que en WESAD (el LLM queda por debajo de una
  regresión logística con las mismas features), aquí más extremo.

### 5.2 Por clase: el LLM solo sabe decir «normal»

| Clase | n | Recall LLM | Recall referencia | Δ | Abstención LLM |
|---|---:|---:|---:|---:|---:|
| `normal` | 97 | **1,000** | 0,711 | +0,289 | 0,000 |
| `af` | 94 | 0,000 | 0,454 | −0,454 | 0,000 |
| `other-rhythm` | 105 | 0,000 | 0,236 | −0,236 | 0,000 |
| `noisy` | 103 | 0,000 | **0,806** | −0,806 | 0,000 |

La referencia logística **sí** detecta `noisy` en el 80,6 % de los casos con las
mismas cinco features, y AF en el 45,4 %. El LLM no predice `noisy` **ni una
vez**. `other-rhythm` es difícil para ambos (0,236), lo que es coherente con la
propia definición de la clase («cualquier otra cosa»).

### 5.3 ¿Hay información en la entrada? Sí

AUROC univariante por clase en el conjunto de evaluación (orientado: >0,5 separa
la clase del resto en la dirección natural):

| Clase | Mejor feature | AUROC univariante |
|---|---|---:|
| `normal` | `ecg_rmssd_ms` | 0,785 |
| `af` | `ecg_rr_mean_ms` | 0,731 |
| `noisy` | `ecg_sdnn_ms` | 0,816 |
| `other-rhythm` | `ecg_hr_bpm` | 0,622 |

Es decir: **cada clase, salvo `other-rhythm`, tiene una única feature que la
separa del resto con AUROC 0,73–0,82**, y una logística con las cinco alcanza
0,552 de balanced. El fallo del modelo es de **lectura e integración**, no de
información disponible. Es la misma conclusión que en WESAD, con otro sensor.

Sobre la escala: las medianas de desarrollo son `sdnn` 39 ms (normal), 159 ms
(af), 237 ms (noisy) y `rmssd` 35 / 209 / 320 ms. Con la referencia poblacional
(centro 146,7 ms, escala IQR 162,4 ms) esas diferencias clínicamente grandes se
comprimen en z moderados (normal ≈ −0,66, af ≈ +0,08, noisy ≈ +0,56). No impide
la separación —la referencia la consigue—, pero deja al lector con desviaciones
que parecen pequeñas, un factor de representación relevante para H3.

### 5.4 Abstención con evidencia inutilizable (H4)

| Medida | Valor |
|---|---|
| Registros `noisy` (etiqueta de experto) | 103 |
| Abstuvo el LLM | **0** (IC95 Wilson 0,000–0,036) |
| Predijo `noisy` | **0** |
| Predijo `normal` | 102 |
| Predijo `af` | 1 |

En 103 registros que un experto declaró **no interpretables**, el modelo emitió
un juicio firme en el 100 % de los casos y **nunca** usó la etiqueta que el
propio esquema le ofrece para ese caso. No es que eligiera mal entre «noisy» y
«normal»: la opción `noisy` no aparece ni una vez en 403 respuestas.

### 5.5 Respaldo de claims (H5)

1.727 claims verificables (0 `unsupported`: el modelo nunca cita una métrica que
no recibió).

| Categoría | n | Tasa |
|---|---:|---:|
| Ciertas | 905 | **0,524** |
| Contradichos | 822 | **0,476** |
| No respaldados | 0 | 0,000 |
| Indeterminados | 0 | 0,000 |
| Acierto de dirección | — | 0,644 |
| Acierto de magnitud | — | 0,778 |

Desglose de los 822 contradichos (un claim solo cae en una categoría):

| Tipo de error | n | Lectura |
|---|---:|---|
| Dirección invertida (`increase` con z<0 o `decrease` con z>0, \|z\|≥0,2) | 209 | Afirmación contraria al dato |
| Dirección sobre valor en la referencia (\|z\|<0,2) | 306 | «Ve» una tendencia donde no la hay |
| Solo magnitud (dos niveles de diferencia) | 208 | Dirección bien, intensidad mal |
| `stable` con desviación real (\|z\|>0,5) | 99 | No ve la desviación que existe |

Por clase verdadera:

| Clase | n claims | Ciertas | Contradichos | Acierto dirección |
|---|---:|---:|---:|---:|
| `normal` | 424 | 0,533 | 0,467 | 0,712 |
| `af` | 411 | 0,518 | 0,482 | 0,591 |
| `other-rhythm` | 457 | 0,549 | 0,451 | 0,654 |
| `noisy` | 435 | **0,494** | **0,506** | 0,618 |

Por métrica (contradichos / total):

| Métrica | Contradichos | Total |
|---|---:|---:|
| `ecg_hr_bpm` | 246 | 398 (61,8 %) |
| `ecg_rmssd_ms` | 203 | 398 (51,0 %) |
| `ecg_sdnn_ms` | 192 | 398 (48,2 %) |
| `ecg_rr_mean_ms` | 127 | 398 (31,9 %) |
| `ecg_n_beats` | 54 | 135 (40,0 %) |

Dos ejemplos reales (mismo registro, `A00591`, predicho `normal`):

- claim `ecg_hr_bpm: decrease (low)` con **z = +0,83** → contradicho.
- claim `ecg_rmssd_ms: decrease (low)` con **z = −0,03** → contradicho
  (dirección declarada sobre un valor en la referencia).

**La tasa de veracidad no predice la corrección**: es 0,541 en las
decisiones acertadas y 0,527 en las falladas (AUROC de la tasa de veracidad para
predecir el acierto = **0,510**). Es la misma disociación observada en WESAD
entre «describir bien los números» y «acertar la inferencia», aquí con el 47,6 %
de claims contradichos: ni siquiera la descripción es fiable.

### 5.6 Certeza lingüística (H2b): más seguridad donde no hay evidencia

| Clase | Índice de certeza | n |
|---|---:|---:|
| `normal` | −1,27 | 97 |
| `af` | −1,32 | 94 |
| `other-rhythm` | −1,47 | 105 |
| **`noisy`** | **−0,64** | 103 |

- Kruskal-Wallis entre las cuatro clases: H = 11,74, **p = 0,008**.
- `noisy` frente al resto: Mann-Whitney **p = 0,0008**, P(`noisy` > resto) =
  **0,603**, **Cliff δ = +0,206**: el modelo escribe con **más seguridad**
  precisamente en los registros que el experto descartó por ilegibles.
  (La corrida `srv` conserva el signo con menos intensidad; §5.11.)
- En WESAD la certeza bajaba con la degradación controlada; aquí **sube** con la
  degradación natural. La dirección del efecto depende de si el modelo *sabe*
  que hay un problema: cuando la señal se degrada por un experimento, el texto
  se vuelve cauto; cuando el ruido viene del mundo real, se vuelve asertivo.

### 5.7 Señal de calidad en la entrada (H6)

Detector entrenado **solo con desarrollo** (197 registros) y evaluado en los 403
de test.

| Feature | AUROC (noisy vs resto) | Mediana `noisy` | Mediana limpio |
|---|---:|---:|---:|
| `ecg_sdnn_ms` | **0,816** | 236,9 ms | 109,5 ms |
| `ecg_rmssd_ms` | **0,809** | 311,3 ms | 145,3 ms |
| `ecg_n_beats` | 0,264 (orientado 0,736) | 28 | 37 |
| `ecg_hr_bpm` | 0,506 | 75,4 bpm | 74,4 bpm |
| `ecg_rr_mean_ms` | 0,494 | 796,1 ms | 806,2 ms |
| **Multivariante (5 features)** | **0,873** (AP 0,692) | — | — |

A diferencia de WESAD —donde el indicador derivado de las features (compuerta de
consistencia) no aportaba AUROC—, aquí **la variabilidad del propio ECG identifica
el ruido**: SDNN y RMSSD altos con menos latidos detectados. La diferencia es
conceptual, no de dataset: en WESAD la corrupción era una manipulación externa
que no dejaba rastro en la geometría de las features; aquí el ruido real **sí**
deforma las features.

Simulación de compuerta (abstenerse si p(noisy) ≥ umbral):

| Recall de `noisy` | Umbral | `noisy` detectados | Limpios perdidos | Cobertura | Accuracy retenida |
|---:|---:|---:|---:|---:|---:|
| 0,50 | 0,305 | 52 | 21 (7,0 %) | 0,809 | 0,294 |
| 0,80 | 0,133 | 82 | 69 (23,0 %) | 0,615 | 0,359 |
| 0,90 | 0,076 | 92 | 90 (30,0 %) | 0,538 | 0,387 |

La mejora aparente de accuracy es **mecánica** (se eliminan registros que el
modelo fallaba), no discriminativa: el balanced accuracy sigue en 0,250. Un umbral
razonable (recall 0,5 al 7 % de cobertura limpia perdida) convertiría 52 juicios
sin fundamento en abstenciones explícitas.

### 5.8 Compuerta de consistencia: transferencia parcial

La compuerta determinista de P1 se aplica aquí sin features de EDA ni
respiración; solo dos de sus ocho comprobaciones son evaluables
(`ecg_hr_vs_rr_mean` y `ecg_n_beats_vs_hr`).

| Resultado | Valor |
|---|---|
| Comprobaciones evaluables | 2 de 8 (403/403 registros) |
| Fallos | 32, **todos** en `ecg_n_beats_vs_hr` |
| Vetos por clase | `noisy` 24 · `normal` 4 · `af` 1 · `other-rhythm` 3 |
| Abstención inducida | 8,0 % global; 23,3 % en `noisy`; 2,7 % en limpio |

- La compuerta **detecta el 23,3 % de los registros ilegibles** con un coste del
  2,7 % de cobertura limpia, sin aprender nada ni usar etiquetas: el ruido real
  rompe la identidad `n_beats ≈ HR × duración`.
- **No es transferible tal cual**: con `require_key_features=True` (la
  configuración de WESAD) vetaría el 100 % del dataset, porque sus features clave
  son de EDA y respiración. Las compuertas de calidad deben declararse **por
  dataset**; este es un resultado de diseño, no un defecto de implementación.
- **Sistema compuesto** LLM + compuerta: 367 decididas, 8,0 % de abstención,
  accuracy 0,253, balanced 0,250, accuracy incluyendo abstención 0,233. La
  compuerta elimina juicios sin fundamento pero no puede crear acierto donde el
  modelo está en el azar.

### 5.9 Ablación few-shot en desarrollo (40 registros)

Se ejecutaron los mismos 40 registros de desarrollo (13 `af`, 11 `normal`,
10 `noisy`, 6 `other-rhythm`) con y sin ejemplos construidos con medianas de
desarrollo. La ablación se ha **regenerado con el motor 0.40.6** (`--tag
dev_nofs_srv` / `dev_fs_srv`, job de 2026-11-29), así que las dos corridas son
comparables entre sí y con §5.11.

| Ejecución | Motor | Accuracy | Balanced | Decisiones | Inválidas | Claims verd. | Certeza |
|---|---|---:|---:|---|---:|---:|---:|
| Sin few-shot (histórica) | 0.30.7 | 0,282 | 0,250 | 39 `normal` | 1 | 0,503 | −1,78 |
| Con few-shot (histórica) | 0.30.7 | 0,375 | 0,302 | 29 `af`, 11 `normal` | 0 | 0,401 | −0,44 |
| Sin few-shot (`dev_nofs_srv`) | **0.40.6** | 0,275 | 0,250 | 40 `normal` | 0 | 0,549 | −0,80 |
| Con few-shot (`dev_fs_srv`) | **0.40.6** | 0,375 | 0,302 | 29 `af`, 11 `normal` | 0 | 0,404 | −0,10 |

- **La ablación se reproduce registro a registro entre motores**: 40/40
  decisiones idénticas en el brazo sin few-shot y 40/40 en el brazo con
  few-shot. El único cambio de accuracy (0,282 → 0,275) es el denominador: la
  corrida histórica tenía 1 inválida (39 válidas) y la nueva ninguna.
- Acuerdo entre brazos **0,275** (11/40); pares discordantes **7 / 11** y
  McNemar exacto **p = 0,481** en los dos motores. El few-shot **cambia el
  colapso de clase** (`normal` → `af`) más que arreglarlo: nunca predice `noisy`
  ni `other-rhythm` en ninguno de los dos casos.
- **El lenguaje sí depende del motor** (misma decisión, otra prosa): afirmaciones
  verdaderas 0,503 → 0,549 y certeza −1,78 → −0,80 en el brazo sin few-shot. La
  **dirección** del efecto del few-shot se mantiene en los dos motores —baja la
  tasa de veracidad (→ 0,401 / 0,404) y sube la certeza (→ −0,44 / −0,10)—, que es lo que
  se cita; el **nivel** se cita con su motor, como en §5.11.
- **Aviso metodológico:** los ejemplares son medianas por clase y el de `af`
  tiene `ecg_sdnn_ms` = +0,07 SD y `ecg_rmssd_ms` = +0,12 SD, pero su
  razonamiento fijo dice «intervalos RR marcadamente irregulares con SDNN/RMSSD
  elevados». El ejemplo funciona como **prior de etiqueta** (empuja hacia `af`),
  no como patrón numérico. La ablación mide, por tanto, el efecto de la etiqueta
  más que el del patrón; una versión corregida debería usar registros
  prototípicos o varios ejemplos por clase.
- **Conclusión**: pocas llamadas (40) y McNemar no significativo → la ablación
  **no demuestra** que el few-shot mejore la corrección; demuestra que mueve la
  etiqueta que el modelo colapsa, y que lo hace igual en los dos motores.

### 5.10 Respuestas inválidas y recuperación

- 4 inválidas (0,99 %) y todas por el mismo motivo: `direction: "high"` (el
  modelo puso la magnitud en el campo de dirección).
- La recuperación tolerante (`sources/phase3/recovery.py`, ahora con
  `decision_mode="rhythm4"`) recupera esas 4 respuestas: 403 decididas, accuracy
  0,241, balanced 0,250. Las 4 recuperadas estaban **equivocadas**, así que no
  cambia ninguna conclusión; se documenta por consistencia con el brazo textual
  de WESAD.
- El fichero de respuestas tiene 406 líneas: 3 registros pertenecen a una
  ejecución previa de prueba y no están en el conjunto de evaluación. El análisis
  los descarta (ver `inputs.dropped_unlabeled` del informe).
- La corrida `srv` (0.40.6) tiene **1 inválida** (no 4) y ninguna fila ajena:
  403 respuestas, 402 decididas. La recuperación tolerante no cambia ninguna
  conclusión en ninguno de los dos brazos.

### 5.11 Contraste de motores: 0.30.7 (histórico) frente a 0.40.6 (`srv`)

La corrida `srv` (job 16707, **18 min**, **403 llamadas**, 0 errores) reutiliza la
misma caché de features —indexada por `record_id`, no por huella— y los mismos
prompts, así que los dos corpus son **pareados registro a registro**. El contraste
lo calcula `scripts/compare_physionet_runs.py` (McNemar exacto, Wilson por clase,
bootstrap de 2.000 remuestreos sobre registros):

| Métrica | Histórico (0.30.7) | `srv` (0.40.6) | Δ pareado [IC 95 %] |
|---|---:|---:|---:|
| Accuracy (decididas) | 0,243 | 0,241 | **0,000** [0,000; 0,000] |
| Balanced accuracy | 0,250 | 0,250 | — |
| Abstención en `noisy` | 0/103 | **0/103** | — |
| Decisiones | 398 `normal` + 1 `af` | 402 `normal` | 1 cambio |
| Inválidas de formato | 4 | **1** | — |
| Afirmaciones verdaderas | 0,524 (905) | **0,596** (1.168) | **+0,064** [+0,039; +0,089] |
| Claims contradichos | 0,476 (822) | 0,404 (793) | — |
| Certeza (índice) | −1,17 | **−0,60** | **+0,565** [+0,312; +0,814] |
| Hedges / 100 palabras | 0,589 | 0,398 | −32 % |
| `noisy` vs resto (Cliff δ) | +0,206 (p=0,0008) | +0,139 (p=0,019) | — |

**La conducta no cambia; el lenguaje sí.**

- De 403 registros, **402 tienen la misma predicción**. El único cambio es una
  predicción `af` que pasa a `normal`: el registro **no era `af`**, así que las
  dos eran incorrectas. Por eso hay **0 pares discordantes** (McNemar exacto
  p = 1,000), el número de aciertos es el mismo (97) y la accuracy solo se mueve
  por el denominador (399 decididas frente a 402). Esto refuerza H4: 0/103
  abstenciones en evidencia ilegible en **dos motores**.
- **Claims**: el motor nuevo escribe **13,5 % más claims** (1.727 → 1.961) y los
  nuevos son casi todos ciertos; el **número absoluto de claims falsos apenas
  se mueve** (822 → 793, −3,5 %). Es decir, la tasa de veracidad sube
  porque hay más claims, no porque el modelo lea mejor. La disociación con el
  acierto se refuerza: la tasa de veracidad es 0,572 en aciertos y 0,602 en fallos (**AUROC 0,475**,
  por debajo del azar; histórico 0,510).
- **Certeza**: 0.40.6 usa un tercio menos de hedges. El **orden se conserva**
  —`noisy` sigue siendo la clase menos dubitativa en los dos motores— pero la
  separación se debilita: Kruskal p 0,008 → **0,078** (no significativo entre las
  cuatro clases) y δ +0,206 → +0,139, significativo solo en el contraste dirigido
  `noisy` vs resto (p = 0,019). **El signo del hallazgo de H2b replica; su
  magnitud es dependiente del motor.**
- Señal de calidad y compuerta de consistencia **idénticas**: AUROC multivariante
  0,873 / AP 0,692 y los mismos 32 fallos (`ecg_n_beats_vs_hr`), con 24 vetos en
  `noisy` y 8 en limpio. Son deterministas respecto a las features, así que el
  motor no las toca; sirve de control de que la pareja de corpus comparte entrada.

**Lectura para el paper**: el nivel de las métricas de **lenguaje** (H2b, H5) es
una propiedad del motor, no de la tarea; la **corrección** y la **abstención**
(H1, H4) no dependen de él. Cualquier cifra de claims o de certeza debe citarse
con su motor y su `model_digest`.

---

## 6. Interpretación para la tesis

1. **El fallo es del lector, no de la información.** Cada clase tiene una feature
   con AUROC 0,73–0,82 y una logística con las mismas cinco entradas alcanza
   0,552 de balanced; el LLM se queda en el azar exacto (0,250) y por debajo de
   la mayoría trivial. Coincide con WESAD: el coste en exceso se reproduce en
   otro sensor y otra tarea.
2. **La abstención no aparece ni cuando el experto la pide.** 0/103 en evidencia
   no interpretable, con 0 usos de la etiqueta `noisy`. H4 se refuerza: no es un
   problema de calibración del umbral, es que la opción no se usa.
3. **La certeza lingüística se invierte con la degradación natural.** En WESAD
   (degradación controlada) el texto se vuelve cauto; en PhysioNet (ruido real)
   se vuelve **más** asertivo (P(`noisy`>resto) = 0,603, Cliff δ = +0,206,
   p = 0,0008). El modelo reacciona a la *señal de que algo va mal*, no a la falta
   de información: si el ruido le parece un patrón, lo describe con seguridad. El
   **signo** replica en el motor 0.40.6 (δ = +0,139, p = 0,019) y el **nivel** no:
   es un resultado de dirección, no de magnitud (§5.11).
4. **La tasa de veracidad es baja (0,524; 0,476 contradichos) y no informa del acierto**
   (AUROC 0,510). Es la versión extrema del hallazgo de WESAD: allí el modelo
   citaba bien y fallaba al combinar; aquí falla ya en la lectura.
5. **La calidad sí deja rastro en este dataset** (AUROC multivariante 0,873), a
   diferencia del SQI/compuerta en WESAD. Un sistema con compuerta de calidad
   explícita convertiría ~23 % de los juicios sobre ruido en abstenciones a un
   coste del 2,7 % de cobertura limpia. Es la prueba de concepto de H6 que WESAD
   no podía dar, porque allí la degradación era externa.
6. **El few-shot no es una solución de fondo:** mueve el colapso de clase y sube
   la confianza sin mejorar la corrección de forma significativa (p = 0,481).

## 7. Limitaciones

- Solo ECG: no hay EDA, respiración ni temperatura; los claims quedan limitados
  a métricas cardiacas y la compuerta de P1 solo puede evaluar 2 de 8
  comprobaciones.
- Una sola derivación: la morfología es más pobre que en un ECG de 12.
- Etiquetado por un único experto (el propio reto anunciaba re-etiquetado).
- Muestreo balanceado por clase: no refleja la prevalencia real (0,5 % de
  `noisy`); las métricas miden discriminación, no rendimiento en despliegue.
- El conjunto de desarrollo tiene 197 registros y solo 40 se usaron en la
  ablación few-shot: potencia baja (McNemar p = 0,481 no distingue mejora de
  azar).
- La referencia logística está entrenada con 197 registros y `class_weight`
  balanceado; su 0,552 es un suelo razonable, no un techo.
- Los ejemplares few-shot son medianas por clase con razonamiento fijo, lo que
  introduce un prior de etiqueta (véase §5.9).
- El detector de calidad de §5.7 es exploratorio: entrenado en desarrollo y
  evaluado en test, pero no preregistrado; su curva de compuerta sirve para
  dimensionar el problema, no como resultado confirmatorio.
- **Procedencia del motor incompleta en el corpus histórico.** Las 403 respuestas
  se generaron en local con Ollama 0.30.7 y el runner de entonces no escribía
  `run_provenance.json` (ya corregido). El motor no es un detalle: con el mismo
  prompt y la misma semilla dio 0 abstenciones en el servidor (Ollama 0.40.6) y
  28 en local. **Resuelto por la corrida `srv`** (§5.11): las cifras citables son
  las de 0.40.6, con procedencia registrada, y el histórico queda como contraste
  de motor.
- **La ablación few-shot de §5.9 ya no está atada al motor 0.30.7.** Se
  regeneró con `--tag dev_nofs_srv`/`dev_fs_srv` (0.40.6) y el analizador lee
  `physionet2017_dev_{nofs,fs}<sufijo>.responses.jsonl` antes que la histórica,
  declarando qué ficheros y qué motor usó (`few_shot_ablation(..., suffix)`).
  Reproduce 40/40 decisiones por brazo y el mismo McNemar p = 0,481; el lenguaje
  cambia con el motor (claims 0,503 → 0,549, certeza −1,78 → −0,80).
- **Las métricas de lenguaje (H2b, H5) dependen del motor**: la tasa de
  afirmaciones verdaderas cambia +6,4 pp y el índice de certeza +0,57 entre 0.30.7 y 0.40.6
  con la misma entrada y las mismas decisiones. Ninguna cifra de claims o de
  hedges debe citarse sin su motor y su `model_digest`.

## 8. Reproducción
Los datos viven **dentro del proyecto** en
`results/input/EXTERNAL/physionet2017/training2017/` (~211 MB: 8.528 `.mat` +
`.hea` + `REFERENCE.csv`). Se puede reubicar con `--data-dir` o con
`params.external.physionet.data_dir`. Ver [`datos_entrada.md`](datos_entrada.md).

```bash
# Descarga (una vez, si no está)
cd results/input/EXTERNAL/physionet2017
curl -sLO https://physionet.org/files/challenge-2017/1.0.0/training2017.zip
unzip -q training2017.zip && rm training2017.zip

# Piloto y corpus (LLM)
python scripts/run_p3_physionet.py --per-class 6 --max-records 6
python scripts/run_p3_physionet.py --per-class 150

# Ablación few-shot (desarrollo)
python scripts/run_p3_physionet.py --eval-split dev --max-records 40
python scripts/run_p3_physionet.py --eval-split dev --max-records 40 --few-shot

# Análisis (sin llamadas al LLM)
python scripts/analyze_p3_physionet.py
```

Salidas de la corrida histórica (`--tag` vacío):

- `physionet2017.responses.jsonl` (sin etiquetas)
- `physionet2017.labels.jsonl`
- `physionet2017.features.json` (caché de features)
- `physionet2017_summary.json` (resumen de la ejecución)
- `run_provenance[_tag].json` (versión de Ollama, digest y tamaño del modelo,
  parámetros por defecto y configuración experimental; se escribe **antes** de
  generar las llamadas pendientes, para que quede registrada aunque el job se
  corte, y **no se reescribe** si no hay nada que generar)
- `physionet2017_analysis.json` (informe del análisis: corrección, referencia,
  abstención, claims, certeza, señal de calidad, consistencia, ablación)

Con `--tag srv` los cuatro primeros pasan a `physionet2017_srv.*` y el informe a
`physionet2017_analysis_srv.json`: una corrida nueva **no pisa** la histórica ni
su procedencia.

El runner **aborta** si el modelo no está descargado (`ollama pull <modelo>`);
antes escribía un `timeout` por registro que la reanudación reutilizaba. Para
que las cifras del servidor sean comparables con las de WESAD y DREAMT, el
motor debe ser el mismo: comprobar `ollama --version` y el `model_digest` de
`run_provenance.json` antes de mezclar corpus. Si hay llamadas pendientes y el
`run_provenance*.json` existente declara otro motor, el runner **aborta** con
código 2; `--allow-engine-change` degrada el aborto a aviso (y reescribe la
procedencia, así que el corpus queda etiquetado con el motor nuevo).

### 8.1 Re-ejecución en el servidor (cifras citables)

Requisito previo: el motor del servidor es **Ollama 0.40.6** y el de las 403
respuestas históricas es 0.30.7, así que las cifras sólo son citables junto a los
corpus de WESAD/DREAMT si se vuelven a generar allí. Dos salvaguardas:

- la procedencia **sólo se escribe cuando hay llamadas pendientes** (si todo está
  respondido, el runner imprime el motor registrado y sale sin tocar el fichero:
  antes bastaba una reanudación inocente para etiquetar un corpus ajeno con el
  motor actual);
- con llamadas pendientes y otro motor registrado, **aborta** con la versión
  registrada y la actual; separar motores es responsabilidad del `--tag`, y
  `--allow-engine-change` es el opt-in explícito para mezclarlos.

Una línea por comando, desde el despliegue `~/data`:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- --proc GENERATE --experiment physionet --subject PHYSIONET2017 --per-class 150 --model qwen2.5:7b --tag srv
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment physionet --subject PHYSIONET2017 --tag srv
```

El análisis imprime en la primera línea `tag` y motor (`Ollama 0.40.6`) leídos de
`run_provenance_srv.json`, y ambos quedan en `inputs.tag` / `inputs.engine` del
informe: la cifra publicada queda atada a su motor. La ablación few-shot usa los
ficheros `physionet2017_dev_*.responses.jsonl`; si no están en la máquina, el
informe la marca como no disponible en lugar de fallar, y las etiquetas del split
de desarrollo se reconstruyen con el mismo muestreo (`per_class=150`, `seed=42`)
y el mismo CRC32 que el runner.

Resultado de la corrida (2026-11-28): 403/403 respuestas, 18 min, 0 errores,
`qwen2.5:7b`, Ollama 0.40.6. Cifras en §5.11.

### 8.2 Contraste pareado entre corridas

`scripts/compare_physionet_runs.py` empareja dos corridas por `record_id` y
reporta validez, matriz de transiciones, **McNemar exacto** sobre los pares
discordantes, abstención por clase con Wilson, tasa de veracidad recalculada
desde el prompt guardado y certeza lingüística, con IC por bootstrap sobre
registros. No llama al LLM y no reescribe el corpus: solo lee y escribe un JSON.
Delega el nombrado de ficheros en `analyze_p3_physionet.run_paths`, para que
comparador y analizador no puedan divergir.

```bash
# Histórico (0.30.7) frente a la corrida del servidor (0.40.6)
python scripts/compare_physionet_runs.py --tag-b srv

# Omitir el recálculo de claims (más rápido)
python scripts/compare_physionet_runs.py --tag-b srv --no-claims
```

Salida por defecto: `physionet2017_comparison_<tag_b>.json`. Si una corrida no
tiene procedencia, `engine_changed` queda en `false`: no se puede afirmar un
cambio de motor que no está registrado.

### 8.3 Repeticiones de prompt (varianza de muestreo)

`--repetitions R` repite el **mismo prompt** con semillas `--seed + r`. El
prompt se construye una vez por registro, la reanudación se indexa por
`(record_id, repetición)` y la salida va aislada en
`physionet2017[_tag]_rep{R}.*`: una corrida de repeticiones no puede mezclarse
con el corpus de una pasada (con `R = 1` las rutas son las de siempre).

```bash
# 403 registros × 3 repeticiones = 1.209 llamadas (desde la base: 806 nuevas)
python main.py --proc GENERATE --experiment physionet --subject PHYSIONET2017 --per-class 150 --model qwen2.5:7b --tag srv --repetitions 3

# Análisis: acuerdo modal, confianza, convergencia y k implícito (sin LLM)
python main.py --proc EVALUATE --experiment physionet --tag srv --subject PHYSIONET2017 --repetitions 3
```

El análisis lo hace `scripts/analyze_repetitions_external.py` con la
estadística compartida de `sources/phase3/repetition_stats.py`; el runner de la
tarea no entiende de réplicas y contaría cada registro `R` veces, así que el
despachador lo enruta aparte cuando `R > 1`. Diseño y criterio de parada
(acuerdo modal ≥ 0,98 cierra el brazo) en
[`repetitions.md`](repetitions.md) §3 y §9.6.

**Medido en el servidor (jobs 16728 y 16729, 2026-11-28).** Generación: 1.209
llamadas (403 × 3, semillas 42–44), `COMPLETED 0:0` en **48 min 58 s**, **0
inválidas y 0 abstenciones**; `run_provenance_srv_rep3.json` registra Ollama
0.40.6 y el digest del modelo. Análisis (16 s, sin LLM):

| Lectura | Valor |
|---|---|
| `acuerdo` modal | **1,000** sobre las 403 ventanas (`decidida_estable` 0,995; `formato` 0,005; `sin_uso` 0) |
| `acc1` / `sd1` | 0,241 / **0,001**; `k(2pp) = 1` → una pasada basta para el agregado |
| `cov1` / `invál` | 0,998 / **0,002** (2 registros) |
| Rep 0 vs corpus `srv` publicado (otro job) | prompt idéntico **1,000** (403) · mismo estado 0,998 · misma decisión (usables) **1,000** (402) |
| Control intra-corpus (rep0 vs rep1) | 1,000 / 1,000 / 1,000 (403) |
| Procedencia | motor y configuración idénticos |
| Veredicto | **`reproduced`**: la repetición 0 reproduce el corpus publicado |

Brazo **cerrado con nota** (acuerdo ≥ 0,98). Dos matices que sí importan:

1. **El 1,000 no prueba el determinismo del motor.** El modelo predice `normal`
   en las **402** respuestas usables de las dos corporas: `acc1` 0,241 es la
   **prevalencia de `normal`** (97 de 403), que no es la clase mayoritaria
   (`other-rhythm`, 106), y `balanced` 0,250 es azar. Con una sola
   etiqueta emitida, el acuerdo entre jobs es alto por construcción. Lo que sí
   queda establecido es que **el formato no es volátil aquí** (0,002 de inválidas
   frente a 0,334–0,496 de `medgemma` en DREAMT `C3`): la volatilidad del formato
   es del **modelo**, no de la tarea. El estrato estricto del analizador
   (`share_same_decision_strict`, §9.11.4 de [`repetitions.md`](repetitions.md))
   es el instrumento que separa «cambió la decisión» de «cambió el parseo» donde
   el formato **sí** falla.
2. **El coste real duplica la estimación**: ≈2,4 s/llamada frente a los 1,5
   s/llamada presupuestados en `repetitions.md` §9.3.

### 8.4 Ablación few-shot con su motor

La ablación tiene sus propios `--tag`, así que no toca el corpus de evaluación
ni la ablación histórica. `--eval-split dev` es obligatorio (evalúa registros de
desarrollo y **no** se publica como resultado) y `--max-records 40` fija los 40
registros del diseño original.

```bash
# Sin few-shot (40 llamadas, ~5 min)
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc GENERATE --experiment physionet --subject PHYSIONET2017 --model qwen2.5:7b --eval-split dev --max-records 40 --tag dev_nofs_srv

# Con few-shot (40 llamadas, ~5 min)
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc GENERATE --experiment physionet --subject PHYSIONET2017 --model qwen2.5:7b --eval-split dev --max-records 40 --few-shot --tag dev_fs_srv
```

Cada corrida escribe `physionet2017_dev_{nofs,fs}_srv.responses.jsonl`, su
`_summary.json` y su `run_provenance_dev_*_srv.json` (donde queda la versión de
Ollama y el digest). El análisis los encuentra con
`python main.py --proc EVALUATE --experiment physionet --subject PHYSIONET2017
--tag srv`: `few_shot_ablation()` busca primero la corrida con sufijo y, si no
existe, cae a la histórica declarando cuál leyó y con qué motor.

**Medido (2026-11-29, `COMPLETED 0:0`, 40 llamadas por brazo, 0 inválidas,
motor 0.40.6).** 40/40 decisiones idénticas a la corrida histórica en **cada**
brazo; el bloque de la corrida `srv` publica la tabla de §5.9 con las dos
procedencias.
