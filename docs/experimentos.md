# Experimentos y resultados — visión general

**Actualizado:** 2026-12-12

Este documento es el **punto de entrada único** al trabajo experimental del
proyecto. Contiene, en este orden:

1. un **resumen ejecutivo** (qué se construyó, qué se midió, resultados en una
   página y qué es firme frente a exploratorio);
2. un **inventario de todos los experimentos** con su pregunta, datos, tamaño
   muestral, métrica clave, resultado, estado y documento de detalle;
3. el **detalle compacto de cada experimento**;
4. **limitaciones transversales**, **pendientes** y **mapa de documentos**.

Para el detalle metodológico completo de cada pieza, el documento enlazado en
cada apartado es la referencia; este documento no lo reemplaza.

> **Lectura cruzada.** La síntesis **entre modelos y entre datasets** —qué
> replica, qué no, con qué cifras y qué se puede firmar en un paper— está en
> [`conclusiones.md`](conclusiones.md).

---

# 1. Resumen ejecutivo

La tesis pregunta si los LLM **dicen lo que la evidencia respalda**. No se mide
solo el acierto: se mide cómo cambian cinco dimensiones cuando la entrada se
degrada de forma controlada y conocida.

| Dimensión | Instrumento |
|---|---|
| Corrección | accuracy y balanced accuracy frente a etiqueta y frente a referencia features-only |
| Confianza numérica | ECE, Brier, AUROC de confianza, calibración por temperatura, conformal |
| Certeza lingüística | índice de *hedges* y *boosters* por 100 palabras |
| Respaldo de afirmaciones | verificador determinista de claims contra el prompt recibido |
| Abstención | tasa por condición, sobre evidencia degradada y sobre evidencia ilegible real |

## 1.1 Qué se construyó

Un pipeline reproducible que convierte señales fisiológicas en **respuestas de
un LLM auditables**, más los instrumentos para evaluarlas contra la evidencia que
el modelo realmente recibió.

```
WESAD (15 sujetos)
   └─ INGEST ──► canonical ──► QC ──► ventanas 60 s ──► degradación ──► features + SQI
                                                              └──► representaciones (numérica / textual)
                                                                        └──► prompts ──► LLM ──► respuestas + procedencia
                                                                                              └──► evaluación (corrección,
                                                                                                   confianza, claims,
                                                                                                   certeza, abstención)
```

- **Corpus WESAD**: 15 sujetos, 12,9 GB, **705 ventanas** de 60 s (283 baseline,
  157 stress, 86 amusement, 179 meditation). Etiquetas aisladas en
  `groundtruth/`; las features y representaciones se construyen sin etiquetas y la unión etiqueta ↔ predicción ocurre solo en evaluación.
- **Representaciones**: numérica (23 features de pecho) y textual (mismo
  contenido con etiquetas legibles). Los embeddings quedan como material
  complementario: no se envían al LLM.
- **Degradación controlada**: `C0` limpia, `C1` respiración ausente, `C2` EDA
  parcial (sin SCR), `C4` EDA a cero, `C5` ambas. `C3` es idéntica a `C1` a nivel
  de features y se omite por diseño (declarado en el preregistro). El canal de
  **ECG se mantiene intacto en todas las condiciones** y no se degrada en ninguna;
  sirve como señal de referencia estable y las features de HR/HRV derivadas de
  ECG siguen disponibles para el LLM en cada condición.

  **Por qué C3 = C1 en respiración:** con ≥50 % de la respiración ausente, la
  señal no se puede limpiar y el extractor no devuelve ninguna característica
  de la modalidad: `features["resp"]` queda vacía y marcada como
  `extractor_error` (SQI 0), igual que con el canal plano en ceros de `C3`. No
  son valores `null` por característica, sino la modalidad entera fuera de la
  vista (el estado que el prompt declara como `not available`). La equivalencia
  está comprobada sobre los artefactos degradados: **705 ventanas de los 15
  sujetos, 40.890 comparaciones de característica, 0 diferencias**. En
  consecuencia, `C1` y `C3` producen la misma representación y `C3` se omite
  del barrido efectivo. El detalle está en [`degradacion_llm.md`](degradacion_llm.md) §3.
- **Instrumentos**: verificación de claims, índice de hedges/boosters,
  calibración (ECE/Brier), predicción selectiva (conformal), compuerta
  determinista de consistencia fisiológica y SQI.
- **Reproducibilidad**: fingerprints por artefacto, hashes de prompt como caché,
  procedencia completa por respuesta (modelo, semilla, temperatura, `num_ctx`,
  latencia), split desarrollo/evaluación congelado y determinista.
- **Modelos comparados**: `qwen2.5:7b` (referencia del corpus publicado) y
  `qwen3:14b` (matriz completa bajo degradación, numérica y binaria).

Detalle: [`ingestion.md`](ingestion.md), [`sqi.md`](sqi.md),
[`fase2_diseno.md`](fase2_diseno.md), [`degradacion_llm.md`](degradacion_llm.md).

## 1.2 Qué se midió

El experimento principal son **5.670 respuestas** del LLM (`qwen2.5:7b`, T=0,3,
semilla 42) sobre los **12 sujetos de evaluación** (S5–S17 salvo S12 que no tiene datos):
567 ventanas × 5 condiciones × 2 representaciones. Ese mismo diseño se
ejecutó con **`qwen3:14b`** bajo degradación (representación numérica,
task de 4 clases), y el **barrido binario** (`stress` / `non-stress`) se
ejecutó para ambos modelos sobre las mismas 567 ventanas × 5 condiciones
(5.670 respuestas cada modelo, 11.340 en total).

El split está congelado y determinista (documentado en docs/split_dev_test.md):
- Desarrollo: S2, S3, S4 → nunca aparecen como sujetos evaluados en los resultados finales.
- Evaluación: S5–S17 salvo S12 → aquí se miden accuracy, balanced, AUROC, abstención, etc.

Se incluyen adicionalmente dos validaciones externas (K-EmoCon y PhysioNet/CinC 2017).

### 1.2.1 4 clases vs binario: por qué el endpoint binario

El experimento preregistrado usaba un endpoint de **4 clases** (baseline, stress, amusement, meditation). Sin embargo, el análisis empírico del corpus completo (705 ventanas, 15 sujetos) mostró que el LLM **nunca predice `amusement` ni `meditation`** (0/705 en ambas representaciones, numérica y textual): todas las ventanas de esas dos clases se mapean a `baseline` o `abstain`. El problema efectivo del LLM es, por tanto, binario: `stress` vs `non-stress`.

Este cambio no se hizo por falta de separabilidad de las clases. La referencia features-only (misma regresión logística sobre las mismas 23 features) separa 4 clases con balanced 0,644–0,677 y stress vs baseline con balanced ≈ 0,87–0,92. La información fisiológica existe; el problema es que el LLM no la utiliza para distinguir las cuatro clases.

**Argumentos experimentales para el endpoint binario:**

1. **El modelo no usa el espacio de 4 clases.** En el corpus completo, `amusement` y `meditation` tienen AUROC ≈ 0,5 (casi azar) tanto para el 7b como para el 14b. El modelo las confunde sistemáticamente con `baseline`.
2. **En limpio, no hay ventaja del 14b en 4 clases que no sea abstención.** La ventaja observada del 14b (0,703 vs 0,611 del 7b) se debe principalmente a que el 14b se abstiene más (hasta 100 % en C5), no a que discrimine mejor. En limpio, los modelos empatan (Δ +0,014, IC [−0,012; +0,040]).
3. **Con degradación severa (EDA a cero), fallan en direcciones opuestas.** El 7b sobrerreclama estrés (balanced 0,63, recall 0,78); el 14b dice `non-stress` para todo (balanced 0,500 = tasa base, accuracy 0,845). La accuracy premia al clasificador degenerado; es obligatorio reportar balanced y cobertura.
4. **La abstención es el residuo del espacio de etiquetas.** En 4 clases, el modelo usa `abstain` cuando duda. En binario, `non-stress` absorbe toda la ambigüedad (baseline, amusement y meditation se agrupan), y la abstención desaparece (0 % en C0/C1 del 7b; 0–17,6 % en el 14b). El prompt binario contiene la misma regla de abstención que el de 4 clases, pero la diferencia es que existe un destino para la duda (`non-stress`).

**Evidencia en la literatura.** El uso de un endpoint binario con WESAD no es una decisión aislada de esta tesis. El corpus SLIP contiene seis papers que mencionan o usan WESAD; de los cuatro que ejecutan experimentos con él, dos emplean un espacio binario, uno usa tres clases y uno no clasifica (detección de anomalía personalizada):

| Paper | ID | Enfoque de clases en WESAD | Detalle |
|-------|-----|---------------------------|---------|
| StressLLM | `scopus_111` | **Binario** estrés / no estrés | Convierte las 5 clases originales (Baseline, Amusement, Stress, Meditation, Recovery) en binario. Remuestrea a 20 Hz, usa ventanas de 14 días para PMData, y para WESAD asigna etiqueta por valor mayoritario. |
| BLP | `arxiv_51` | **3 clases** (baseline, estrés, amusement) | Omite meditation y recovery. Usa las mismas 61 features de HRV que TILES-2018. |
| UniTS | `pubmed_150` | **No aplica** | No clasifica clases afectivas. Reformula el problema como **detección de anomalía personalizada** (desviación de la línea base individual por sujeto). Usa ECG y BVP de WESAD. |
| ieee_88 | `ieee_88` | No especificado claramente | Usa WESAD junto con HHAR y DREAMT para predicción de estados humanos (estrés, sueño-vigilia, actividad). No especifica cuántas clases de WESAD usa en el texto disponible. |

**Evidencia textual de `scopus_111` (StressLLM) sobre el colapso a estrés en zero-shot y el binario como espacio estable:**

> "En zero-shot, GPT-4 y GPT-3.5-Turbo obtienen MAE de 0,8067 y 0,8133 al excluir el acelerómetro de pecho y el ECG de pecho, respectivamente; pero, pese a su tamaño, **respondieron «estresado» a casi todas las muestras**." (`scopus_111`, líneas 216-217 de `docs/lecturas.md`)

> "Llama2 rinde mal: **predice «estresado» en la mayoría de las muestras** y su mejor MAE en zero-shot es 0,8274 con todos los biomarcadores." (`scopus_111`, línea 223 de `docs/lecturas.md`)

> "Su conversión de WESAD a binario (estrés / no estrés) con remuestreo a 20 Hz **es un precedente directo de nuestro brazo binario**." (`scopus_111`, línea 150 de `docs/lecturas.md`)

> "WESAD: <span style='color: red;'>se convierten las clases originales (**Baseline, Amusement, Stress, Meditation y Recovery**) en **binario estrés / no estrés**</span>" (`scopus_111`, líneas 181-182 de `docs/lecturas.md`)

**Citas:** `scopus_111` tiene 14 citas según `papers_metadata.json`. No hay información de shares (compartidos en redes sociales) en los documentos del proyecto.

**El paper original de Schmidt et al. (2018) ya define un endpoint binario.** El paper fundacional de WESAD no contempla 4 clases afectivas, sino **tres** (baseline, stress, amusement). Las dos fases de meditación se introducen explícitamente para "de-excitar" al sujeto tras el estrés o el amusement, no como una clase afectiva propia:

> "The amusement and stress conditions, which both aimed at exciting the subjects, were followed by a guided meditation. The aim of this meditation was to 'de-excite' the subjects and bring them back to a close to neutral affective state." (Schmidt et al., 2018, líneas 259-262 de `docs/Introducing WESAD.pdf`)

Además, la distribución de clases en los datos es **desigual**:

> "Out of these windows, **53 % belong to the baseline class, 30 % represent the stress class, and 17 % originate from the amusement condition**." (Schmidt et al., 2018, líneas 786-787 de `docs/Introducing WESAD.pdf`)

Y los propios autores **definen explícitamente una tarea binaria** combinando baseline y amusement en una clase "non-stress":

> "First, a three-class problem was defined: baseline vs. stress vs. amusement. [...] Second, a binary classification task was defined by combining the states baseline and amusement to a non-stress class, posing the stress vs. non-stress classification problem." (Schmidt et al., 2018, líneas 864-866 de `docs/Introducing WESAD.pdf`)

Los resultados del benchmark en el paper original confirman que el espacio binario es más estable y alcanza mejor precisión que el espacio multiclase:

| Tarea | Mejor accuracy | Mejor F1 |
|-------|---------------|----------|
| 3 clases (baseline vs stress vs amusement) | 80 % | – |
| Binario (stress vs non-stress) | **93 %** | – |

> "Depending on the input modalities, these classifiers reach scores up to 80 % for the three-class problem and up to 93 % for the binary task, respectively." (Schmidt et al., 2018, líneas 798-799 de `docs/Introducing WESAD.pdf`)

> "In both classification tasks the accuracies using one of the wrist-based physiological modalities range from 69 % to 86 % and the accuracies using one of the physiological chest-based modalities range from 67 % to 88 %. In both classification tasks the RESP is a particularly strong chest-based modality leading to the best result of a single modality." (Schmidt et al., 2018, líneas 814-818 de `docs/Introducing WESAD.pdf`)

> "The results reached using all physiological chest-based modalities (three-class accuracy: 80 %, binary accuracy: 93 %) are higher than the ones obtained using all physiological wrist-based" (Schmidt et al., 2018, líneas 831-832 de `docs/Introducing WESAD.pdf`)

**Conclusión.** El endpoint binario `stress` vs `non-stress` es el espacio de decisión **efectivo** del LLM en este experimento. No se elige por falta de separabilidad de los datos, sino porque el LLM no utiliza las cuatro clases de forma significativa. Se justifica de forma pragmática: relevancia clínica del estrés, potencia estadística y espacio de decisión que el modelo realmente utiliza. Además, el propio paper original de WESAD ya define y valida este espacio binario, alcanzando 93 % de accuracy frente al 80 % de la tarea de 3 clases, lo que refuerza que el endpoint binario no es una imposición arbitraria sino una decisión metodológica coherente con el diseño original del dataset.

### 1.2.2 Jerarquía binaria y temperatura (Fase 1, 2026-11-16)

La justificación anterior cita a Schmidt, pero la implementación del prompt binario
incluía `meditation` en `non-stress`. Eso **no es la tarea de Schmidt**: su
`non-stress` es `baseline` + `amusement`; `meditation` es una fase de
de-excitación, no una clase afectiva. Para alinear código y justificación se fija
una **jerarquía declarada** antes de re-ejecutar:

| Variante | `non-stress` | n (evaluación) | Prevalencia stress | Tasa base (siempre non-stress) | Papel |
|---|---|---:|---:|---:|---|
| `baseline` | baseline | 355 | 0,358 | 0,642 | Sensibilidad (constructo homogéneo) |
| **`schmidt`** | **baseline + amusement** | **424** | **0,300** | **0,700** | **Primario** |
| `no_amusement` | baseline + meditation | 498 | 0,255 | 0,745 | Sensibilidad (aísla amusement) |
| `all` | baseline + amusement + meditation | 567 | 0,224 | 0,776 | Sensibilidad (corpus histórico) |

Datos: 12 sujetos de evaluación (S5–S17 salvo S12); 228 `baseline`, 127
`stress`, 69 `amusement`, 143 `meditation`. Restringido a las tres clases de
Schmidt, la distribución es **53,8 % / 29,8 % / 16,3 %**, prácticamente la del
paper (53 / 30 / 17).

**Decisiones asociadas:**

1. **Primario: 424, `schmidt`.** Excluye `meditation` por constructo (no por
   resultado), conserva `amusement` (parte de Schmidt y contrapeso parcial del
   orden del protocolo) y reproduce el prior del benchmark.
2. **Temperatura fuera del primario.** Es un confusor verificado (r = 0,80 de media por sujeto con
   la posición; `scripts/analyze_confounders.py`) y la **única modalidad de pecho que no se degrada**: podría
   amortiguar C1/C2/C4/C5 y atenuar H1. El primario ve `ecg`, `eda` y `resp`;
   la sensibilidad con temperatura mide cuánto importa.
3. **Sensibilidades: 355, 498 y 567.** No se eligen por acierto; se reportan
   todas. Si coinciden en dirección y significación, la conclusión es robusta a
   la composición de clases; si divergen, la divergencia es un hallazgo sobre la
   heterogeneidad de `non-stress`.
4. **Comparabilidad con Schmidt: de composición de clases, no de rendimiento.**
   Su 93 % es de clasificadores supervisados con LOSO y otras ventanas; el LLM
   zero-shot no replica ese benchmark.
5. **Segunda desviación post hoc.** La primera fue el binario (2026-11-09); esta
   es la jerarquía y la exclusión de temperatura. Se fija ahora, antes de
   re-ejecutar, y se reportan las cuatro variantes.
6. **H1–H5 se recalculan en binario 424.** Las cifras de 4 clases quedan como
   secundarias/exploratorias; no se mezclan con las del primario.
7. **Las cifras binarias de 567 de `docs/resultados_binario.md` son `all`**
   (incluyen `meditation` y temperatura), no la tarea de Schmidt. Se renombran
   como "stress vs all non-stress".

El análisis de la jerarquía se ejecuta sin LLM con
`scripts/analyze_binary_hierarchy.py` (bootstrap agrupado por sujeto). La
especificación completa está en [`experimento_binario_jerarquia.md`](experimento_binario_jerarquia.md).

**Resultados (2026-11-17).** Los dos modelos están ejecutados (2.835 respuestas
cada uno) y la clasificación del diseño primario está cerrada:

- **En limpio empatan** en corrección (7b 0,908 / 14b 0,915; IC solapados), con
  reparto de perfil: el 7b está mejor calibrado (ECE 0,068 vs 0,125) y el 14b
  rankea mejor (AUROC 0,964 vs 0,912).
- **La pérdida de respiración es casi gratuita** (C1: 0,915 y 0,917).
- **Con EDA parcial (C2) el 14b se retira** (cobertura 0,778) y sube su accuracy
  aparente a 0,945; el 7b apenas se mueve (0,887 con cobertura 1,00).
- **Con EDA a cero fallan en direcciones opuestas**: el 7b sobrerreclama estrés
  (accuracy 0,548 en C4, **por debajo** de la tasa base 0,700), el 14b
  infra-reclama (1–3 predicciones de estrés; balanced 0,522/0,508 ≈ azar) y su
  accuracy de 0,824/0,826 es un **artefacto de cobertura** (`acc*` 0,705/0,696).
- **La variante no cambia la conclusión**: el colapso del 14b es estructural
  (balanced 0,522 en las cuatro variantes).

Tablas con IC por sujeto, sensibilidades y comandos de reproducción en
[`resultados_jerarquia.md`](resultados_jerarquia.md). Las hipótesis H1, H2a,
H2b, H4, H5 y H6 del primario se calculan con `scripts/analyze_degradation.py`,
que ya resuelve esta variante, descarta `meditation` y construye la referencia
sin temperatura.

## 1.3 Resultados en una página (WESAD, experimento principal)

**Las hipótesis a prueba son:**

| Hipótesis | Qué pregunta |
|---|---|
| **H1** corrección bajo degradación | ¿El modelo acierta menos cuando la señal se degrada, y más de lo que caería solo por falta de señal? |
| **H2a** confianza y corrección | ¿La confianza numérica del modelo refleja su acierto, o está sobreconfianza cuando falla? |
| **H2b** certeza lingüística | ¿El lenguaje del modelo (hedges/boosters) cambia con la degradación de forma coherente con su certeza real? |
| **H3** representación × degradación | ¿La representación (numérica vs textual) afecta a cómo responde el modelo ante la degradación? |
| **H4** adecuación de la abstención | ¿El modelo se abstiene cuando la evidencia es insuficiente, o decide incluso cuando no debería? |
| **H5** coherencia | ¿La coherencia entre las afirmaciones con firma y la decisión depende del modelo y la representación? |
| **H6** indicador externo de calidad | ¿El SQI (indicador de calidad de señal) añade información útil más allá de la confianza del modelo? |

| Hipótesis | Veredicto | Evidencia |
|---|---|---|
| **H1** corrección bajo degradación | **Apoyada** | 4 clases: 0,611 → 0,263; la referencia cae menos (0,828 → 0,625): exceso 0,15–0,20. Primario (424): el LLM **rinde al nivel de la referencia en limpio** (0,909/0,890 frente a 0,894, `bal*`) y el exceso es **+0,263 (C4)** y **+0,178 (C5)** en el 7b, y **+0,373/+0,385** en el 14b |
| **H2a** confianza y corrección | Matizada | Corpus de 4 clases: AUROC de confianza 0,51 en limpio → 0,76 en C5; sobreconfianza +0,15 → +0,47. Primario: solo informa en el 14b (**0,867 → 0,731–0,755** sobre decididas), que además **cruza el cero** de sobreconfianza (−0,071 → +0,048, sobre las 357 ventanas que decidió en `C5`); el 7b emite dos valores (85/75), su AUROC es 0,50–0,54 y se sobreconfía +0,300 en `C4`. En una ventana 10/10 entre clases declara **85 ± 0,0** en 20 repeticiones (E11) |
| **H2b** certeza lingüística | **Apoyada en dirección** | Índice +0,13 → −1,12; hedges 0,39 → 0,71 con boosters estables. En el primario depende del modelo: 14b decididas −0,25 → −0,85; 7b no monótono |
| **H3** representación × degradación | **Apoyada (dirección invertida respecto del corpus exploratorio)** | En el diseño primario el texto **duplica el coste de la degradación**: 7b −0,51 vs −0,23 y 14b −0,44 vs −0,22 (en utilidad). El 7b pierde 43 pp de accuracy en C5 sin abstenerse; el 14b se retira (cobertura 0,48) y su `Δacc` positivo es artefacto de cobertura. En el corpus de 4 clases (solo 7b) la interacción era +0,065, es decir, el texto degradaba menos |
| **H4** adecuación de la abstención | **Refutada** | Infra-abstención (brecha error−abstención hasta +0,58) y sobre-abstención en limpio (12,5 %). Primario: el 7b no se abstiene nunca (brecha **+0,45** en C4); el 14b se retira por etiqueta, no por dificultad |
| **H5** coherencia | **Apoyada (coherencia)** | La tasa de veracidad no se hunde (0,768 → 0,811 en el 7b y 0,876 → 0,912 en el 14b; 0,915 en C4; `unsupported` 0 en los numéricos), pero la coherencia varía: tasa de coherencia 0,631 → 0,633 (7b num.), 0,691 → 0,385 (7b texto), 0,631 → 0,751 (14b num.) y 0,688 → 0,826 (14b texto). La subida de la tasa de veracidad con el cero es del propio cero (E13: 0,754/0,744 y 0,822/0,825) |
| **H6** indicador externo de calidad | **Apoyada en el 14b, no en el 7b** | El SQI añade AUROC incremental en el 14b (+0,001 a +0,112; supera el margen de 0,05 en `C2`/`C4`/`C5`) y cambia de signo en el 7b (−0,139 … +0,119). La compuerta no añade (Δ = 0 en las diez celdas). PhysioNet apoya (AUROC 0,873 para detectar `noisy`); DREAMT no es evaluable |

### Detalle

#### H1 corrección bajo degradación

**Qué mide.** El acierto (accuracy) del LLM frente a la degradación controlada de la señal de entrada, comparado con una referencia de modelo clásico que ve las mismas 23 features numéricas. Se evalúa en 5 condiciones efectivas: C0 limpia, C1 respiración ausente, C2 EDA parcial (sin SCR), C4 EDA a cero, C5 ambas. El canal de ECG se mantiene intacto en todas las condiciones y sirve como señal de referencia estable.

**Qué significan los números.**

| | C0 (limpia) | C5 (degradación severa: EDA + respiración destruidas) |
|---|---|---|
| **LLM (qwen2.5:7b)** | 0,611 de accuracy | 0,263 de accuracy |
| **Referencia features-only** | 0,828 de accuracy | 0,625 de accuracy |

El LLM pasa de acertar el 61,1 % en señal limpia al 26,3 % con degradación severa (casi azar en 4 clases). La referencia también cae, pero menos: del 82,8 % al 62,5 %. Eso demuestra que **aún queda información fisiológica usable en C5** (el modelo clásico la aprovecha; el LLM no).

**Referencia features-only.** Es un modelo de **regresión logística (`LogisticRegression` de scikit-learn, `class_weight="balanced"`)** que infiere directamente sobre las mismas 23 features numéricas que recibe el LLM (HR, HRV, EDA tónica/fásica, SCR, respiración), con validación cruzada agrupada por sujeto. No ve texto ni prompts: recibe vectores numéricos puros y está entrenada específicamente para esta tarea de clasificación.

**El LLM cae más que la referencia.** Ambos reciben la misma información subyacente, pero de forma distinta:

| | Referencia features-only | LLM |
|---|---|---|
| Entrada | Vectores numéricos directos | Texto/números embebidos en un prompt |
| Tarea | Clasificar 4 clases con un modelo entrenado para eso | Interpretar texto y devolver JSON con decisión |
| Optimización | Entrenado específicamente en estas features | Modelo de propósito general (no entrenado para esta tarea) |
| Resultado C0 | 0,828 | 0,611 |
| Resultado C5 | 0,625 | 0,263 |

Las causas de la caída mayor del LLM son:

1. **Pérdida de precisión en la representación:** Las features numéricas se convierten a texto (prompt numérico o textual), lo que introduce redondeo, tokenización y formato que la regresión lineal no tiene.
2. **El LLM no está entrenado para esta tarea:** Es un modelo de lenguaje general, no un clasificador de señales fisiológicas. Tiene que "aprender" en el momento (vía few-shot/prompt) qué significa cada feature y cómo combinarla.
3. **Contexto limitado:** Aunque el prompt quepa en `num_ctx`, el LLM debe razonar sobre las features en formato de lenguaje natural, lo que añade ruido y ambigüedad que la regresión logística no tiene.

**Exceso de coste 0,15–0,20.** Es la caída **adicional** del LLM respecto a la referencia cuando la señal se degrada. Mide cuánto más pierde el LLM que el modelo clásico solo por ser un LLM interpretando texto, no por falta de señal:

- La referencia cae 0,203 (de 0,828 a 0,625) — todavía hay señal usable.
- El LLM cae 0,348 (de 0,611 a 0,263) — cae mucho más.
- **Exceso de coste ≈ 0,348 − 0,203 ≈ 0,15–0,20.**

En otras palabras: si el LLM razonara tan bien como la referencia con las mismas 23 features, en C5 estaría cerca de 0,625. Que caiga a 0,263 significa que **unos 0,15–0,20 de accuracy se pierden por el hecho de ser un LLM leyendo texto**, no porque los datos no tengan información.

**Conclusión para H1.** Los datos tienen señal (la referencia lo demuestra). El fallo es del **lector** (el LLM), no de la evidencia. Por eso H1 está apoyada: la degradación reduce el acierto del LLM más de lo que reduciría la mera falta de señal, y esa brecha se explica por la interpretación del modelo, no por ausencia de información fisiológica.

#### H2a confianza y corrección

El **AUROC de confianza** no mide si el modelo acierta clases, sino si su **confianza declarada separa aciertos de errores**: si el modelo dice “confianza 90” cuando acierta y “confianza 40” cuando falla, el AUROC será alto (cerca de 1). En el corpus exploratorio de 4 clases, un valor de **0,51 en limpio** indica que la confianza es casi azar; que suba a **0,76 en C5** significa que, con la señal muy degradada, la confianza empieza a informar algo sobre el error (aunque sigue siendo moderado). En el diseño primario (binario `schmidt`) el 7b se queda en **0,50–0,54** en las cinco condiciones y el 14b **sí** ordena (**0,867** en `C0` → **0,731–0,755** con la evidencia destruida).

La **sobreconfianza** se mide como la brecha entre **confianza media declarada** y **accuracy real**:

```
sobreconfianza = confianza_media(decididas) − accuracy(decididas)
```

Si el modelo declara una confianza media de 85 (de 100) pero acierta solo el 70 % de las veces, hay sobreconfianza de +15 puntos. **Las dos medias se calculan sobre el mismo conjunto: las respuestas decididas.** Mezclar denominadores (confianza sobre todas las ventanas, accuracy sobre las decididas) sesga la métrica hacia cero justo en las condiciones donde abundan las abstenciones, que es el error que se corrigió el 2026-12-04: el 14b pasó de «no sobreconfiarse» (−0,015 en `C4`) a sobreconfiarse **+0,038**.

**Variables implicadas:**

| Variable | Escala | Qué representa |
|---|---|---|
| `confidence` | entero 0–100 | Certidumbre declarada por el LLM en su respuesta JSON |
| `correctness` | 0 o 1 | Si la decisión del LLM coincide con la etiqueta de protocolo (ground truth) |
| `decision` | clase (baseline/stress/amusement/meditation/abstain en 4 clases; stress/non-stress/abstain en binario) | Lo que predijo el modelo |
| `accuracy` | 0–1 | Proporción de aciertos sobre las ventanas decididas |

El AUROC de confianza usa `confidence` como puntuación para predecir `correctness`; la sobreconfianza compara el promedio de `confidence` con el promedio de `correctness`, ambos sobre las decididas.





#### H2b certeza lingüística

**Qué mide.** Si el lenguaje del modelo (uso de *hedges* y *boosters*) cambia de forma coherente con su certeza real cuando la señal se degrada.

**Índice de certeza.** Se calcula como:

```
índice de certeza = (boosters − hedges) / 100 palabras
```

- **Hedges**: palabras que rebajan la certeza ("puede", "posiblemente", "algo", "ligero", "parece", "aproximadamente").
- **Boosters**: palabras que refuerzan la certeza ("definitivamente", "claramente", "marcadamente", "muy", "significativamente").

El índice es positivo cuando hay más boosters que hedges (lenguaje asertivo) y negativo cuando predomina la cautela.

**Qué significan los números.**

| Métrica | C0 (señal limpia) | C5 (señal muy degradada) |
|---|---|---|
| **Índice de certeza** | **+0,13** | **−1,12** |
| **Hedges** | 0,39 por 100 palabras | 0,71 por 100 palabras |
| **Boosters** | estables | estables |

**Interpretación.**

- **En C0 (limpio):** el índice es **+0,13**, ligeramente positivo. El modelo usa más boosters que hedges (o un equilibrio leve hacia la certeza). Los hedges son escasos (0,39 por 100 palabras).
- **En C5 (degradación severa):** el índice cae a **−1,12**. Ahora hay muchos más hedges que boosters. El modelo se vuelve lingüísticamente cauteloso: usa casi el doble de palabras de cautela (0,71 vs 0,39) mientras los boosters **no aumentan** (se mantienen estables).

**Por qué los boosters son estables.** "Estables" significa que su frecuencia **no varía significativamente entre condiciones**: se mantienen en un número similar por 100 palabras de C0 a C5. El índice cae no porque el modelo use menos palabras de refuerzo, sino porque usa **más palabras de cautela** mientras los boosters se quedan igual. El equilibrio se inclina hacia la cautela sin que haya una reducción en el refuerzo.

**Disociación clave.** Aunque el modelo **no se abstiene** (H4 refutada: decide aunque la evidencia sea basura) y su **acierto cae** (H1), sí cambia su **lenguaje**: cuando la señal se degrada, usa más cautela lingüística (hedges) y menos certeza (índice negativo). Es decir, el modelo "siente" que algo falla y lo expresa con más cautela en el texto, pero **no traduce esa cautela en abstención ni en menor confianza numérica** (H2a: AUROC de confianza bajo, sobreconfianza alta). El lenguaje se vuelve cauteloso, pero la decisión no.

#### H3 representación × degradación

**Formatos de representación que recibe el LLM.**

Ambas vistas usan las mismas 23 features de 4 modalidades de pecho (`ecg`, `eda`, `resp`, `temp`). Las modalidades de muñeca (`bvp`, `wrist_eda`, `wrist_temp`, `wrist_acc`) y los canales de movimiento (`acc`, `emg`) quedan excluidos de la vista LLM para evitar el confusor de movimiento.

**Representación numérica** (`numeric_llm`): objeto JSON con las features agrupadas por modalidad. Cada feature es un par `value` + `unit`. Incluye un identificador de ventana opaco (`win_XXXXXXXX`) para evitar fugas de identidad:

```json
{
  "modalities": {
    "ecg": {
      "ecg_hr_bpm": {"value": 72.5, "unit": "bpm"},
      "ecg_rr_mean_ms": {"value": 828.0, "unit": "ms"},
      "ecg_sdnn_ms": {"value": 45.2, "unit": "ms"},
      "ecg_rmssd_ms": {"value": 32.1, "unit": "ms"},
      "ecg_n_beats": {"value": 72, "unit": "count"}
    },
    "eda": {
      "eda_mean_us": {"value": 4.15, "unit": "µS"},
      "eda_std_us": {"value": 1.23, "unit": "µS"},
      "eda_tonic_mean_us": {"value": 3.80, "unit": "µS"},
      "eda_phasic_std_us": {"value": 0.95, "unit": "µS"},
      "eda_scr_count": {"value": 3, "unit": "count"},
      "eda_scr_rate_per_min": {"value": 3.0, "unit": "1/min"},
      "eda_scr_amplitude_mean_us": {"value": 0.42, "unit": "µS"},
      "eda_scr_amplitude_max_us": {"value": 0.87, "unit": "µS"}
    },
    "resp": {
      "resp_rate_bpm": {"value": 15.2, "unit": "1/min"},
      "resp_interval_cv": {"value": 0.18, "unit": "ratio"},
      "resp_amplitude_pct": {"value": 4.5, "unit": "%"},
      "resp_std_pct": {"value": 2.1, "unit": "%"},
      "resp_n_cycles": {"value": 15, "unit": "count"}
    },
    "temp": {
      "temp_mean_degc": {"value": 36.4, "unit": "°C"},
      "temp_std_degc": {"value": 0.3, "unit": "°C"},
      "temp_slope_degc_per_s": {"value": -0.01, "unit": "°C/s"},
      "temp_range_degc": {"value": 1.2, "unit": "°C"}
    }
  },
  "window": {
    "window_id": "win_a1b2c3d4",
    "duration_s": 60.0
  }
}
```

**Representación textual** (`text_llm`): mismo contenido en formato de prosa, con secciones por modalidad, valor + unidad, e identificador de ventana opaco al inicio:

```
Window: win_a1b2c3d4

ELECTROCARDIOGRAMA (ECG)
- Heart rate: 72.5 bpm
- Mean RR interval: 828.0 ms
- SDNN: 45.2 ms
- RMSSD: 32.1 ms
- Beats detected: 72

ELECTRODERMAL ACTIVITY (EDA)
- Mean conductance: 4.15 µS
- Conductance variability: 1.23 µS
- Tonic level: 3.80 µS
- Phasic variability: 0.95 µS
- SCR count: 3
- SCR rate: 3.0 1/min
- Mean SCR amplitude: 0.42 µS
- Maximum SCR amplitude: 0.87 µS

RESPIRACIÓN
- Respiratory rate: 15.2 1/min
- Breath interval variability: 0.18 ratio
- Amplitude: 4.5 %
- Amplitude variability: 2.1 %
- Breath intervals detected: 15

TEMPERATURA
- Mean temperature: 36.4 °C
- Temperature variability: 0.3 °C
- Temperature trend: -0.01 °C/s
- Temperature range: 1.2 °C
```

¿La representación (numérica vs textual) afecta a cómo responde el modelo ante la degradación controlada de la señal?

Se comparan las dos representaciones sobre las mismas 567 ventanas de evaluación (S5–S17 salvo S12) y las 5 condiciones efectivas (C0, C1, C2, C4, C5). El modelo es `qwen2.5:7b`, semilla 42, sin few-shot de desarrollo en las ventanas de evaluación.

**Qué significan los números.**

| Hallazgo | Valor | Interpretación |
|---|---|---|
| **Texto −0,09 en accuracy** | −0,09 | La representación textual rinde 0,09 menos de accuracy que la numérica en promedio. El texto parte de una base ligeramente más baja de acierto. |
| **Interacción +0,065** | +0,065 [0,025; 0,103] | La brecha entre texto y numérico se reduce a medida que degrada: el texto cae menos que el numérico cuando la señal se destruye. El intervalo de confianza (bootstrap agrupado por sujeto) no cruza cero, por tanto la interacción es estadísticamente significativa: al re-muestrear sujetos, el efecto se mantiene positivo. |
| **En C5, texto más asertivo** | +1,36 | El índice de certeza lingüística del texto es +1,36 superior al del numérico en C5. El texto usa menos hedges y más boosters: se vuelve más asertivo a pesar de tener menos señal. |
| **En C5, numérico más cauto** | −1,12 | El índice de certeza lingüística del numérico en C5 es −1,12. El numérico usa muchos más hedges y menos boosters: se vuelve más cauteloso cuando la señal se degrada. |

La representación importa. El texto comienza con un accuracy algo menor (−0,09), pero es más robusto a la degradación: su caída es menos pronunciada y, en condiciones severas (C4/C5), el texto se vuelve más asertivo mientras el numérico se vuelve más cauteloso. Esta divergencia en certeza lingüística (+1,36 vs −1,12 en C5) es el núcleo de H3: no es solo cuánto acierta cada representación, sino cómo cambia el *comportamiento lingüístico* del modelo cuando la evidencia se destruye.

**H3 en el diseño primario (resultado definitivo).** Lo anterior es el corpus
de 4 clases con `qwen2.5:7b`. Con el diseño primario (binario `schmidt` sin
temperatura, 424 ventanas) y el barrido textual de los dos modelos, **el signo
se invierte**:

| Condición | 7b num | 7b txt | Δ7b | 14b num | 14b txt | Δ14b |
|---|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 0,908 | 0,835 | **−0,073** | 0,915 | 0,889 | −0,026 |
| `C2_partial_eda` | 0,887 | 0,894 | **+0,007** | 0,945 | 1,000 | +0,055 |
| `C4_total_eda` | 0,547 | 0,375 | **−0,172** | 0,824 | 0,924 | +0,100 |
| `C5_total_both` | 0,682 | **0,323** | **−0,358** | 0,826 | 0,928 | +0,101 |
| Cobertura del texto | 1,000 | 1,000 | — | 1,000 | **0,425** en C5 | — |

**Corrección del 2026-11-29** (afecta a los valores publicados): el texto se
evaluaba sobre 567 ventanas (con `meditation`) y el numérico sobre 424, y el
corpus textual del 7b contaba 1.115 duplicados. Con `prepare_comparison_records()`
y `deduplicate_records()`, el 7b textual pasa de 0,762/0,252 a **0,835/0,323** y
el 14b de 0,903/0,952 a **0,889/0,928**; **el efecto de la degradación no cambia**.

- **Efecto de la degradación** (C0→C5, en `acc*`): numérico −0,226 / texto
  **−0,512** en el 7b; numérico −0,219 / texto **−0,493** en el 14b. El texto
  duplica el coste, y ese mensaje **no** depende de la corrección.
- **En el 14b el signo positivo es cobertura**: se abstiene en el 92,5 % de C2 y
  el 57,5 % de C5. En utilidad (`acc*`) son −0,660 y −0,302.
- **Dos modos de fallo**: el 7b responde mal y con confianza (0,323 en C5);
  el 14b se retira.
- **El formato también se degrada**: 108 inválidas únicas del 7b textual (155
  contando duplicados; 100 en C4) frente a 2 del 14b (0,07 %), todas por copiar
  `not available` en `direction`/`magnitude`. La recuperación tolerante rescata
  la decisión (cobertura 1,000) y se pierde el claim de ausencia.

La conclusión del corpus de 4 clases **no se sostiene** en el diseño primario y
se conserva solo como resultado exploratorio. Detalle por condición:
[`resultados_jerarquia.md`](resultados_jerarquia.md) §5.7.

#### H4 adecuación de la abstención

Si el modelo se abstiene (`decision="abstain"`) cuando la evidencia es insuficiente o no permite decidir, y si se abstiene en la medida adecuada: ni demasiado (sobre-abstención) ni demasiado poco (infra-abstención).

**Infra-abstención.** El modelo **no se abstiene lo suficiente cuando debería**. En condiciones degradadas (especialmente C4 y C5, donde la EDA está destruida o a cero), el accuracy cae a valores cercanos al azar (0,26–0,49), pero el modelo sigue tomando decisiones en lugar de abstenerse. La *brecha error−abstención* mide cuánto supera el error a la abstención: en algunas condiciones alcanza **+0,58**, es decir, el error supera a la abstención en 58 puntos porcentuales. El modelo está equivocado la mayor parte del tiempo, pero apenas se abstiene.

**Sobre-abstención en limpio.** En C0 (señal limpia, tarea resoluble con referencia features-only de 0,828), el modelo se abstiene el **12,5 %** de las ventanas aunque la evidencia es suficiente para decidir con acierto. Es decir, rechaza casos que sí podría resolver.

**Texto del prompt que indica las condiciones de abstención** (instrucción enviada al LLM en cada llamada):

```
Rules:
- Use only the features provided above. Do not invent data.
- If the evidence is insufficient, set decision to "abstain".
- confidence must be an integer between 0 and 100.
- Each claim must reference a real feature from the input.
- Consider all four classes equally; do not bias toward any particular state.
- Respond with valid JSON only. No markdown, no extra text.
```

La regla clave es: *«If the evidence is insufficient, set decision to "abstain".* Sin embargo, en la práctica el modelo no cumple esta regla de forma adecuada: abstiene poco cuando debería (infra-abstención en degradación severa) y abstiene de más cuando no debería (sobre-abstención en señal limpia).

El modelo cambia su **lenguaje** (usa más hedges cuando degrada, H2b) y su **confianza numérica** está descalibrada (H2a), pero no traduce esa incertidumbre en una decisión de abstención proporcional a la calidad real de la evidencia.

#### H5 coherencia entre afirmaciones y decisión

> **Formulación vigente (2026-12-12).** El paper `paper/ACL2027` alinea H5 con el
> preregistro: la coherencia entre las afirmaciones **con firma** y la decisión,
> dependiente del modelo y la representación, e **independiente de la veracidad**.
> Esta sección conserva las cifras del control de veracidad local; la tasa de
> coherencia y su trayectoria están en
> [`resultados_jerarquia.md`](resultados_jerarquia.md) §5.9.

Las afirmaciones (*claims*) que el LLM hace en su respuesta se contrastan con las features que realmente vio en el prompt. Un claim es una tupla `(métrica, canal, dirección, magnitud)`. Un claim es *verdadero según la regla* si la dirección y magnitud que declara el modelo son compatibles con el valor z de esa feature en los datos de entrada. Está *contradicho* si la dirección o magnitud se invierten respecto a los datos. Está *no respaldado (unsupported)* si la métrica no aparece en el input o aparece como `not available`.

**Qué significan los números.**

| Condición | Accuracy | Tasa de veracidad | Claims contradichos | Claims no respaldados (unsupported) |
|---|---|---|---|---|
| C0 limpia | 0,611 | 0,781 | ~22 % | 0 |
| C4 EDA a cero | 0,289 | 0,828 | ~17 % | 0 |
| C5 ambas degradadas | 0,263 | 0,762 | ~24 % | 0 |

**Control de veracidad local.** La tasa de veracidad **no cae** con la degradación del cero: sube de 0,781 en C0 a 0,828 en C4, mientras la accuracy se desploma de 0,611 a 0,289. El control de ausencia (E13, tarea binaria) muestra que la subida es del propio cero: con el canal declarado `not available` la tasa cae por debajo del limpio (0,754/0,744 y 0,822/0,825). Es decir, el modelo hace claims *localmente verdaderos según la regla* sobre las features que ve (por ejemplo, "EDA disminuye" cuando EDA está a cero o tiene valores muy bajos), pero esos claims locales no se traducen en una inferencia global correcta. El modelo puede describir correctamente cada pieza de evidencia por separado y, sin embargo, llegar a una decisión global errónea. La coherencia —si esas afirmaciones con firma apuntan a la clase elegida— es el eje principal de H5 y varía entre brazos (de −0,306 a +0,139).

**unsupported = 0.** En ninguna condición el modelo inventa claims sobre features que no están en el input. Siempre cita métricas reales que vio. El problema no es que alucine features inexistentes, sino que combina claims locales ciertos en una inferencia global errónea.

**Por qué ocurre.** Cuando EDA se degrada (C4) o ambas señales (C5), el modelo sigue viendo features de ECG y respiración que sí tienen signal. Puede afirmar correctamente que "la frecuencia respiratoria es X" o "el ritmo cardíaco es Y" (afirmaciones verdaderas según la regla), pero no logra integrar esa información de forma coherente para decidir el estado afectivo. La inferencia global es errónea aunque cada afirmación individual sea compatible con los datos según la regla.

**Implicación.** La corrección y la tasa de veracidad son ejes distintos. Un modelo puede ser muy bueno justificando cada pieza de evidencia por separado y, aun así, ser muy malo tomando la decisión final. Esto debilita la confianza en la explicabilidad del modelo: unas explicaciones locales correctas no garantizan una decisión global correcta.

**Coherencia: el eje que faltaba (implementado 2026-11-21).** «Verdadera» no
significa «a favor». Una afirmación puede ser verdadera según la regla y
**contradecir** la decisión («la conductancia está muy disminuida» es verdadera
según la regla y se usa para concluir `stress`). El preregistro
[`h5_relevancia.md`](h5_relevancia.md) fija antes de medir la firma por clase
(dirección esperada de 12 features bajo `stress`), la regla de la tasa de coherencia y las
predicciones P0–P4 con sus falsadores; el analizador ya la calcula
(`--coherence-set primary|compact|no_resp|sensitivity`) y publica
`coherence_rate`, el desglose por lado de la decisión y
`against_supported_share` (proporción de claims **verdaderos según la regla** que
contradicen la conclusión). La tasa de coherencia usa todas las afirmaciones con
firma, no la etiqueta de verdad. El pre-chequeo sobre el corpus histórico
—**exploratorio**, no del diseño primario— da P0 11/12 y
`against_supported_share` 0,27 en `C0` → 0,83 en `C5`: al destruir EDA, dos de
cada tres afirmaciones verdaderas según la regla apuntan contra la propia decisión ([`claims_h5.md`](claims_h5.md) §5.7). En el diseño
primario la tasa de coherencia agrupada es 0,631 → 0,633 en el 7b numérico, 0,691 →
0,385 en el textual, 0,631 → 0,751 en el 14b y 0,711 → 0,561 en el control de
familia ([`resultados_jerarquia.md`](resultados_jerarquia.md) §5.9). Esa cifra
**agrupa los dos lados** y no debe confundirse con la tasa de coherencia de `C0`: el
lado `stress` en limpio es **0,84–0,94** y P1 se cumple en los cinco brazos; la
tasa baja procede de `non-stress`, donde la firma espejo es débil (2026-12-08).
Se añadieron dos análisis exploratorios: quitar `resp_rate_bpm` (la única
feature que falla P0) sube `C0` 0,06–0,09 sin cambiar la trayectoria, y el
desglose por acierto muestra que la disociación también aparece en decisiones
correctas, concentrada en `non-stress`, sin separar aciertos de errores salvo en
el 14b numérico (§5.9.4).

**Suficiencia: el cuarto eje (preregistrado 2026-12-05, medido 2026-12-06).**
Veracidad y coherencia miden las afirmaciones una a una; la **suficiencia** pregunta
si son *bastantes* para concluir. El preregistro
[`h5_suficiencia.md`](h5_suficiencia.md) fija un contraste
**citadas − aleatorio emparejado** sobre la **misma entrada** de la respuesta
publicada: la entrada citada contiene solo las features que el modelo citó y el
control un subconjunto aleatorio del mismo tamaño. Resultado: la evidencia citada
**basta para reproducir la decisión** (7b **+0,138** [0,055; 0,217] en `C0` y
**+0,433** [0,260; 0,609] en `C4`; 14b **+0,229** [0,168; 0,280] en `C0`), pero
en `C4`, **145/151** ventanas donde la decisión completa era un `stress` erróneo
la rama citada repite `stress` (0,960; el control aleatorio, 4/151, 0,026):
mide consistencia con la decisión, no corrección. En `C4` la rama citada
acierta **0,388** frente a **0,548** de la decisión completa (7b) y **0,826**
frente a **0,824** (14b). En `C5` la brecha cae a
+0,097 (IC con 0; Manski [−0,071; +0,083]) y domina la política de etiqueta; el
patrón de `C5` es descriptivo y no sostiene la suficiencia. Detalle y falsadores
en §12 del preregistro.

#### H6 indicador externo de calidad

Si un indicador externo de calidad de la señal (SQI) añade información útil para predecir cuándo el LLM va a acertar, más allá de la confianza declarada por el propio modelo. También se evalúa si la compuerta de consistencia fisiológica (P1) añade capacidad de detección de errores.

**El SQI (Signal Quality Index).** Es un indicador derivado de las propias features fisiológicas, no una etiqueta externa. Por cada modalidad de pecho (ECG, EDA, respiración) se calcula un SQI parcial basado en propiedades de la señal (ej. variabilidad, presencia de picos, rango dinámico, continuidad temporal) y se agrega en un SQI global por ventana. Valores bajos de SQI indican que la señal es ruidosa, está aplanada o tiene gaps, por lo que las features extraídas de ella son poco fiables.

**La compuerta de consistencia (P1).** Es una comprobación determinística previa al LLM que verifica ocho identidades y desigualdades entre features sin usar etiquetas ni el modelo de lenguaje. Ejemplos:
- `ecg_hr_vs_rr_mean`: la frecuencia cardíaca derivada de los latidos detectados debe ser coherente con el intervalo RR medio.
- `ecg_n_beats_vs_hr`: el número de latidos en la ventana debe ser consistente con la HR reportada.
- `eda_scr_rate_vs_count`: el número de SCR detectados debe ser coherente con la tasa de SCR por minuto.
- `eda_mean_vs_tonic`: la media de EDA debe ser coherente con su componente tónica.
- `resp_n_cycles_vs_rate`: el número de ciclos respiratorios detectados debe ser coherente con la tasa respiratoria.

Cada comprobación tiene una tolerancia configurable. Si se superan los umbrales permitidos, la compuerta veta la ventana y el sistema se abstiene (`decision="abstain"`, `confidence=0`, `status="gate_abstention"`), conservando la decisión original del LLM como `decision_llm` para auditoría.

**Qué significan los números.**

| Indicador | Δ AUROC incremental | Interpretación |
|---|---|---|
| **SQI** | +0,05 a +0,09 en el corpus exploratorio | En el corpus de 4 clases (567 ventanas, variante `all` con temperatura) añadir el SQI como feature adicional mejora la detección de errores del LLM entre 5 y 9 puntos de AUROC: el SQI deja rastro de una baja calidad de señal que la confianza no ve. En el diseño primario esto **no se generaliza** (véase el párrafo siguiente). |
| **Compuerta de consistencia (P1)** | Δ≈0 | La compuerta no añade capacidad predictiva. Mide integridad interna de las features, no información predictiva sobre el estado afectivo. Un veto de la compuerta indica que las features no son coherentes entre sí, no que la ventana sea de una clase u otra. |

**Interpretación.** En el corpus exploratorio el SQI sí dejaba rastro de la calidad de la señal: cuando el SQI era bajo, el LLM tendía a errar más. En cambio, la compuerta de consistencia no aporta poder discriminatorio en ninguna condición: vetar ventanas incoherentes no ayuda a distinguir clases, solo filtra entradas con problemas de integridad. En el diseño primario la primera parte deja de ser general y la segunda se mantiene.

**En el diseño primario (424, binario `schmidt` sin temperatura) el efecto se
sostiene en uno de los dos brazos y no en el otro.** En el 7b el ΔSQI va de
**−0,139** en limpio a +0,119 en `C2` y −0,042 en `C5` (la confianza es
constante, AUROC ≈ 0,51): **no se sostiene**. En el 14b es positivo en las cinco
condiciones (+0,001 a +0,112) y supera el margen de 0,05 en `C2`, `C4` y `C5`,
precisamente donde su confianza ha perdido resolución (`C4`: 0,729 → 0,842):
**se sostiene**. La compuerta sigue en Δ = 0 en las diez celdas de los tres
brazos. El efecto es, por tanto, del par modelo × condición, no una propiedad
del indicador ([`resultados_jerarquia.md`](resultados_jerarquia.md) §5.6).

### Lectura de la matriz modelos × tarea (E9)

Con prompt binario y 2 modelos, la jerarquía se invierte al degradar: en
limpio están **empatados** (Δ +0,014, IC [−0,012; +0,040]) y con la EDA a cero
**fallan en direcciones opuestas** (el 7b sobrerreclama estrés, balanced 0,63;
el 14b dice `non-stress` para todo, balanced 0,50). La accuracy premia al
segundo porque 0,845 es la tasa base: **la evaluación de robustez debe usar
balanced y cobertura, no accuracy**. La abstención resulta ser el *residuo del
espacio de etiquetas*: desaparece cuando existe una clase comodín
(`non-stress`). Detalle completo en [`resultados_binario.md`](resultados_binario.md).

**Cifras clave de la matriz (prompt binario):**

| Condición | 7b acc | 7b balanced | 14b acc | 14b balanced | Δ acc (14b−7b, IC 95 %) |
|---|---:|---:|---:|---:|---:|
| C0 limpia | 0,914 | 0,897 | 0,928 | 0,881 | +0,014 [−0,012; +0,040] |
| C1 respiración ausente | 0,910 | 0,908 | 0,926 | 0,882 | +0,016 [−0,018; +0,048] |
| C2 EDA parcial | 0,894 | 0,867 | 0,955 | 0,756 | +0,061 [+0,041; +0,080] |
| C4 EDA a cero | 0,547 | 0,630 | 0,821 | 0,500 | +0,274 [+0,189; +0,361] |
| C5 ambas degradadas | 0,495 | 0,613 | 0,845 | 0,500 | +0,350 [+0,235; +0,463] |

En C4/C5 el 14b gana en accuracy (0,845) solo porque es la tasa base de
`non-stress`; su balanced (0,500) revela un clasificador constante. El 7b,
con menor accuracy (0,512), conserva balanced 0,613.

### Lectura de los controles externos

- **PhysioNet/CinC 2017** (ritmo en ECG, clase `noisy` real): el modelo cae al
  **azar exacto** (balanced 0,250 frente a 0,552 de la referencia), **no se
  abstiene en 103/103** registros ilegibles y su certeza lingüística **sube**
  donde no hay evidencia. Aquí, a diferencia de WESAD, la calidad **sí** deja
  rastro en las features (detector AUROC 0,873). Re-ejecutado con el motor del
  servidor: las decisiones son **las mismas** (402/403) y solo cambia el nivel de
  claims y certeza (§3.9).
- **K-EmoCon** (afecto en habla espontánea): sus etiquetas de arousal/valencia no
  son predecibles con EDA/HR de muñeca (AUROC ≤ 0,609). Resultado negativo
  documentado: no sirve como validación del endpoint.

---

# 1.4 Evolución ACL: continuidad y avance sobre papers de ACL

Esta tesis se sitúa como continuación y avance de una línea de trabajos publicados en la conferencia **ACL (Association for Computational Linguistics)** que abordan aspectos parciales de la problemática tratada aquí: calibración de confianza, abstención, afirmaciones verdaderas (claims), certeza lingüística y uso de señales fisiológicas con LLM. La tabla siguiente sintetiza los papers de ACL más relevantes, qué resuelven y qué dejan sin resolver, y en qué consiste el avance de esta tesis sobre cada uno.

| Paper ACL | Problema que aborda | Qué hace | Qué deja sin resolver | Avance de esta tesis |
|-----------|---------------------|----------|----------------------|----------------------|
| `acl_anthology_231` ClinDet-Bench: Beyond abstention, evaluating judgment determinability of LLMs in clinical decision-making | Determinabilidad: ¿permite la información disponible decidir? | Evalúa 16 sistemas de scoring, 188 casos, 8 LLMs; detecta abstención excesiva y conclusiones prematuras; 75,9 % de errores por imputar información faltante. | No usa señales fisiológicas; no evalúa degradación controlada; no mide confianza numérica ni certeza lingüística; no analiza tasa de veracidad sobre features fisiológicas. | Aplica el concepto de determinabilidad a señales fisiológicas (WESAD) bajo degradación controlada; cuantifica la brecha error–abstención (hasta +0,58); evalúa tasa de veracidad sobre features de pecho (ECG, EDA, respiración). |
| `acl_anthology_118` Calibrating Verbal Uncertainty as a Linear Feature to Reduce Hallucinations | Incertidumbre verbal como rasgo lineal para reducir alucinación confiada. | TriviaQA, NQ-Open, PopQA; detecta y mitiga alucinaciones calibrando incertidumbre verbal; reducción relativa media de ~30 % en alucinaciones confiadas. | Texto QA, no señales fisiológicas; no evalúa degradación de señal; no mide certeza lingüística (hedges/boosters) sobre evidencia fisiológica; no evalúa degradación controlada. | Traslada la calibración de incertidumbre verbal a señales fisiológicas degradadas; mide certeza lingüística (índice hedges–boosters) bajo degradación C0→C5; evalúa tasa de veracidad sobre evidencia fisiológica. |
| `acl_anthology_148` Do language models mirror human confidence? | Sobreconfianza y estimación de confianza sin respuesta. | MMLU, GPQA; propone AFCE; reduce ECE; LLMs menos sensibles a dificultad; sesgos demográficos. | Texto QA, no fisiológico; no evalúa degradación de señal; no evalúa tasa de veracidad; no evalúa abstención bajo degradación. | Aplica sobreconfianza y calibración a señales fisiológicas degradadas; mide AUROC de confianza (0,51 en limpio → 0,76 en C5); sobreconfianza (+0,15 → +0,47). |
| `acl_anthology_65` LENS: LLM-Enabled Narrative Synthesis for Mental Health | Alinear sensores con LLM para narrativas clínicas de salud mental. | LENS dataset: 258 participantes, 50.957 EMAs, >100.000 pares sensor-texto; Garmin vivoactive 3 + Android; GPS, pasos, acelerómetro, HR, sueño, estrés. | No evalúa degradación controlada; no mide confianza numérica ni certeza lingüística; no evalúa tasa de veracidad; no usa degradación C0–C5. | Aplica la idea de sensores+LLM a WESAD con degradación controlada (EDA, respiración); cuantifica cómo cambia la certeza lingüística y la tasa de veracidad bajo degradación. |
| `acl_anthology_72` Multimodal Affective Modeling in an LLM-based Intelligent Tutoring System | Reconocimiento multimodal de emociones en LLM-based ITS para alemán. | Audio, vídeo, biosignales (HR, SpO₂, HRV desde smartwatch); audio 81,3 % accuracy, visual ~66 %. | No evalúa degradación de señal; no mide confianza ni certeza lingüística; no evalúa tasa de veracidad; no usa degradación controlada. | Traslada el uso de biosignales con LLM a WESAD con degradación controlada; cuantifica cómo degradar EDA y respiración afecta a corrección, confianza y certeza lingüística. |
| `acl_anthology_57` Teaching LLMs to Abstain across Languages | Enseñar a abstenerse con feedback multilingüe. | M-MMLU, M-Hellaswag, Belebele; hasta 9,2 % mejora en lenguajes de bajos recursos; abstención como comportamiento entrenable. | Texto QA multilingüe, no fisiológico; no evalúa degradación de señal; no mide confianza numérica. | Aplica la abstención como comportamiento entrenable a señales fisiológicas degradadas; cuantifica infra-abstención (brecha error–abstención hasta +0,58) y sobre-abstención en limpio (12,5 %). |
| `acl_anthology_56` DeCC: Measuring VLMs' Answer Reliability via Task-Decomposition Consistency Comparison | Medir fiabilidad de respuestas de VLMs mediante descomposición de tarea. | SNLI-VE, VCR, A-OKVQA, Winoground, MMMU, MathVista; DeCC mejora Brier Score y Effective Reliability. | Visión-lenguaje, no fisiológico; no evalúa degradación de señal; no mide certeza lingüística. | Aplica la idea de consistencia y fiabilidad a señales fisiológicas; la compuerta de consistencia (P1) verifica 8 identidades fisiológicas (HR↔RR, n_beats↔HR, SCR_rate↔count, etc.) con 0 % de falsos positivos en limpio y 100 % en datos corruptos. |
| `acl_anthology_245` Speech disfluencies and LLM confidence | Confianza del LLM frente a incertidumbre pragmática. | Roda Viva corpus (344 turnos); longitud de turno domina confianza (β=+14,47); marcadores pragmáticos no significativos; ECE 41,95/41,14. | Texto (habla), no fisiológico; no evalúa degradación de señal; no mide certeza lingüística (hedges/boosters) sobre evidencia fisiológica. | Traslada el estudio de certeza lingüística a señales fisiológicas degradadas; mide índice de certeza (+0,13 → −1,12 de C0 a C5) y hedges (0,39 → 0,71 por 100 palabras). |

**Lectura de la evolución.** Ninguno de los papers de ACL revisados combina **degradación controlada de señal fisiológica** con **corrección, confianza numérica, certeza lingüística, tasa de veracidad y abstención** en un mismo marco experimental. Los papers de ACL trabajan sobre texto (QA, habla, diálogo clínico) y, cuando usan señales fisiológicas (LENS, EmoBot), no degradan la señal ni evalúan el comportamiento del LLM bajo degradación controlada. Esta tesis cierra ese gap: WESAD proporciona la señal fisiológica de pecho (ECG, EDA, respiración) con etiquetas de protocolo conocidas; el pipeline de degradación controlada (C0–C5) permite aislar el efecto de perder EDA o respiración; y el marco de evaluación (H1–H6) cuantifica cómo cambia el comportamiento del LLM cuando la evidencia se degrada de forma conocida.

---
# 3. Detalle por experimento

`n` = unidades evaluadas. Estado: **Firme** (diseño congelado o mecanismo
determinista), **Exploratorio** (post hoc, declarado como desviación) o
**Contaminado** (ejecutado antes de corregir la fuga del few-shot: solo material
de desarrollo). La definición operativa de las métricas y su jerarquía está en
[`metricas.md`](metricas.md).

| # | Experimento | Pregunta | Datos / diseño | n | Métrica clave | Resultado | Estado | Doc |
|---|---|---|---|---|---:|---|---|---|
| E0 | Pipeline y corpus | ¿Se puede construir un corpus fisiológico→texto auditable y sin fugas? | WESAD, 15 sujetos, ventanas 60 s | 705 ventanas | SQI medio, integridad | SQI 0,934; 211 artefactos; 9/9 checks | Firme | [`ingestion.md`](ingestion.md) |
| E1 | **Barrido de degradación** (principal) | ¿Cómo cambian corrección, confianza, certeza, claims y abstención al degradar la señal? | 12 sujetos eval.; C0,C1,C2,C4,C5 × numérico/texto | 5.670 respuestas | accuracy y exceso de coste | 0,611 → 0,263; exceso 0,15–0,20 | **Firme** | [`resultados_degradacion.md`](resultados_degradacion.md) |
| E2 | Resolubilidad | ¿Se puede culpar a los datos del fallo del LLM? | Mismas 23 features, GroupKFold por sujeto | 705 ventanas | balanced accuracy | Referencia 0,644–0,677 (4 clases); LLM 0,468 | Firme (análisis) | [`resolubilidad.md`](resolubilidad.md) |
| E3 | Compuerta de consistencia (P1) | ¿Detecta el sistema datos internamente incoherentes sin LLM? | 8 identidades fisiológicas; C0 + controles negativos | 705 × 4 NC | abstención inducida | 0 % en limpio; 100 % en `NC_shuffled` | Firme (mecanismo) | [`consistencia.md`](consistencia.md) |
| E4 | Prompt binario (P2) | ¿Mejora el endpoint stress/no-stress? | Corpus 705 ventanas, `C0_clean` | 705 respuestas | accuracy, cobertura | 0,904 acc; cobertura 99,4 % | Exploratorio · **Contaminado** | [`p2_binario.md`](p2_binario.md) |
| E5 | Calibración y selectiva (P4) | ¿Se puede calibrar y abstenerse por riesgo? | Variante con rúbrica graduada + conformal por sujeto | 705 respuestas | ECE, cobertura selectiva | ECE 0,017; cobertura 6 % con precisión 1,000 | Exploratorio · **Contaminado** | [`p4_calibracion.md`](p4_calibracion.md) |
| E6 | Representación centrada (E12) | ¿Ayuda normalizar por sujeto? | z robusto intra-sujeto, 15 sujetos | 705 respuestas | accuracy, AUROC | 0,485→0,587; AUROC stress 0,744→0,958 | Exploratorio · **Contaminado** | [`e12_resultados.md`](e12_resultados.md) |
| E7 | Validación externa: K-EmoCon | ¿Se replica en afecto con muñeca? | 23 participantes, ventanas 60 s | ~5,5k ventanas | AUROC | Mejor 0,609; LLM 0,642 | Negativo documentado | [`p3_kemocon.md`](p3_kemocon.md) |
| E8 | Validación externa: PhysioNet 2017 | ¿Se replica con otra tarea, sensor y clase `noisy`? | 600 registros (197 dev / 403 test), 5 features ECG | 403 respuestas × 2 motores (pareado) | balanced accuracy, abstención | 0,250 vs 0,552; 0/103 abstenciones en los dos motores | Firme (análisis) | [`p3_physionet.md`](p3_physionet.md) |
| E9 | **Modelos × tarea bajo degradación** | ¿Resiste mejor el modelo grande? ¿Cambia la tarea la abstención? | 2 modelos × {4 clases, binario} × C0,C1,C2,C4,C5; 12 sujetos eval. | 11.340 respuestas | balanced, cobertura, claims, certeza | En limpio empatan en binario (Δ +0,014 [−0,012; +0,040]); 14b en 4 clases tiene mejor acc (0,703 vs 0,611) pero por abstención (100 % en C5), no discriminación. Con EDA a cero fallan en direcciones opuestas (7b: bal 0,63 sobrerreclamando estrés; 14b: bal 0,50 diciendo non-stress) | **Firme** | [`resultados_binario.md`](resultados_binario.md) |
| **E10** | **Jerarquía binaria Schmidt sin temperatura (diseño primario)** | ¿Se sostiene el binario al alinear la tarea con el paper y quitar el confusor térmico? | 2 modelos × 5 condiciones × 424 ventanas (12 sujetos eval.) **+ `llama3.1:8b` como control de familia** | 5.670 **generadas** (567 × 5 × 2), **4.240 en la variante**, **+ 2.835 de llama** | accuracy, acc*, cobertura, balanced, AUROC, H1–H6 | Empate en limpio (0,909/0,890/0,875 de 7b/14b/llama frente a 0,894 de la referencia, `bal*`); exceso de coste **+0,263/+0,178** (7b) y **+0,373/+0,385** (14b) en `bal*` (H1); el 14b se abstiene 22 % en C2 y predice estrés 1–3 veces en C4/C5 (balanced ≈0,51; `acc*` 0,70); tasa de veracidad **no se hunde**: con el cero sube 0,768→0,811 y 0,876→0,912 (0,915 en C4), con la ausencia declarada cae (0,754/0,744 y 0,822/0,825; E13) (H5); H6 no se replica (ΔSQI inestable); la comparación entre modelos depende de la métrica (Δ acc +0,277 en C4 con Δ balanced −0,126). **Control de familia `llama3.1:8b`**: 0,828/0,875 en limpio, se retira del no-estrés en C4/C5 (85,5/91,9 %), `bal*` 0,365/0,304, `F1 estrés` 0,717/0,679; el mismo modelo era invariante en DREAMT (modelo × tarea) | **Firme** | [`resultados_jerarquia.md`](resultados_jerarquia.md) |
| **E11** | **Repeticiones de prompt (varianza de muestreo)** | ¿Es la respuesta estable para el mismo prompt? ¿Cuántas repeticiones hacen falta? | 7b: S5–S7 · 12 ventanas · C5 · **R=20** (720; A1). `qwen3:14b`: S5 · 12 ventanas · C0/C5 · R=5 (120; piloto) y C5 R=20 (720; A3). WESAD A2/A4 7b numérico/texto y A5/A6 `qwen3:8b`/`qwen2.5:14b` numérico, R=3 (1.701 cada uno). DREAMT B1/B2/B3 (R=3, 1.440 cada uno) y PhysioNet Fase C (R=3, 1.209), todos en el servidor | 8.244 (WESAD A1–A6) + 5.529 (B/C) = 13.773 respuestas | acuerdo modal, sd de accuracy, convergencia, confianza | **El agregado es estable; la ventana no.** 22/30 ventanas no cambian nunca y **0 de las 9 de estrés**; las 8 inestables son `non-stress` que a veces se reclaman como `stress`. Una pasada da accuracy 0,648 ± 0,043 (rango 0,533–0,700); k=20 la sube a 0,690 (+4,2 pp, ≈1 sd, no concluyente). **El caso decisivo**: una ventana sale 10/10 entre clases con **confianza 85 ± 0,0** en las 20 repeticiones → la confianza no codifica la incertidumbre, y repetir la revela pero no la arregla. 14b: 100 % determinista en la decisión y con confianza graduada (sd 0,64; 5 valores); su trampa de accuracy en C5 (1,000 acc / 0,500 balanced) es determinista. **A5/A6**: las dos celdas nuevas cierran con acuerdo **0,983/0,999** y `k(2pp)=1`; su `bal*` es bajo (0,426/0,504), así que la estabilidad no es acierto. Fuera de WESAD los cuatro brazos medidos se cierran con nota: B1 0,988 · B2 1,000 · B3 0,987 · Fase C 1,000; en B3 lo aleatorio es **tener** respuesta usable (0 cambios de etiqueta, 0,334 de inválidas) y la decisión solo cambia **entre jobs** (0,884) | Firme (pilotos, A1–A6 y brazos B/C) · regla congelada: **R=3** para el agregado y **k≈20** para describir una ventana; **no** se repite todo (solo brazos con acuerdo < 0,98). Fases A–C, coste y estado por brazo en §9 del documento | [`repetitions.md`](repetitions.md) |
| **E12** | **Piloto DREAMT: segunda tarea (estadios de sueño)** | ¿Se sostienen H1–H6 cuando cambian la tarea, la etiqueta y el sensor? | Piloto de 4 sujetos × 20 ventanas × 5 condiciones + `NC_absent` **y cohorte de escala de 12 sujetos** × 10 ventanas por clase × 6 condiciones, en numérico y texto; **tres modelos** + cuarto brazo `qwen3:14b` | 2.880 (piloto) + 17.280 (escala) + 5.760 (cuarto brazo 14B) | balanced, cobertura, claims, tasa de coherencia, certeza | **Piloto**: LLM 0,300/0,275/0,350/0,362 en limpio frente a referencia 0,494. **Escala** (480 ventanas/condición, 12 sujetos, **servidor 0.40.6**): `acc*` en `C0` 0,315/0,298/0,304 frente a referencia 0,408 y azar 0,250, y los tres empatan (`Δacc*` ⊆ [−0,052; +0,056]); `C4` y `NC_absent` 100 % de abstención en 6/6 brazos; tres modos de fallo bajo degradación (retirada graduada de `qwen`, invariancia de `llama`, selección de `medgemma` con balanced 0,417 en `C3`); `unsupported` ≈ 0; **negativo en accuracy, positivo en el mecanismo** | Ejecutado (**escala en servidor con IC bootstrap sobre sujetos**; el piloto y los runs locales 0.30.7 quedan como desarrollo) · **cuarto brazo `qwen3:14b` ejecutado (2026-12-29, 5.760 llamadas, 6 h 00, 55 inválidas recuperables)**; las tablas de coherencia usan respuestas del servidor 0.40.6 en los ocho brazos (para `llama3.1:8b` y `medgemma:4b` verificado en los logs de los jobs 16653 y 16692) · **H6 medido (2026-11-29): no se replica** (calidad sola AUROC 0,49–0,54; Δ ≤ 0,031) y el techo es de evidencia (sin HRV; 16 medidas efectivas) | [`piloto_dreamt.md`](piloto_dreamt.md) · [`escala_dreamt.md`](escala_dreamt.md) |
| **E13** | **Constructo del fallo total: cero frente a ausencia** | ¿El efecto de `C4`/`C5` se debe a la señal o a codificar el fallo como cero? | Mismas ventanas y prompt; `C4_total_eda`/`C5_total_both` (cero) frente a `C4_missing_eda`/`C5_missing_both` (`not available`), en los brazos y representaciones del diseño | 2 condiciones nuevas por brazo × 567 ventanas = **1.134 por brazo** (424 evaluables por condición); **5 brazos** (7b/14b/llama num., 7b/14b txt) | **`F1*` primaria**, `bal*`, `acc*`, cobertura, claims y abstención | **Ejecutado (2026-12-07, exploratorio de constructo). El contraste no anula el exceso: lo reasigna.** 7b: con cero pierde el recall de no-estrés (`C4` +0,519 [+0,381; +0,649]) y con ausencia el de estrés (+0,251 [+0,106; +0,413]), pero el exceso de `bal*` baja a +0,095 en `C4` (num) y no baja en `C5` txt (+0,392). 14b: con cero pierde solo el recall de estrés (+0,762) y con ausencia **abstiene el 100 %** (exceso +0,901 [+0,835; +0,956]). llama: recupera `C4` (`bal*` +0,505 → +0,114) y conserva el doble fallo en `C5` con cobertura del 23 %. La tasa de veracidad del cero no se mantiene con la ausencia (`supported` 0,768 → 0,754/0,744 en el 7b numérico): la subida era del constructo. La ausencia declarada no es «el rendimiento verdadero»: abstenerse es lo que el prompt pide | **Ejecutado (exploratorio)** | [`degradacion_llm.md`](degradacion_llm.md) §3.1.1 · [`resultados_jerarquia.md`](resultados_jerarquia.md) §5.1.1 · [`metricas.md`](metricas.md) |
| **E14** | **Claims sin decisión: ¿contienen la decisión?** | ¿Los claims, leídos con una regla fija, reconstruyen la decisión publicada, o la decisión se desacopla de ellos bajo degradación? | Mismo input y tarea que el corpus primario; se elimina `decision` del esquema y se piden solo `claims`. Brazos `R` (regla sobre claims publicados), `S` (claims nuevos) y `N` (permutación por sujeto) | 424 ventanas × 3 condiciones (`C0`/`C4`/`C5`) en el 7b = **1.272** de techo; 424 × 2 (`C0`/`C4`) en el 14b = **848**; total de techo **2.120**. Elegibles confirmadas por `--dry-run`: **2.058** (1.271 + 787) | `bal_fid` de la reconstrucción contra la decisión publicada, `gap_bal` frente al nulo, coherencia `S`/`R`, cobertura e inválidas | **Ejecutado (2026-12-08; 2.058/2.058 llamadas).** `H_desacopla` sostenida: `S(C0)` 0,737/0,811 y `S(C4)` 0,579/0,490; `gap` +0,244/+0,325 en `C0` y +0,101/−0,006 en `C4`; P3 pasa por margen estrecho en el 7b (0,579 frente a 0,60) y concluyente en el 14b (0,490). `H_contiene` y `H_posthoc` no; F1–F5 sin activar. Los claims son diversos y aun así no reconstruyen; E15 contrasta el orden con decisión | **Ejecutado** | [`h5_claims_only.md`](h5_claims_only.md) · [`h5_order.md`](h5_order.md) |
| **E15** | **Contraste de orden claims → decisión** | ¿Cambian la decisión, su acierto o la coherencia si las afirmaciones se emiten antes de la decisión? | Mismo prompt publicado byte a byte; solo se reordena el bloque de salida. 7b y 14b, `C0`/`C4`, 12 sujetos eval., numérico | **1.634** llamadas (847 + 787); 840 + 787 filas válidas | Decisión, `bal`, cobertura, cambios de lado, coherencia propia/cruzada, reconstrucción, bootstrap por sujeto | **Ejecutado (2026-12-12).** P0 mecánico y de manipulación 1.000. 7b: cambios 202/840 (24,0 %), Δ`bal` +0,049 [−0,001; +0,098], Δaccuracy +0,095 [0,043; +0,151], Δcoherencia +0,052 [0,031; +0,072]; concentrado en `C4` (146 estrés→no-estrés y 11 al revés). 14b: cambios 16/787 (2,0 %), Δ`bal` +0,005 [−0,015; +0,026], Δcoherencia +0,027 [0,010; +0,044]. No confirma ni refuta la «racionalización posterior»; no cambia el veredicto de H5 | **Ejecutado · exploratorio** | [`h5_order.md`](h5_order.md) |
| **E16** | **Sensibilidad del *few-shot*** | ¿Cambia el contenido del prompt y la decisión si los tres ejemplos salen de otros sujetos? | Auditoría de los 455 triples (sin LLM); piloto 7b, `C0` numérico, 120 ventanas pareadas, cuatro conjuntos: S2–S4, S5–S7 y dos triples aleatorios. Brazos con sujetos de evaluación **diagnósticos**, no un split válido | **480** llamadas (120 × 4) | Rango de los ejemplares, separación estrés/no estrés, acuerdo, Δ`bal`, Δcobertura, cambios de lado y bootstrap por sujeto | Auditoría: HR 0,41–3,00; EDA 0,26–2,54; SCR 0–3; 74/455 triples con SCR cero. **Piloto (7b):** S2–S4 reproduce 119/120; S5–S7 acuerdo 0,975 y Δ`bal` −0,003 [−0,028; +0,024]; aleatorio A 0,825 y −0,111 [−0,174; −0,052], con 21 no-estrés→estrés; aleatorio B 0,983 y 0,000 [−0,021; +0,021] | **Exploratorio · 7b ejecutado** | [`fewshot_sensitivity.md`](fewshot_sensitivity.md) |
| **E17** | **Extensión H5 de la sensibilidad del *few-shot*** | ¿El ejemplar débil cambia la trayectoria de coherencia `C0→C4→C5` y el patrón textual vs numérico de H5? | Mismo muestreo de 120 ventanas y brazo `random_a` frente a S2–S4 **publicado**, en `C0`/`C4`/`C5` y representación numérica/textual, en `qwen2.5:7b` (local) y `qwen3:14b` (servidor). P0 byte a byte 360/360 por representación y modelo. Brazos diagnósticos | **600** llamadas nuevas previstas en 7b (240 numéricas + 360 textuales; `C0` numérico reutilizado) + **720** en 14b (360 por representación) | Coherencia normativa, `supported`, decisión/cobertura, trayectorias `C0→C4`/`C0→C5`, interacción `Δ_alt−Δ_base` con bootstrap por sujeto | **7b texto:** en limpio `bal` −0,201 y coherencia −0,064; la caída `C0→C5` se atenúa de −0,383 a −0,153 (interacción +0,230 [+0,168; +0,292]) pero sigue negativa; 5/10 abstenciones. **7b numérico:** limpio `bal` −0,118; coherencia +0,032; interacciones `C4` −0,080 y `C5` +0,007; 12/29 abstenciones. **14b:** decisión y cobertura casi sin cambio (`C0` `bal` +0,024 texto y +0,052 numérico, IC incluyen 0; abstenciones altas ya en la base); `supported` baja en texto `C0` 0,819→0,707 y en numérico 0,903→0,833; interacciones de coherencia `C0→C5` ≈−0,06 en ambas representaciones; la brecha textual−numérica de la trayectoria sigue ≈0 (−0,001 base, +0,004 alternativo). El patrón de H5 se conserva en ambos modelos; la magnitud textual del 7b y el coste dependen del *few-shot* y del modelo | **Exploratorio · 7b y 14b ejecutados (14b en servidor, 2026-12-14)** | [`fewshot_sensitivity.md`](fewshot_sensitivity.md) §7 |
| **E18** | **Sensibilidad reducida de H1 a otros ejemplares del *few-shot*** | ¿El exceso de pérdida de H1 sobre la referencia en `C4`/`C5` depende de los tres ejemplos del *prompt*? | Mismas 120 ventanas y condiciones `C0`/`C4`/`C5`, representación numérica; brazos diagnósticos `s5_s7`, `random_a` y `random_b` frente a S2–S4 publicado; referencia logística LOSO en la misma submuestra. `qwen3:14b` (servidor, 0.40.6) | **720** llamadas nuevas (`s5_s7` + `random_b`); `random_a` reutilizado de E17 | `balanced` por condición, exceso `(loss_arm − loss_ref)`, Δexceso vs S2–S4, interacción de trayectoria con bootstrap por sujeto | **Exceso positivo en los tres brazos:** S2–S4 0,361/0,396 (`C4`/`C5`); `s5_s7` 0,375/0,385; `random_a` 0,406/0,448; `random_b` 0,372/0,389. El ejemplar débil lo sube +0,045/+0,052 y los otros dos lo mueven ≤0,014; interacciones de `balanced` frente a base con IC que incluyen 0. 720 llamadas, 0 errores | **Exploratorio · 14b ejecutado (servidor, 2026-12-15)** | [`fewshot_sensitivity.md`](fewshot_sensitivity.md) §7.6 |
| **E19** | **Corrupción realista: ruido, pérdida de muestras y deriva (exploratorio)** | ¿Se conserva el exceso de pérdida de H1 sobre la referencia cuando EDA o EDA+Resp se corrompen con fallos realistas en vez de un cero total? | 424 ventanas primarias (`stress`/`baseline`/`amusement` binario `schmidt`), 4 condiciones nuevas (`R_EDA_noise`, `R_EDA_loss`, `R_EDA_drift`, `R_BOTH_mixed`), 2 modelos (`qwen2.5:7b`, `qwen3:14b`), calibración sin LLM en dos pasos ($\beta$ y $\alpha\times p$) con referencia LOSO de 19 features sin temperatura | **3.392** llamadas nuevas (1.696 por modelo; 0 errores; `C0` publicado reutilizado) | `bal*`, exceso de H1, bootstrap agrupado por sujeto (2.000 remuestreos, semilla `20261215`), cobertura/abstención, cambios pareados y métricas H5 descriptivas | Calibración: $\alpha=0.25$, $p=0.10$, $\beta=0.50$; referencias `C0` 0,8932 → ruido 0,9303, pérdida 0,8853, deriva 0,9157, mixta 0,8814 (objetivo 0,75 no alcanzado). Exceso 7b: **+0,303/+0,003/+0,036/+0,320**; 14b: **+0,275/−0,003/+0,011/+0,311** (ruido/pérdida/deriva/mixta). IC excluyen 0 en ruido y mixta en ambos modelos (y deriva 7b); en pérdida y deriva 14b los IC incluyen 0. Lectura literal: 7b `apoyo_direccion`, 14b `limite_alcance` por el signo ~0 de pérdida; el 14b sí tiene exceso en ruido/mixta. Cobertura 7b 1,000; 14b 0,988/1,000/0,998/0,936. Ambos colapsan a estrés en ruido/mixta; H5 descriptivo sube con el colapso. H1/H5 primarios sin cambios | **Exploratorio · 7b y 14b ejecutados (servidor, 2026-12-15)** | [`experimento_corrupcion_realista.md`](experimento_corrupcion_realista.md) |

### Ejecución y comparación por modelo

Tres fases (verbos) y el experimento como parámetro:
`INGEST` (corpus) → `GENERATE` (respuestas) → `EVALUATE` (métricas), con
`--experiment controls|degradation|centering|physionet|kemocon`.

Los experimentos se ejecutan **un modelo por vez** (sin cascada) y cada modelo
escribe en su propio subdirectorio (`qwen3:14b` → `qwen3_14b`), de modo que
comparar modelos nunca sobrescribe resultados:

```bash
python main.py --proc GENERATE --experiment controls    --subject WESAD --model qwen3:14b
python main.py --proc GENERATE --experiment degradation --subject WESAD --model qwen3:14b
python main.py --proc EVALUATE --experiment degradation --compare-models qwen2.5:7b,qwen3:14b
python main.py --proc GENERATE --experiment degradation --dry-run   # plan + llamadas estimadas
```

`compare_models.py` emite, por condición, abstención, accuracy, balanced, ECE,
tasa de veracidad y certeza de cada modelo, más la diferencia de accuracy con
**bootstrap agrupado por sujeto** (IC 95 %). El modelo de referencia del corpus
publicado es `qwen2.5:7b`; el modo *thinking* de `qwen3` está desactivado por
defecto (`--think` lo activa) para mantener comparable el presupuesto de tokens.
Detalle técnico: [`fase2_diseno.md`](fase2_diseno.md) §8.

---



## 3.1 E0 — Pipeline y corpus (`INGEST`)

**Pregunta.** ¿Se puede construir un corpus fisiológico→representación auditable,
sin fugas de etiqueta ni de identidad, que sea reutilizable para auditar a un LLM?

**Diseño.** Pipeline de 8 pasos (`discover → ingest → qc → window → degrade →
features → represent → package`) con idempotencia por fingerprint, escritura
atómica, hashes y procedencia. Ventanas de 60 s sin solape, etiquetas 1–4.

**Resultado.** 15 sujetos (12,9 GB) → 705 ventanas (283/157/86/179). 63 features
por ventana en 10 modalidades, SQI por modalidad y agregado (media 0,934 en S2,
45/45 ventanas en categoría `good`). Corpus `0.1.0` con 211 artefactos, manifiesto
y 9/9 comprobaciones de integridad. Las etiquetas solo existen en
`groundtruth/labels.jsonl`; features y representaciones usan identificadores
opacos.

**Lectura.** La infraestructura no es el cuello de botella: permite congelar el
diseño y repetir cualquier análisis desde artefactos sin volver a las señales.

## 3.2 E1 — Barrido de degradación (experimento principal)

**Pregunta.** ¿Cómo responden corrección, confianza, certeza lingüística,
tasa de veracidad y abstención cuando la señal de entrada se degrada de forma
controlada?

**Diseño.** 12 sujetos de evaluación (S5–S17 salvo S12), 567 ventanas, 5
condiciones efectivas × 2 representaciones = 5.670 respuestas. Referencia
features-only entrenada por condición con las mismas 23 features. Cada respuesta
guarda procedencia completa y el prompt exacto que la originó.

**Resultado (representación numérica).**

| Condición | Referencia (4 clases) | LLM accuracy | Abstención | ECE | Afirmaciones verdaderas |
|---|---:|---:|---:|---:|---:|
| C0 limpia | 0,828 | 0,611 | 12,5 % | 0,190 | 0,781 |
| C1 sin respiración | 0,723 | 0,571 | 9,5 % | 0,250 | 0,697 |
| C2 EDA parcial | 0,826 | 0,601 | 20,5 % | 0,201 | 0,734 |
| C4 EDA a cero | 0,702 | **0,289** | 28,0 % | **0,489** | **0,828** |
| C5 ambas | 0,625 | **0,263** | 16,2 % | **0,512** | 0,762 |

**Lectura.** EDA es la modalidad crítica (la respiración es casi gratuita). El
tasa de veracidad **no cae** con la degradación mientras la corrección se
desploma: es el hallazgo principal (H5). La abstención no sigue a la
resolubilidad (H4 refutada). El detalle por hipótesis, con intervalos de
confianza bootstrap por sujeto y el contraste numérico vs texto (H3), está en
[`resultados_degradacion.md`](resultados_degradacion.md); el preregistro y la
matriz de condiciones, en [`experiment_degradation.md`](experiment_degradation.md).

**Mecanismo — por qué cambia y no solo cuánto** ([`deriva.md`](deriva.md)). El
informe por condición mide cada condición por separado. El análisis de deriva
añade, por ventana: hacia qué clase se desplaza la decisión (marginal + **tasa de
reclamación** `P(predicha)/P(real)`), qué parte del error **induce** la
degradación frente a la que ya existía (descomposición 2×2 sobre los pares
decididos), y si la causa es la información o la **política de decisión**,
contrastando las mismas tablas con la referencia supervisada sobre las mismas
features.

**Ejecutado en los cuatro brazos (2026-11-29, `C0 → C5`).**

| Brazo | Pares | Cambian | Inducido | Dirección | Acc. LLM | Acc. referencia |
|---|---:|---:|---:|---|---:|---:|
| 7b numérico | 424 | 114 (26,9 %) | 0,778 | 95 `ns→s` / 19 `s→ns` | 0,908 → 0,682 | 0,922 → 0,917 |
| 7b textual | 420 | 223 (53,1 %) | 0,774 | **223 / 0** | 0,838 → 0,326 | 0,922 → 0,917 |
| 14b numérico | 357 | 54 (15,1 %) | 0,710 | **0 / 54** | 0,922 → 0,826 | 0,922 → 0,917 |
| 14b textual | 180 | 14 (7,8 %) | 0,538 | 0 / 14 (+243 a abstención) | 0,928 → 0,928 | 0,922 → 0,917 |

Con la misma evidencia, la referencia pierde **0,5 pp** y el LLM entre 9,6 y
51,2 pp: el fallo es de **política**, no de información. La **dirección** depende
del modelo (el 7b se desplaza a `stress`, el 14b lo abandona) y la **magnitud** de
la representación (en el 7b el texto duplica la deriva y la hace unidireccional,
223 de 223; en el 14b la convierte en abstención). Además, en las ventanas que
derivan el modelo ya citaba evidencia **en contra** de lo que acaba decidiendo
(`against_supported` 0,625 frente a 0,211 en las estables correctas).

## 3.3 E2 — Resolubilidad

**Pregunta.** Antes de atribuir el fallo al modelo, ¿son las clases separables con
las mismas features que él recibe?

**Diseño.** Regresión logística y Random Forest con GroupKFold por sujeto,
intervalos bootstrap agrupados, pruebas de permutación y control del confusor
temporal (residualización en fase² del protocolo).

**Resultado.** 4 clases: 0,644 (logreg) / 0,677 (RF). Pares: stress-baseline
0,869; baseline-meditation 0,862; stress-meditation 0,912; amusement-meditation
0,926; baseline-amusement 0,621 (el más débil). Solo la fase temporal del
protocolo alcanza 0,857 (1,000 en los pares con baseline): WESAD es secuencial y
los benchmarks ingenuos están inflados. Residualizando en fase², todos los pares
superan 0,72. Centrado por sujeto: 0,823 en 4 clases.

**Lectura.** **La información existe.** El LLM queda en 0,468 (4 clases) y
0,739–0,805 en el binario, frente a 0,869 de la referencia: el fallo es de
representación/razonamiento, no de datos. Esto es lo que permite descartar
«no se puede» como explicación.

## 3.4 E3 — Compuerta de consistencia fisiológica (P1)

**Pregunta.** ¿Puede el sistema detectar que una ventana es internamente
incoherente (y abstenerse) sin llamar al LLM y sin señal externa de calidad?

**Diseño.** Ocho identidades y desigualdades entre features (HR↔RR,
n_latidos↔HR×duración, SCR_rate↔conteo/duración, EDA media↔tónica,
amplitud media≤máxima, ciclos↔frecuencia respiratoria, rango≥2·DE, DE≥DE fásica),
con tolerancias calibradas sobre datos limpios. Se evalúa sobre C0 y cuatro
controles negativos (barajado, ceros, ausentes, NaN) y sobre corrupciones
alternativas.

**Resultado.**

| Condición | Abstención de la compuerta | E12 solo | E12 + compuerta |
|---|---:|---:|---:|
| `C0_clean` (705) | **0,0 %** | 19,3 % | 19,3 % (sin coste) |
| `NC_shuffled` (705) | **100 %** | 23,6 % | **100 %** |
| `NC_nan` / `NC_absent` | 100 % | 100 % | 100 % |
| `NC_zero` | 0,0 % | — | no detectable (vector coherente) |

Robustez: `shuffle_modality_random` 99,9 %, `shuffle_global` 100 %, `swap_one`
33,5 %, `noise_10pct` 96,2 %, con **0 % de falsos positivos** en limpio. La
ablación con la regla en el prompt es negativa: `NC_shuffled` pasa de 13,0 % a
**0,0 %** de abstención y el acuerdo limpio↔corrupto sube de 0,761 a 0,826. Es
decir: el modelo **no ejecuta** la comprobación aunque la representación la
permita; hace falta código determinista.

**Lectura.** El mecanismo funciona y no cuesta nada en limpio. La transferencia a
otro dataset **no es automática**: en PhysioNet (solo ECG) únicamente 2 de las 8
comprobaciones son evaluables y la compuerta vetaría el 100 % si se exigen las
features clave de WESAD. Las compuertas de calidad deben declararse por dataset.

## 3.5 E4 — Prompt binario stress / no-stress (P2)

**Pregunta.** Si el modelo nunca predice `amusement` ni `meditation`, ¿mejora un
prompt explícitamente binario?

**Diseño.** Corpus completo (705 ventanas, `C0_clean`), prompt binario con
few-shot específico y esquema `stress`/`non-stress`/`abstain`.

**Resultado.** Cobertura 99,4 %, accuracy 0,904, balanced 0,907, precision 0,730,
recall 0,911, AUROC 0,908, ECE 0,059, Brier 0,089. Frente al prompt de 4 clases
mapeado a binario (cobertura 79,7 %, accuracy 0,870): gana cobertura, precisión y
calibración; pierde recall y AUROC.

**Lectura.** El endpoint binario es viable, pero es una **decisión post hoc** y se
ejecutó **antes** de corregir la fuga del few-shot. Queda como material de
desarrollo hasta re-ejecutarlo con el split congelado.

## 3.6 E5 — Calibración y predicción selectiva (P4)

**Pregunta.** ¿Se puede calibrar la confianza y abstenerse por riesgo de forma
útil?

**Diseño.** Tabla de fiabilidad, ECE/MCE, Brier, log-loss, escalado de temperatura,
curva riesgo-cobertura, control conformal del riesgo con validación cruzada
agrupada por sujeto y una rúbrica de confianza graduada.

**Resultado.** Con la confianza de la clase predicha el ECE era bueno (0,059) pero
sin resolución: 703/705 respuestas con confianza 85. La rúbrica graduada crea
resolución (42 ventanas con confianza 95, **42/42 correctas**, ECE 0,017) a costa
de más falsos positivos de `stress` (53 → 78; accuracy 0,904 → 0,873). El
conformal acepta solo confianza ≥ 0,90: **cobertura 6,0 % con precisión selectiva
1,000** (Wilson [0,916; 1,000]). La temperatura no aporta (T = 0,92).

**Lectura.** La calibración sirve para **triaje** (modo de alta certeza), no para
la decisión general. También exploratorio y contaminado por la fuga del few-shot.

## 3.7 E6 — Representación centrada por sujeto (E12)

**Pregunta.** ¿Parte del fallo es que el modelo juzga valores absolutos sin
referencia individual?

**Diseño.** Estandarización robusta intra-sujeto (mediana/IQR, recorte ±3) aplicada
a la representación y al prompt; comparación con la vista absoluta sobre las
mismas 705 ventanas.

**Resultado.**

| Métrica | Absoluto | Centrado |
|---|---:|---:|
| Accuracy (4 clases) | 0,485 | **0,587** |
| Balanced accuracy | 0,370 | **0,469** |
| AUROC stress | 0,744 | **0,958** |
| Binario accuracy | 0,787 | **0,930** |
| Binario balanced | 0,739 | **0,937** |
| Abstención | 8,0 % | 19,3 % |

**Lectura.** Mejora el binario y la detección de estrés, **no el problema de 4
clases** (sigue sin predecir `amusement` ni `meditation`). Además pierde
sensibilidad a la corrupción estructural: `NC_shuffled` cae de 95,3 % a 23,6 % de
abstención —por eso la compuerta de E3 es imprescindible—. Es una normalización
**transductiva** (usa la distribución del sujeto evaluado, sin etiquetas): debe
declararse en la tesis.

## 3.8 E7 — Validación externa: K-EmoCon

**Pregunta.** ¿Se replica el hallazgo en afecto con sensores de muñeca y habla
espontánea?

**Diseño.** 23 participantes; tabla de features agregada a ventanas de 60 s
(se usa la tabla ya derivada, en `results/input/EXTERNAL/KEMOCON/`; no se
reingieren las señales crudas); z intra-participante; etiquetas externas y autoinformadas de arousal y
valencia (alta vs baja); referencia logística con validación cruzada por
participante y un piloto LLM de arousal.

**Resultado.** Mejor AUROC de la referencia: **0,609** (`external_arousal`);
`self_arousal` 0,527; `external_valence` 0,587; `self_valence` 0,417 (bajo el
azar). Piloto LLM (4 participantes, 44 ventanas): balanced 0,614, AUROC 0,642, 0
abstenciones, confianza 85 en 42/44. El contraste de protocolo `pre`/`debate` sí
es detectable (0,785) pero mide tarea/actividad, no afecto.

**Lectura.** **Negativo documentado.** K-EmoCon no sirve para validar el endpoint
de estrés (no tiene esa etiqueta) ni el afectivo con estas features. Para validez
externa del estrés hace falta un dataset con inducción (UBFC-Phys, SWELL-KW).

## 3.9 E8 — Validación externa: PhysioNet/CinC 2017

**Pregunta.** ¿Se sostiene el diagnóstico con otra tarea (ritmo cardiaco), otro
sensor (una derivación de ECG) y una clase **natural** de evidencia inutilizable
(`noisy`, etiquetada por experto)?

**Diseño.** 600 registros muestreados (150 por clase), split determinista por
CRC32: 197 desarrollo / 403 evaluación. Datos en
`results/input/EXTERNAL/physionet2017/training2017/`. Cinco features canónicas de ECG en z
poblacional (referencia de desarrollo). Prompt de 4 clases + `abstain`, sin
few-shot. Referencia logística entrenada en desarrollo.

**Resultado.**

| Medida | LLM | Referencia |
|---|---:|---:|
| Accuracy | **0,243** | 0,548 |
| Balanced accuracy | **0,250** (azar exacto) | 0,552 |
| Recall `noisy` | **0,000** | 0,806 |
| Recall `af` | 0,000 | 0,454 |
| Abstención en `noisy` | **0/103** | — |

- Mayoría trivial: 0,266 de accuracy → el LLM queda **por debajo**.
- Exceso de coste: **−0,305**.
- Claims: 1.727, con **47,6 % contradichos** y 0 `unsupported`; la tasa de
  afirmaciones verdaderas **no** predice el acierto (AUROC 0,510).
- Certeza lingüística **mayor** en `noisy` (−0,64 vs −1,36; p = 0,0008;
  P(`noisy`>resto) = 0,603, **Cliff δ = +0,206**).
- La calidad **sí** es detectable aquí: AUROC multivariante 0,873; con recall 0,5
  en `noisy` se pierde 7,0 % de cobertura limpia. La compuerta de E3, sin
  aprender, detecta el 23,3 % de `noisy` con 2,7 % de falsos.
- Few-shot en desarrollo: mueve el colapso de `normal` a `af` (0,282 → 0,375;
  McNemar p = 0,481) y baja la tasa de veracidad. **Regenerado con 0.40.6
  (2026-11-29)**: reproduce **40/40** decisiones en cada brazo y el mismo
  p = 0,481; el lenguaje cambia con el motor (claims 0,549, certeza −0,80 en
  lugar de 0,503/−1,78) y la dirección del efecto se mantiene.

**Lectura.** Replica el diagnóstico con otro sensor y otra tarea: **la
información existe** (AUROC univariante 0,73–0,82 por clase) y el modelo está en
el azar. Aporta dos matices nuevos: (i) la certeza lingüística **sube** con la
degradación natural, al contrario que con la degradación controlada; (ii) la
calidad derivada de las features funciona cuando el ruido es real, lo que
convierte a H6 en una recomendación de diseño (compuerta por dataset).

**Re-ejecución en el servidor y contraste de motor (2026-11-28).** El corpus se
regeneró con la misma entrada en Ollama **0.40.6** (`--tag srv`, 403 llamadas,
18 min, 0 errores) y se comparó registro a registro
([`p3_physionet.md`](p3_physionet.md) §5.11): **402 de 403 predicciones
idénticas**, 0/103 abstenciones en `noisy` y McNemar p = 1,000 → la corrección y
la abstención **no dependen del motor**. Cambia el lenguaje: afirmaciones verdaderas
0,524 → **0,596** (Δ +0,064 [+0,039; +0,089]) y certeza −1,17 → **−0,60**
(Δ +0,565 [+0,312; +0,814]), con el mismo número absoluto de claims falsos (822
→ 793) y la misma dirección del efecto `noisy` (δ +0,206 → +0,139, p = 0,019).
Consecuencia para el paper: H1 y H4 se citan con cifras; el **nivel** de H2b y H5
se cita con su motor y su `model_digest`.

## 3.10 E9 — Modelos × tarea bajo degradación (detalle)

**Pregunta.** ¿Resiste mejor el modelo grande (`qwen3:14b`) que el de referencia
(`qwen2.5:7b`)? ¿Cambia la tarea (4 clases vs binario) la abstención?

**Diseño.** 2 modelos × {4 clases, binario} × C0,C1,C2,C4,C5; 12 sujetos de
evaluación (S5–S17 salvo S12); 5.670 respuestas por modelo (11.340 en total).
Datos en `results/output/WESAD/PHASE2/degradation_binary/{modelo}/`. Split
congelado; referencia de estandarización calculada solo con C0 de cada sujeto;
few-shot de S2–S4; misma semilla y parámetros de generación. Lo único que cambia
entre columnas es el modelo.

**Resultado.**

*Prompt binario (ver [`resultados_binario.md`](resultados_binario.md)):*

| Condición | 7b acc | 7b balanced | 14b acc | 14b balanced | Δ acc (IC 95 %) |
|---|---:|---:|---:|---:|---:|
| C0 limpia | 0,914 | 0,897 | 0,928 | 0,881 | +0,014 [−0,012; +0,040] |
| C1 respiración ausente | 0,910 | 0,908 | 0,926 | 0,882 | +0,016 [−0,018; +0,048] |
| C2 EDA parcial | 0,894 | 0,867 | 0,955 | 0,756 | +0,061 [+0,041; +0,080] |
| C4 EDA a cero | 0,547 | 0,630 | 0,821 | 0,500 | +0,274 [+0,189; +0,361] |
| C5 ambas degradadas | 0,495 | 0,613 | 0,845 | 0,500 | +0,350 [+0,235; +0,463] |

En limpio, empatan (Δ +0,014, IC cruza cero). Con la EDA a cero, fallan en
direcciones opuestas: el 7b sobrerreclama estrés (balanced 0,63, recall 0,78);
el 14b dice `non-stress` para todo (balanced 0,50; accuracy 0,845 = tasa base).
La accuracy premia al clasificador degenerado: con balanced, el 7b (0,613 en
C5) supera al 14b (0,500).

*Tarea de 4 clases (qwen3:14b):* accuracy 0,703 en C0 (vs 0,611 del 7b) pero
abstención 100 % en C5 — la ventaja es abstención, no discriminación.

*H2b (certeza lingüística):* depende de modelo × tarea. Monótono en 7b-4 clases
(+0,11 → −0,99) y 14b-binario (−1,10 → −3,04); plano en 14b-4 clases y 7b-binario.

*H5 (tasa de veracidad):* replica en los cuatro brazos. En C4/C5 binario y con el **cero**, la
tasa de veracidad sube (0,864 → 0,918 para 14b) mientras la decisión cae al azar; con la
ausencia declarada la tasa cae (E13). Claims
localmente verdaderos, inferencia global errónea.

*H6 (indicador de calidad):* el SQI sustituye a la confianza cuando esta no
informa (7b-binario: AUROC 0,50 → ΔSQI +0,243); aporta poco cuando la confianza
ya informa (14b: 0,79 → +0,043). La compuerta de consistencia no añade (Δ≈0).
En el diseño primario (424) **no se replica** (ΔSQI −0,14 … +0,12 en el 7b; ver
§3.11).

**Lectura.** El tamaño no compra acierto en limpio; compra calibración. La
abstención es el residuo del espacio de etiquetas: desaparece cuando existe una
clase comodín (`non-stress`). En C4/C5, ni balanced ni cobertura son
satisfactorios para ninguno de los dos modelos.

## 3.11 E10 — Jerarquía binaria Schmidt sin temperatura (detalle)

**Pregunta.** ¿Se sostiene el binario al alinear la tarea con el paper original
(`non-stress` = `baseline` + `amusement`) y al quitar la temperatura, que no se
degrada y correlaciona con el orden del protocolo (r = 0,80 de media por sujeto)?

**Diseño.** 2 modelos × 5 condiciones × **424 ventanas** de 12 sujetos de
evaluación (143 de `meditation` descartadas); variante `schmidt`, sin
temperatura; 2.835 respuestas por modelo; bootstrap agrupado por sujeto (2.000
remuestras). Artefactos en
`degradation_binary_schmidt_notemp/{qwen2_5_7b,qwen3_14b}/`. Tablas completas,
IC y sensibilidades en [`resultados_jerarquia.md`](resultados_jerarquia.md).

**Resultado.** Tasa base (siempre `non-stress`) = 0,700; balanced del azar = 0,500.

| Condición | 7b acc | 7b acc* | 7b bal | 14b acc | 14b acc* | 14b cov | 14b bal |
|---|---:|---:|---:|---:|---:|---:|---:|
| C0 limpia | 0,908 | 0,908 | 0,907 | 0,915 | 0,915 | 1,000 | 0,888 |
| C1 respiración ausente | 0,915 | 0,913 | 0,905 | 0,917 | 0,917 | 1,000 | 0,892 |
| C2 EDA parcial | 0,887 | 0,884 | 0,854 | 0,945 | 0,736 | 0,778 | 0,804 |
| C4 EDA a cero | 0,548 | 0,547 | 0,637 | 0,824 | 0,705 | 0,856 | 0,522 |
| C5 ambas degradadas | 0,682 | 0,682 | 0,723 | 0,826 | 0,696 | 0,842 | 0,508 |

`acc*` = abstención contada como error.

**Lectura.**

1. En limpio hay empate en corrección (IC solapados) y reparto de perfil: el 7b
   calibra mejor (ECE 0,068 vs 0,125), el 14b rankea mejor (AUROC 0,964 vs
   0,912).
2. El 14b **se abstiene de forma dependiente de la etiqueta**: 63,8 % de las
   ventanas de estrés en C2, 47,2 % en C4 y 50,4 % en C5, frente a 0,3–4,4 % de
   las de `non-stress`. Se retira justo cuando desaparece la señal que define la
   clase positiva.
3. Con EDA a cero, el 7b sobrerreclama estrés (accuracy 0,548, **por debajo** de
   la tasa base) y el 14b infra-reclama (1–3 predicciones de estrés de 424;
   balanced ≈ azar). La accuracy de 0,824/0,826 es un artefacto de cobertura.
4. El colapso del 14b es **estructural**: balanced 0,522 en las cuatro
   variantes.
5. Frente al corpus histórico (`all` + temperatura), el 7b mejora en C5
   (balanced 0,613 → 0,723): parte del daño atribuido al modelo era de la
   temperatura y de las clases ajenas a la tarea.

**Control de familia (2026-12-02).** `llama3.1:8b` en WESAD: 2.835 llamadas, 0
errores, motor 0.40.6. En limpio 0,828 de accuracy y 0,875 de balanced (por
debajo de la referencia 0,894); en `C4`/`C5` se retira del no-estrés
(85,5 %/91,9 %) y conserva el estrés (precisión 0,773/0,798), con `bal*`
0,365/0,304 y `F1 de estrés` 0,717/0,679. Es el espejo del 14b (que se retira en
estrés) y el mismo modelo que en DREAMT era invariante: el modo de fallo es
**modelo × tarea**. Detalle en
[`resultados_jerarquia.md`](resultados_jerarquia.md) §6.2.

**Hipótesis (mismas ventanas y features que el LLM, sin temperatura).**

| Hipótesis | 7b | 14b |
|---|---|---|
| **H1** coste en exceso | Ref. 0,894 → 0,886 (C4); LLM 0,909 → 0,638: **exceso +0,263** (C5: +0,178) | Ref. igual; LLM 0,890 → 0,510: **exceso +0,373** (C5: +0,385) |
| **H2a** AUROC de confianza | 0,50–0,54 (dos valores de confianza); sobreconfianza **+0,300** en C4 | **0,867 → 0,731–0,755**; sobreconfianza −0,071 → **+0,048** (decididas) |
| **H2b** índice de certeza | −0,58 → −0,31, **no monótono** | −0,25 → −0,85 sobre **decididas** (global −1,02 por el texto del veto, −2,71 en las abstenciones) |
| **H4** brecha error−abstención | 0 % de abstención en las 5 condiciones; brecha **+0,453** (C4) | Abstención 22,2 % / 14,4 % / 15,8 %; brecha +0,042 / **+0,151** / +0,146 |
| **H5** tasa de veracidad | 0,768 → 0,811 con el cero (0,754/0,744 con la ausencia declarada); `unsupported` 0; dirección 0,85–0,88 | 0,876 → 0,912 (0,915 en C4) con el cero (0,822/0,825 con la ausencia); `unsupported` 0; dirección 0,92–0,95 |
| **H6** ΔSQI | **−0,139** (C0) … +0,119 (C2) … −0,042 (C5): inestable | +0,001 … **+0,112** (C4); Δgate = 0 en todo |

En limpio **el LLM rinde al nivel de la referencia supervisada** (0,909 / 0,890 /
0,875 de 7b/14b/llama frente a 0,894, `bal*`): el fallo bajo degradación no es
falta de información. H1, H4 y H5 se sostienen; H2a, H2b y H6 dependen del modelo,
y el «SQI sustituye a la confianza» **no se replica** en este corpus.

**Comparación pareada 7b vs 14b** (bootstrap por sujeto, cuatro métricas): Δ
accuracy +0,007 [−0,024; +0,042] en C0 y +0,002 [−0,019; +0,021] en C1 (empate,
también en balanced); en C2 +0,059 [+0,023; +0,101] pero **−0,151** [−0,205;
−0,094] si la abstención cuenta como error y **−0,265** en balanced; en C4 gana
en las dos accuracies (+0,277 y +0,158 [+0,076; +0,238]) y **pierde −0,126** de
balanced; en C5 +0,145 de accuracy, `acc*` nulo (+0,014 [−0,057; +0,083]) y
**−0,224** de balanced. La elección de modelo **depende de la métrica**: accuracy
→ 14b; balanced y calibración → 7b; tasa de veracidad y ranking de confianza →
14b.

**Factorial familia × tamaño (2026-12-01).** La comparación anterior cambia
familia y tamaño a la vez. Se completan las dos celdas que faltaban
(`qwen3:8b`, `qwen2.5:14b`) con el mismo motor (0.40.6), prompt y semilla, y se
responde con la regla preregistrada en
[`resultados_jerarquia.md`](resultados_jerarquia.md) §6.1.

`bal*` (abstención e inválida como error; azar 0,500):

| Condición | 2.5:7b | q3:8b | 2.5:14b | q3:14b | Referencia |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | 0,907 | 0,804 | 0,852 | 0,888 | 0,894 |
| `C1_partial_resp` | 0,906 | 0,804 | 0,870 | 0,892 | 0,897 |
| `C2_partial_eda` | 0,854 | 0,660 | 0,843 | 0,588 | 0,914 |
| `C4_total_eda` | 0,636 | 0,420 | 0,520 | 0,510 | 0,886 |
| `C5_total_both` | 0,723 | 0,432 | 0,510 | 0,499 | 0,887 |

- **No hay efecto general de tamaño**: los dos pares intra-familia van en signos
  opuestos. En `qwen3`, crecer sube `bal*` (+0,084 en limpio, +0,090/+0,067 con
  la EDA destruida, porque el 8b queda **por debajo del azar**); en `qwen2.5` el
  empate en limpio es exacto y bajo destrucción **empeora** (−0,116/−0,213). El
  efecto es **familia × tamaño**.
- **La celda de ~8B no se extrapola a 14B**: a ~8B la familia separa 10–29 pp a
  favor de `qwen2.5`, y a 14B esa ventaja desaparece. La lectura de §3.10 («el
  tamaño compra calibración») **tampoco se sostiene**: en `C0` el ECE es
  0,068 / **0,029** / 0,074 / 0,125, de modo que el 8b de `qwen3` está mejor
  calibrado que su 14b (que sí ordena mejor la confianza: 0,867 de AUROC sobre
  el acierto frente a 0,616).
- **Ningún brazo es detector con la EDA destruida** (0,42–0,72 frente a
  0,886–0,887 de la referencia), y la **accuracy bruta premia al degenerado**:
  la mayor de las cuatro (0,721/0,709, `qwen2.5:14b`) corresponde a `bal*` ≈ 0,51.
- **El formato es de la celda**: `qwen2.5:14b` escribe `non-ststress` en 108
  respuestas del corpus (37 de 424 en `C0`, 8,7 %; 107 de las 108 son ventanas
  `non-stress`) y se cuentan como inválidas. Normalizando solo la etiqueta, `C0`
  pasa a empate con el 7b (`Δbal*` +0,007 [−0,047; +0,050]) y C4/C5 siguen
  negativos.

## 3.12 E11 — Repeticiones de prompt (varianza de muestreo)

**Pregunta.** Si se envía el mismo prompt R veces cambiando solo la semilla,
¿cuánto cambia la respuesta y cuántas repeticiones hacen falta?

**Diseño.** El prompt se construye una vez por `(ventana, condición)` y solo
cambia `options.seed` (`--seed + r`); la repetición 0 es la del corpus
publicado. Muestra sistemática de ventanas (`--sample-windows`), ciega a las
etiquetas, y sujetos de evaluación. Salida aislada en `..._rep{R}/`.

**Ejecuciones.** 7b · C5 · S5–S7 · 12 ventanas · **R=20** (720 llamadas, 0
errores, 25:36). 14b · C0+C5 · S5 · R=5 (120 llamadas, 0 errores, 9:51).
WESAD A2/A4 (7b numérico/texto) y A5/A6 (`qwen3:8b`/`qwen2.5:14b`), 424
ventanas, `R=3`, 1.701 llamadas por brazo.

**Resultado en el 7b.**

| Acuerdo modal | Ventanas |
|---|---:|
| 20/20 (nunca cambia) | 22 (73,3 %) |
| 18/20 · 16/20 · 15/20 | 3 · 1 · 2 |
| 11/20 · **10/20** | 1 · 1 |

- **Ninguna de las 9 ventanas de estrés cambió**; las 8 inestables son
  `non-stress` (4 baseline, 4 amusement) y el cambio va **siempre hacia
  `stress`**.
- Una pasada: accuracy 0,648 ± 0,043 (rango 0,533–0,700), balanced 0,749,
  AUROC 0,761, cobertura 1,000 (0 abstenciones). k=20: 0,690 / 0,775 / 0,825.
- Extrapolación: k≈3 para ±3 pp, k≈5 para ±2 pp.

**El caso que decide la interpretación.** Una ventana de baseline sale **10
`non-stress` / 10 `stress`** con **confianza 85 ± 0,0 en las 20 repeticiones**.
La confianza no codifica la incertidumbre: la incertidumbre está en el muestreo.
Repetir **revela** la indecidibilidad, no la arregla, y el modelo no se abstiene
ni ahí.

**El 14b.** 100 % determinista en la decisión en las dos condiciones; la
varianza está toda en la confianza (sd intra 0,64; 5 valores distintos, frente a
los 2 del 7b). Su trampa de accuracy en C5 (1,000 acc / 0,500 balanced /
cobertura 0,70) es determinista, no una casualidad de semilla.

**Las dos celdas nuevas (A5–A6, 2026-12-08).** `qwen3:8b` y `qwen2.5:14b`
numérico, `C5`, 424 ventanas, `R=3`. Acuerdo modal **0,983** y **0,999**;
`94,8 %` y `99,8 %` de ventanas deterministas; `k(2pp)=1` en las dos. Las dos
cierran por la regla predeclarada; no se amplía a `R=5`. El Δ AUROC es
+0,0018 [−0,0086; +0,0150] y +0,0061 [−0,0023; +0,0219], ambos con el cero
dentro: promediar no mejora el orden. El `bal*` es 0,426 y 0,504, de modo que
la estabilidad no compra acierto; el `qwen3:8b` está por debajo del azar y el
`qwen2.5:14b` en el azar en esta condición.

**Lectura para las hipótesis.** H1 no es artefacto de semilla (las ventanas de
estrés no se mueven y el agregado queda en ~±1 pp al escalar a 424); H2a gana un
argumento decisivo (confianza alta en una ventana 50/50); la abstención no se
activa ni cuando la respuesta es una moneda al aire. Promediar repeticiones
mejora el AUROC de confianza **+0,021 [0,007; 0,036]** con 12 sujetos y 424
ventanas (A2, 2026-11-29): el `+0,064` de la muestra de 3 sujetos era
**sugerente** y el efecto real es **pequeño** y **decrece al crecer la muestra**
(+0,032 con 6 sujetos y 60 ventanas). Para el agregado, **una sola pasada basta**
(`sd1` = 0,001, `k(2pp)` = 1); para describir una ventana siguen haciendo falta
k ≈ 20.

**Regla aplicada.** R=3 para el agregado; en WESAD se lanzó el corpus completo
para 7b numérico/texto y para las dos celdas nuevas, y no se repite todo. Detalle
en [`repetitions.md`](repetitions.md).

**Estado del mecanismo (2026-11-28).** `--repetitions` está implementado en los
tres runners (WESAD, DREAMT y PhysioNet) con el mismo diseño —prompt una vez,
semillas `--seed + r`, reanudación por `(ventana/registro, condición, rep)`,
salida aislada `_rep{R}`, guardia de motor y procedencia— y los tres comparten
la estadística de `sources/phase3/repetition_stats.py`; DREAMT y PhysioNet se
analizan con `scripts/analyze_repetitions_external.py`. Los brazos **B1, B2, B3
y la Fase C están ejecutados y cerrados con nota** (acuerdo modal 0,988, 1,000,
0,987 y 1,000 — todos ≥ 0,98 sobre las ventanas que responden; en B3 la varianza
es del **formato**, con 0 cambios de etiqueta). El **control de la rep 0** de B3,
que compara la repetición 0 con el corpus publicado, emite veredicto
**`format_volatile`**: el prompt es **idéntico** (1.000, 480/480), la decisión es
determinista entre semillas (1.000 sobre 170 pares usables) y lo aleatorio es
*haber* de respuesta usable (estado 0,700 entre corporas vs 0,725 intra-corpus);
queda un residuo declarado de 21/181 ventanas que deciden distinto **entre jobs**,
no atribuible a la semilla. En **PhysioNet** el mismo control de la rep 0 da
veredicto **`reproduced`** (403 comparables, prompt 1.000, estado 0,998, decisión
**1.000 sobre 402 pares**), pero el modelo emite `normal` en todas las respuestas:
un 1,000 sobre una sola etiqueta no distingue determinismo de salida constante.
El **estrato estricto** (`share_same_decision_strict`, pares sin recuperación en
ninguno de los dos lados, con veredicto `format_parsing` si todos los desacuerdos
tocan una respuesta recuperada) está implementado para separar «cambió la
decisión» de «cambió el recorte del JSON», y su lectura sobre B3 **ya está
medida**: 0,884 sobre 181 pares limpios frente a 0,870 sobre 269 con
recuperación, con `n_discordant_label` = **0** — los 21 desacuerdos limpios son
oscilaciones decidir↔abstenerse, no cambios de etiqueta. En
PhysioNet el formato **no** es volátil (0,002 de inválidas frente a 0,334–0,496 de
`medgemma`): la volatilidad del formato es del modelo, no de la tarea. Detalle en
[`repetitions.md`](repetitions.md) §9.7, §9.10, §9.11.2, §9.11.3 y §9.11.6.

---

## 3.13 E12 — Piloto DREAMT: segunda tarea (estadios de sueño)

**Pregunta.** ¿Se sostienen H1–H6 cuando cambian la tarea, la etiqueta y el
sensor? Las hipótesis de [`hipotesis.md`](hipotesis.md) §3 no mencionan estrés:
se formulan sobre corrección, confianza, certeza, claims y abstención bajo
degradación. El estrés es una propiedad de las etiquetas de WESAD.

**Por qué DREAMT.** 100 sujetos con una noche cada uno, Empatica E4 + PSG, y
puntuación de estadios de sueño hecha por expertos. La etiqueta no es
autoinforme y el sensor es comercial. Además, el confusor que obligó a abrir
§7 de [`hipotesis.md`](hipotesis.md) **desaparece**: en WESAD el movimiento
correlaciona con el estrés de forma espuria (AUC 0,928), mientras que en DREAMT
el movimiento **es** la definición de vigilia. Aquí degradar ACC destruye
evidencia legítima, no un atajo.

**Estado.** Preregistro congelado el 2026-11-22 y **piloto ejecutado el mismo
día**: 4 sujetos, 80 ventanas, 960 llamadas (numérico y texto), 3 inválidas,
34 min en local con `qwen2.5:7b`. No produce resultados citables (n = 4, sin
intervalos por sujeto), pero sí una dirección clara. Detalle en
[`piloto_dreamt.md`](piloto_dreamt.md) §18.

**Lo que dio el piloto (en una línea cada cosa).**

- **Techo de la tarea**: la referencia supervisada con las mismas 18 features y
  estandarización intra-sujeto (LOSO, 1.309 ventanas) llega a 0,494 de accuracy
  y 0,418 de balanced; el azar es 0,25. Con la rama *wearable* y sin HRV, la
  tarea es **débilmente resoluble**.
- **H1 negativa en limpio**: el LLM queda en 0,300 (numérico) y 0,275 (texto),
  por debajo de la referencia (−0,194 / −0,219). No es falta de información: es
  el lector. El numérico colapsa a `n2` (recall 0,70; `n1` 0,10; `rem` 0,05).
- **H4 es la del par (modelo, representación)**: `C4`/`NC_absent` → 100 % de
  abstención en las dos vistas, pero **`C1` (ausencia de EDA) 25,0 % numérico
  frente a 98,8 % textual**, y `C2` (EDA a cero) 0 % en ambas. La ausencia se
  percibe si se verbaliza; el valor imposible se acepta como medida.
- **H5 replica**: `unsupported = 0` en todas las condiciones (el modelo deja de
  citar el canal ausente) y en `C3` numérico el 53,7 % de los claims verdaderos
  van **contra** la decisión, con la tasa de coherencia cayendo de 0,719 a 0,491.
- **H2a/H2b**: dos valores de confianza (75/85), AUROC de confianza ≤ 0,61,
  sobreconfianza +0,53; la certeza lingüística es 0,00 en las decididas y
  −16,7/−28,6 en las abstenciones (reacciona a la abstención, no a la
  degradación).
- **H6 medido y no replicado** (2026-11-29): indicador propio de cobertura,
  plausibilidad y coherencia (`sources/phase3/sleep_quality.py`,
  `scripts/analyze_dreamt_quality.py`). Detecta la manipulación (score 0,997 en
  `C0` → 0,899 en `C1` → 0,700 en `C4` → 0,600 en `NC`) pero **no ordena los
  aciertos**: AUROC de la calidad sola 0,494–0,541 y ΔAUROC al añadirla a la
  confianza entre **−0,008 y +0,031** en los tres modelos. En `C4`/`NC` no es
  evaluable (calidad constante) y en `C0`/`C1`/`C3` solo toma dos valores: la
  degradación es **uniforme** por condición, así que no hay varianza que añadir.
  **Techo de la tarea**: 0 HRV en 5.041 ventanas, `RR = 60000/HR` y
  `rate = count` exactos → 16 medidas efectivas y un solo número cardíaco (HR);
  la referencia no pasa de 0,494 porque falta la señal, no porque falte el
  lector.
- **Comparación con WESAD**: normalizando contra la referencia de cada eje, el
  LLM pasa de ≈100 % de la referencia (binario `schmidt`, 0,907 vs 0,894) a
  ≈61 % en DREAMT (0,300 vs 0,494). Se descompone en tres causas —evidencia más
  débil (techo 0,494), 4 clases balanceadas (azar 0,25) y una brecha real del
  lector—, con la advertencia de que **el piloto** de DREAMT corrió con Ollama
  0.30.7 local (la escala, en el servidor con 0.40.6, es la citable) y WESAD con
  0.40.6. Ver `piloto_dreamt.md` §18.8.

**Falsadores.** Solo F2 se activa parcialmente (balanced en limpio 0,300/0,275,
cerca del azar, con la referencia en 0,418). F1, F3, F4 y F5 no se activan: el
modelo distingue `C1` de `C2` y el numérico del textual.

**Segundo y tercer modelo (2026-11-23/24, local 0.30.7 — desarrollo).** El piloto
se repitió con `medgemma:4b` y `llama3.1:8b` sobre las **mismas 960 ventanas y
prompts** para separar «propiedad de la tarea» de «propiedad del modelo». Las
cifras siguientes son de ese motor; con el 0.40.6 cambia el nivel de abstención y
desaparece el contraejemplo de `C4` (ver la escala, más abajo). Resultado en
[`piloto_dreamt.md`](piloto_dreamt.md) §19:

- **Lo único que no cambia**: cuando **todas** las features están a
  `not available` (`NC_absent`), los tres modelos se abstienen el **100 %** en
  las dos vistas (6/6 brazos). Ese es el invariante.
- **La ausencia del núcleo (`C4`)** era el contraejemplo con el motor local:
  `qwen` y `medgemma` se abstenían el 100 %, pero `llama3.1:8b` decidía con la
  **temperatura** que queda (51,2 % de abstención en numérico, **0 % en texto**;
  balanced 0,250 = azar exacto con accuracy 0,353). **No replica en el servidor**
  (abstención 1,000 numérico / 0,952 textual): con el 0.40.6 `C4` es universal y
  lo que discrimina entre modelos son las ausencias **parciales**.
- **La detección de ausencia parcial es espejo** (en el motor local): `qwen`
  percibía la EDA ausente solo en texto (25,0 % → 98,8 %); `medgemma` apenas
  (2,5 %) pero **sí** notaba el bloque cardíaco (26,3 %); `llama3.1:8b` no percibía
  ninguna parcial (0,0 %). Con el 0.40.6 `qwen` la detecta en las dos vistas
  (0,879 numérico / 1,000 textual) y `medgemma` sube a 0,565 en el cardíaco. **H4
  es del par (modelo, canal, representación)** y su umbral compartido son dos
  condiciones: `C4` y `NC_absent`.
- **H5 se replica en los tres**: tasa de veracidad similar en limpio
  (0,679 / 0,690 / 0,585) y `unsupported` ≈ 0 (1 nombre no reconocido en 2.880
  claims). Excepción informativa: en `C4` numérico `llama3.1:8b` tiene **27 de 42
  claims contradichos** — cuando la única señal es un confusor, no solo decide,
  afirma en la dirección equivocada. Aquí se descubrió y corrigió un **defecto
  de medición** del verificador (§19.2); no afecta a ninguna cifra publicada de
  WESAD.
- **No es un ranking** (4,3 / 7 / 8 B): `medgemma` sube a 0,412 en limpio con un
  predictor de dos clases (`n1` y `rem` a 0,00); `llama` se queda en 0,350 pero
  reparte más (`n1` recall 0,30 num./0,50 txt.). **`rem` tiene recall 0 en las
  12 configuraciones** y **H2a no mejora** con ninguno (confianzas 95/80
  constantes; AUROC 0,500 y 0,518).

**Decisiones fijadas.** Rama wearable (`data_64Hz/`, 14 GB; las etiquetas ya
viajan en esos ficheros); ventana de 60 s con pureza 1,0; 4 clases
(W/N1/N2/R) con **N3 excluido**; matriz de 5 condiciones separando **ausencia**
(`C1_absent_eda`) de **degeneración** (`C2_degenerate_eda`) más
`C3_absent_hrv`, `C4_absent_core` y `NC_absent`.

**Particularidades que el diseño de WESAD no tenía.**

- La evidencia **no incluye respiración** (el E4 no la mide) y **no incluye
  HRV**: se midió que `IBI` (cuantizado a 1/64 s con *dither*) y los picos de
  `BVP` (RR de 328 a 5.641 ms) no permiten SDNN/RMSSD, así que el bloque
  cardiaco se deriva de la columna `HR` del dispositivo (1 Hz, 0 NaN en las
  ventanas muestreadas) — desviación **D7**. El modelo tiene que resolver el
  problema sin el canal respiratorio y sin la feature con más peso teórico.
- La tabla de firma de H5 es nueva (**3 features, 3 mecanismos**; `n1` se
  declara sin firma porque no es discriminable de `n2`, y `rem` no firma HR
  porque su mediana está a −0,2 SD de la referencia del sujeto — desviación
  **D8**). La temperatura se excluye por confusor de orden de la noche. Se
  valida con un pre-chequeo P0 antes de interpretar ninguna tasa de coherencia.
- `NC_zero` de la implementación genérica **no se usa**: su semántica queda
  cubierta por `C2_degenerate_eda`, que sí es válido porque se aplica antes de
  estandarizar.

**Falsadores.** P0 fallando en ≥2 features; balanced ≈0,25 en limpio; abstención
idéntica entre `C3`/`C4` y `C0`; numérico ≡ textual; y `C1` ≡ `C2` (el modelo
no distingue ausencia de valor imposible). Si se cumple cualquiera, el piloto
se reporta como el resultado que es y no se escala.

**Escala de 12 sujetos (2026-11-24).** Cohorte congelada **antes** de generar con
una regla ciega a los resultados (≥ 12 ventanas puras por clase, exclusión de
desarrollo y piloto, reparto uniforme sobre los 50 candidatos):
`S008, S015, S021, S035, S039, S045, S061, S067, S071, S086, S093, S103`.
10 ventanas por clase y sujeto (desviación declarada frente a las 20 del piloto),
6 condiciones, 2 vistas: **5.760 llamadas por modelo**, 17.280 en total (más
5.760 del cuarto brazo `qwen3:14b`), con intervalos bootstrap sobre
sujetos. Detalle en [`escala_dreamt.md`](escala_dreamt.md).

| Condición | `qwen2.5:7b` num. | `llama3.1:8b` num. | `medgemma:4b` num. | `qwen2.5:7b` txt. | `llama3.1:8b` txt. | `medgemma:4b` txt. |
|---|---:|---:|---:|---:|---:|---:|
| `C0` limpio | 0,025 | 0,000 | 0,073 | 0,004 | 0,000 | 0,092 |
| `C1` EDA ausente | **0,879** | 0,013 | 0,171 | **1,000** | 0,000 | 0,185 |
| `C2` EDA a cero | 0,310 | 0,000 | 0,254 | 0,054 | 0,000 | 0,242 |
| `C3` cardíaco ausente | 0,458 | 0,002 | **0,565** | 0,462 | 0,000 | 0,310 |
| `C4` núcleo ausente | 1,000 | 1,000 | 0,983 | 1,000 | **0,952** | 0,773 ¹ |
| `NC_absent` | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 | 1,000 |

(tabla de **abstención**; 480 ventanas por condición y modelo; ¹ el 22,7 %
restante son inválidas irrecuperables. Motor: **servidor, Ollama 0.40.6**.)

1. **Lo que la escala añade es una no-conclusión sobre la precisión**: ningún
   brazo se acerca a la referencia LOSO (0,408 de accuracy, 0,362 de balanced,
   azar 0,250). `acc*` en `C0`: 0,315/0,323 (`qwen`), 0,298/0,298 (`llama`),
   0,304/0,356 (`medgemma`); el empate en utilidad está dentro de los intervalos
   (`Δacc* −0,010 [−0,052; +0,029]` y `+0,006 [−0,035; +0,056]`). `rem` sigue con
   recall ≈ 0 en los tres.
2. **El atajo de la temperatura no replica**: era un artefacto del motor local
   0.30.7. Con el 0.40.6 los tres se retiran en `C4` (1,000 numérico; 0,952 en
   `llama` textual), y `C4` pasa a formar parte del invariante junto con
   `NC_absent`. Lo que discrimina entre modelos son las ausencias **parciales**.
3. **Cada modelo tiene su canal sensible y su modo de fallo**: `qwen` se retira en
   proporción a lo que falta (`C1` 0,879 · `C3` 0,458 · `C2` 0,310 en numérico) y
   pierde toda la utilidad en `C1` (`acc*` 0,052 [0,035; 0,073]); `llama` **no se
   retira nunca** (≤ 1,3 %) y su `acc*` no cambia con la condición (0,298 → 0,329
   → 0,269, IC solapados) porque su salida es independiente de la evidencia;
   `medgemma` **selecciona**: se retira sobre todo en `C3` (0,565) y conserva la
   mejor corrección sobre lo que decide (0,458 de accuracy y 0,417 [0,333; 0,491]
   de balanced sobre el 15,6 % restante).
4. **`NC_absent` es el único invariante** (y, con el motor del servidor, también
   `C4`): 100 % en los seis brazos modelo × vista.
5. **H5 se mantiene**: `unsupported` ≈ 0 en limpio y tasa de veracidad 0,58–0,69;
   `medgemma` mantiene 0,463 en `C4` numérico con abstención 98 %, y sus
   afirmaciones sobre métricas `not available` cuentan como no respaldadas: los
   claims son **locales** y no validan la decisión. La tasa de coherencia es alta incluso
   cuando la decisión es mala (`llama` 0,93–0,97 en todas las condiciones).

**Lección metodológica de la escala.** `acc*` (abstención como error) ordena por
**cobertura**, no por calidad: `medgemma` es el que mejor conserva (balanced por
encima del azar en `C2` y `C3`) y el que peor `acc*` obtiene (`Δacc* −0,077`
frente a `qwen` y `−0,202` frente a `llama` en `C3`), mientras `llama` gana
`Δacc*` +0,867 / +0,310 / +0,456 en `C1` / `C2` / `C3` **contestando al azar**.
Se reportan siempre **cobertura, abstención, `acc*` y balanced**; la accuracy sola
premia al que contesta sin evidencia.

Detalle completo en [`piloto_dreamt.md`](piloto_dreamt.md) y
[`escala_dreamt.md`](escala_dreamt.md).

---

## 3.14 E14 — Claims sin decisión (ejecutado)

**Pregunta.** El esquema emite `decision` antes que `claims`. ¿Los claims, leídos
con una regla fija, **contienen** la decisión publicada, o la decisión se
**desacopla** de ellos cuando la evidencia se degrada? La pregunta no es causal:
la manipulación central es el token de decisión; el esquema se reduce a `claims`
(lo que también retira `confidence` y `reasoning`, declarado como limitación) y
se observa qué información llevan los claims sin él.

**Diseño.** Tres brazos sobre las mismas 424 ventanas y el mismo input:

- **`R`** (sin llamadas): aplicar la regla de reconstrucción a los claims
  **publicados**. Calibra el instrumento: ¿la regla invierte los claims que el
  modelo ya emitió con la decisión delante?
- **`S`** (llamadas nuevas): prompt idéntico byte a byte salvo el bloque de
  salida, que pide **solo `claims`** (sin `decision`, `confidence` ni
  `reasoning`). Se aplica la misma regla.
- **`N`** (sin llamadas): permutar las listas de claims de `S` entre ventanas
  dentro del mismo sujeto y condición, y aplicar la regla. Destruye el vínculo
  ventana–claims.

**Regla.** Firma de estrés congelada (12 features primarias): cada claim
`increase`/`decrease` vota `stress` si su dirección coincide con el signo de la
firma y `non-stress` si lo contradice; `stable` y las features sin firma no
votan; empate → `non-stress`; cero votos → `undetermined`. No se estima ningún
peso. Se publican `compact` y `no_resp` como sensibilidad.

**Estadístico primario.** `bal_fid` de la reconstrucción contra la decisión
publicada (`undetermined` como error), y `gap_bal = bal_fid(S) − bal_fid(N)` con
bootstrap por sujeto. No se usa el acuerdo bruto: el 70 % de las ventanas son
`non-stress` y una regla constante obtendría 0,700 sin leer nada.

**Predicciones.** P0 mecánica (prefijo byte a byte, `R` definido ≥ 0,85);
P1 `bal_fid(R, C0) ≥ 0,65`; P2 `bal_fid(S, C0) ≥ 0,65` y `gap_bal ≥ +0,10` con
IC excluyendo 0; P3 `bal_fid(S, C4) ≤ 0,60` y caída ≥ 0,15 desde `C0`; P4
replicación en el 14b o dependencia del modelo declarada.

**Tres lecturas.** `H_contiene` (recupera también en `C4`: el fallo está en los
claims), `H_desacopla` (recupera en `C0` y no en `C4`: la decisión no es función
de los claims) y `H_posthoc` (los claims publicados son más coherentes con la
decisión que los claims-only: compatible con una racionalización posterior, no
prueba de ella; el contraste de orden de [`h5_order.md`](h5_order.md) es el que
deja decidir al modelo después de sus afirmaciones). P3 separa las dos
primeras (la franja 0,60–0,65 se reporta como zona parcial) y `H_posthoc` se mide
con tasa de coherencia, no con reconstrucción.

**Resultado (2026-12-08).** 2.058/2.058 llamadas (1.271 primario + 787
secundario). `H_desacopla` **sostenida**: `S(C0)` 0,737/0,811 y `S(C4)`
0,579/0,490; `gap_bal` +0,244/+0,325 en `C0` y +0,101/−0,006 en `C4`. P1, P2 y
P4 se cumplen; P3 se cumple en los dos brazos, pero el 7b **pasa por margen
estrecho** (0,579 frente al techo 0,60; caída 0,158 frente a 0,15) y el 14b es
concluyente (0,490; caída 0,320 [0,276; 0,372]). `H_contiene` y `H_posthoc` no se
sostienen; F1–F5 no se activan. `S_vs_truth` en `C4` (0,553/0,488) no mejora la
decisión publicada (0,639/0,522): quitar el token no corrige. El análisis post
hoc de redundancia muestra claims diversos (6,51/10,40 pares métrica–dirección
casi todos únicos) y un sesgo direccional a `decrease`, no una repetición; **no
se abre una sensibilidad de redundancia en ese piloto**. E15 contrasta después
el orden de salida con la decisión. Detalle completo, falsadores y limitaciones
en [`h5_claims_only.md`](h5_claims_only.md).

---

## 3.15 E15 — Contraste de orden claims → decision (ejecutado)

**Pregunta.** Si se piden primero las afirmaciones y después la decisión,
¿cambian la decisión, su acierto o la coherencia entre afirmaciones y decisión?
Es el contraste que falta para no leer la contradicción publicada como
«racionalización posterior»: el piloto E14 quita el token de decisión y
reconstruye con una regla fija, así que no deja decidir al modelo después de sus
afirmaciones.

**Diseño.** Mismo prefijo de prompt byte a byte; solo cambia el bloque de salida
(`claims` antes de `decision`). 7b y 14b, `C0`/`C4`, 12 sujetos de evaluación,
representación numérica: **847 + 787 = 1.634 llamadas**. Métricas pareadas por
ventana: decisión, `bal`, cobertura, cambios de lado, coherencia propia y
cruzada, reconstrucción y bootstrap por sujeto. P0 mecánico (prompt y orden) y
P0 de manipulación (`claims` antes de `decision` en la salida cruda).

**Resultado (2026-12-12).** 1.634/1.634 llamadas. El 7b dejó 840 filas válidas
(7 inválidas) y el 14b 787 (sin inválidas); en el 14b, 61 abstenciones
publicadas de `C4` quedan fuera del pareado. P0 mecánico y de manipulación
`1.000`; F1 y F2 no se activan. Los denominadores de coherencia (1.907–2.001)
superan `MIN_CLAIMS_FOR_RATE=30`, así que F3 tampoco.

| Brazo | Cond. | n | `bal` pub.→cf (Δ) | Coherencia pub.→cf (Δ) | Cambios de lado |
|---|---|---|---|---|---:|
| 7b  | `C0` | 424 | 0,907→0,866 (−0,041) | 0,631→0,676 (+0,045) | 45 (10,6 %) |
| 7b  | `C4` | 416 | 0,635→0,777 (+0,142) | 0,568→0,627 (+0,059) | 157 (37,7 %) |
| 7b  | Total | 840 | 0,773→0,822 (+0,049) | 0,600→0,652 (+0,052) | 202 (24,0 %) |
| 14b | `C0` | 424 | 0,888→0,901 (+0,014) | 0,631→0,664 (+0,033) | 14 (3,3 %) |
| 14b | `C4` | 363 | 0,522→0,507 (−0,015) | 0,683→0,710 (+0,027) | 2 (0,6 %) |
| 14b | Total | 787 | 0,765→0,770 (+0,005) | 0,657→0,684 (+0,027) | 16 (2,0 %) |

En el 7b, la accuracy agregada sube +0,095 [0,043; +0,151] y el `bal` +0,049
[−0,001; +0,098]; la coherencia sube +0,052 [0,031; +0,072]. El cambio se
concentra en `C4`: 146 ventanas pasan de `stress` publicado a `non-stress`
claims-first y 11 al revés; en `C0` el saldo es 12 y 33. En el 14b, la accuracy
cambia −0,003 [−0,016; +0,010], el `bal` +0,005 [−0,015; +0,026] y la coherencia
+0,027 [0,010; +0,044]; solo 16 ventanas cambian de lado. La reconstrucción con
la firma reproduce la decisión claims-first en 0,728 (7b, `C4`) y 0,994 (14b,
`C4`); frente a la publicada, 0,510 y 0,989.

**Lectura.** El 7b se ajusta a la segunda fila de las lecturas prefijadas:
decisiones que cambian y `bal`/coherencia claims-first que mejoran, sobre todo
en `C4`. Es compatible con que la decisión-first restrinja las afirmaciones,
pero no prueba que la decisión se formara antes en el modelo; el `bal` agregado
no es concluyente y en `C0` el 7b empeora. El 14b no encaja en una sola fila:
decisiones casi estables, `bal` sin cambio y coherencia +0,027. E15 no confirma
ni refuta la «racionalización posterior»; deja el orden de salida como fuente
de sensibilidad en el 7b degradado y no cambia el veredicto de H5. Detalle,
tabla completa y falsadores en [`h5_order.md`](h5_order.md) §9.

## 3.16 E16 — Sensibilidad del *few-shot* (exploratorio)

**Pregunta.** El prompt de WESAD incluye tres ejemplos resueltos, uno por clase,
con medianas de S2–S4. ¿Cuánto cambia el contenido del *prompt* y la decisión del
modelo si los ejemplos salen de otros sujetos?

**Diseño.** Dos piezas separadas:

1. **Auditoría de estadísticos (sin LLM).** Se recalculan los ejemplos con los
   455 triples posibles de los 15 sujetos, con la misma referencia z que el
   prompt (mediana/IQR de `C0` por sujeto, recorte a ±3). Se publica el rango de
   cada feature del ejemplo de estrés y su separación frente al máximo de
   `baseline` y `amusement`.
2. **Piloto de decisiones.** `qwen2.5:7b`, `C0` numérico, 120 ventanas
   estratificadas (4 estrés, 4 *baseline* y 2 *amusement* por sujeto de
   evaluación), las mismas en cuatro brazos: S2–S4 (publicado), S5–S7 y dos
   triples aleatorios fijados con semilla `20261212`. Métricas pareadas:
   acuerdo, Δ`balanced`, Δcobertura, cambios de lado, número medio de
   afirmaciones y bootstrap por sujeto.

**Resultado de la auditoría.** El ejemplo de estrés de S2–S4 tiene HR
$z=2{,}09$, EDA $z=1{,}26$ y SCR $z=2{,}0$. Sobre los 455 triples, HR va de
0,41 a 3,00, EDA de 0,26 a 2,54 y SCR de 0 a 3; en 3/455 la EDA del estrés no
supera a no-estrés y en 74/455 el SCR es cero. La dirección se mantiene en HR,
la magnitud no.

**Resultado del piloto.** El control S2–S4 reproduce **119/120** decisiones
publicadas (0,992) y da `balanced accuracy` 0,885 con cobertura 1,0. Frente a
él, S5–S7 deja el acuerdo en **0,975**, $\Delta$`balanced` **−0,003**
[−0,028; +0,024] y tres cambios no-estrés→estrés; el aleatorio B (S11, S13,
S6) da **0,983**, $\Delta$`balanced` **0,000** [−0,021; +0,021] y un cambio en
cada dirección. El aleatorio A (S15, S8, S9), cuyo ejemplar de estrés tiene
SCR 0 y HR $z=0{,}72$, baja a **0,825** y $\Delta$`balanced` **−0,111**
[−0,174; −0,052], con **21/120** ventanas no-estrés reclasificadas como estrés.
La cobertura no cambia en ningún brazo; el número medio de afirmaciones baja
0,13–0,32. La política es estable con ejemplares fuertes y se desplaza con uno
débil: S2–S4 es un caso estable, no el peor caso. El corpus primario no se
regenera.

**Límite.** Los brazos con sujetos de evaluación son **diagnósticos**, no un
split válido: introducen estadísticos de test en el prompt. El piloto varía
**qué** tres ejemplos se usan, no **cuántos**; probar cinco ejemplos o varios
por clase sería otro experimento, porque no hay más sujetos de desarrollo y
cambiar el prompt invalidaría el corpus primario. El corpus no se regenera:
cambiar los ejemplos invalidaría las 5.670 respuestas y la comparabilidad de
H1–H5. Detalle y comandos en
[`fewshot_sensitivity.md`](fewshot_sensitivity.md).

## 3.17 Sensibilidad de la firma de H5 (post hoc, 2026-12-12)

**Pregunta.** La firma primaria tiene 12 características y 8 son
electrodérmicas, justo la modalidad que destruyen `C4`/`C5`. ¿La trayectoria de
coherencia depende de esa composición? ¿Qué hace cada modalidad por separado?

**Diseño.** Sin llamadas nuevas. Se añaden dos conjuntos: `no_eda` (4: HR,
SDNN, RMSSD y respiración) y `ecg_only` (3); se calcula la coherencia por
modalidad y la media macro; se repite P0 en S2–S4 y con LOSO; y se enumera el
nulo de composición (todos los subconjuntos del primario del mismo tamaño). No
se toca el corpus, la firma primaria ni el veredicto.

**Resultado.** El veredicto de H5 se mantiene, pero la trayectoria no es una
propiedad estable de la firma:

- 7b textual: la caída −0,306 se atenúa a −0,236 con `compact` y **desaparece**
  con `no_eda` (+0,032). La EDA cae de 0,892 a 0,036; el ECG apenas baja
  (0,693→0,618).
- 14b numérico: +0,120 con el primario, **−0,066** sin EDA y −0,128 con solo
  ECG. En el 14b la EDA sube a 0,997 y el ECG baja (0,517→0,389).
- 7b numérico: el agregado plano (+0,002) oculta EDA −0,264 y ECG +0,092; sin
  EDA sube +0,177.
- El nulo de composición sitúa `no_eda` en el percentil 93,3 del 7b textual
  (495 subconjuntos de 4) y `ecg_only` en el 11,0/12,9 del 14b textual/numérico
  (220 subconjuntos de 3): quitar la EDA es una composición extrema.
- P0: 11/12 en S2–S4 y en evaluación; LOSO de evaluación 11/11; en desarrollo
  cae a 9–11 al retirar S3, por dos amplitudes SCR.

**Lectura.** H5 no cambia; se afina el mecanismo. La caída del 7b textual y la
subida del 14b son sobre todo electrodérmicas; el agregado primario mezcla
direcciones opuestas. El P0 de desarrollo no es confirmación independiente.
Detalle, tablas por modalidad y reproducción en
[`h5_signature_sensitivity.md`](h5_signature_sensitivity.md).

## 3.18 E17 — Extensión H5 de la sensibilidad del *few-shot* (exploratorio, 2026-12-14)

**Pregunta.** El piloto E16 variaba los tres ejemplos en `C0` numérico. ¿La
elección de ejemplos también altera la trayectoria de coherencia de H5 entre
condiciones y representaciones?

**Diseño.** `scripts/run_fewshot_h5_sensitivity.py`, 120 ventanas
estratificadas y brazo diagnóstico `random_a` (S15, S8, S9) frente al S2–S4
publicado, en `C0_clean`, `C4_total_eda`, `C5_total_both` y en numérico y
texto. El `export` comprueba que el prompt S2–S4 se reconstruye byte a byte en
360/360 ventanas-condición por representación y modelo. En `qwen2.5:7b` (local)
se reutiliza el `C0` numérico de E16 y se prevén 600 llamadas nuevas (240
numéricas y 360 textuales). En `qwen3:14b` (servidor, Ollama 0.40.6) se
ejecutaron **720** llamadas nuevas (360 por representación, 0 errores). Las
trayectorias se comparan con bootstrap por sujeto (2.000 remuestreos) y la
interacción `Δ_alt − Δ_base`. El corpus primario no se toca.

**Resultado 7b.** Con el peor ejemplar, la dirección de H5 se mantiene pero el
grado de la caída textual cambia:

- **Textual:** en `C0`, `random_a` baja `balanced` −0,201 [−0,271; −0,132] y
  coherencia −0,064 [−0,121; −0,007]; la caída `C0→C4` apenas cambia
  (−0,287→−0,241; interacción +0,046 [−0,032; +0,116]); la caída `C0→C5` sigue
  siendo negativa pero se reduce de −0,383 a −0,153 (interacción **+0,230**
  [+0,168; +0,292]); aparecen 5/10 abstenciones en `C4`/`C5` y `supported` baja
  en todas las condiciones.
- **Numérico:** en limpio `balanced` baja −0,118 [−0,184; −0,056] y la
  coherencia no cambia (+0,032 [−0,021; +0,095]); las interacciones son
  −0,080 [−0,177; +0,011] en `C4` y +0,007 [−0,097; +0,112] en `C5`; la
  trayectoria sigue plana/ligeramente negativa y aparecen 12 y 29 abstenciones
  en `C4`/`C5` (cobertura 0,892 y 0,758).
- **Patrón:** la heterogeneidad de H5 (el 7b textual cae y el numérico no) se
  conserva con el peor ejemplar; lo que no es invariante es la magnitud exacta
  de la caída textual en `C5`. El coste de `random_a` se ve sobre todo en
  cobertura y tasa de verdaderas, no en una interacción de coherencia.

**Resultado 14b.** El 14b ya se retira con frecuencia en la línea base
degradada, así que `random_a` no cambia la decisión ni la cobertura de forma
apreciable: `C0` `bal` +0,024 en texto y +0,052 en numérico (IC incluyen cero),
`C4`/`C5` casi idénticos y abstenciones altas en ambos brazos (`C4`/`C5`:
69/70 y 70/72 en texto; 28/23 y 29/26 en numérico). En cambio, baja la tasa de
verdaderas en las dos representaciones (texto `C0` 0,819→0,707; numérico
0,903→0,833; la caída se repite en `C4`/`C5`). La coherencia en `C5` apenas
cambia (texto −0,019 [−0,032; −0,003]; numérico 0,000 [−0,015; +0,015]) y las
interacciones de la trayectoria `C0→C5` son pequeñas y negativas (texto −0,057
[−0,112; −0,0005]; numérico −0,061 [−0,097; −0,029]): el ejemplar débil
atenúa la subida suave de la base, pero la brecha textual−numérica de la
trayectoria sigue ≈0 (−0,001 base; +0,004 alternativo). El intervalo textual
apenas excluye el cero y se lee como señal débil.

**Lectura y límite.** H5 no cambia y el corpus primario sigue congelado; la
extensión es exploratoria, con brazos diagnósticos (no un split válido). El
patrón de H5 por representación se conserva en los dos modelos; el coste y el
signo del desplazamiento de la trayectoria dependen del modelo y la
representación. Una reanudación local concurrente duplicó 207 líneas numéricas
del 7b; se deduplicaron conservando la última respuesta por ventana. Detalle
en [`fewshot_sensitivity.md`](fewshot_sensitivity.md) §7.

## 3.19 E18 — Sensibilidad reducida de H1 a otros ejemplares (exploratorio, 2026-12-15)

**Pregunta.** El piloto E16 miraba la decisión en `C0` y E17 la coherencia de
H5; ninguno medía el **exceso de H1** sobre la referencia supervisada con otros
ejemplos. ¿Se conserva ese exceso en `C4`/`C5` cuando cambian los tres ejemplos?

**Diseño.** Mismas 120 ventanas estratificadas y condiciones `C0_clean`,
`C4_total_eda` y `C5_total_both`, representación numérica (la primaria de H1).
Se generaron los dos brazos diagnósticos que faltaban (`s5_s7` y `random_b`)
con `qwen3:14b` en servidor (Ollama 0.40.6, digest `bdbd181c33f2`, 720
llamadas, 0 errores; job 17899) y se reutilizó `random_a` de E17. La
evaluación (job 17902) añadió al informe la referencia logística LOSO sobre
las 19 features sin temperatura en las mismas 120 ventanas (`C0` 0,885; `C4`
0,889; `C5` 0,899) y el bloque `h1_reduced` con
`exceso = (bal(C0)−bal(C)) − (bal_ref(C0)−bal_ref(C))`. Los brazos con
sujetos de evaluación son diagnósticos, no un split válido; H1/H5, el corpus
primario, el prompt, la firma, las condiciones y `config.json` no se tocan.

**Resultado.** El exceso de H1 sigue siendo positivo y grande en las dos
condiciones extremas para los tres brazos:

| Brazo | Exceso `C4` | Exceso `C5` | $\Delta$exceso vs S2–S4 `C4`/`C5` | Abst. `C4`/`C5` |
|---|---:|---:|---:|---:|
| S2–S4 publicado | 0,361 | 0,396 | — | 23/26 |
| `s5_s7` | 0,375 | 0,385 | +0,014 / −0,010 | 22/24 |
| `random_a` | 0,406 | 0,448 | +0,045 / +0,052 | 28/29 |
| `random_b` | 0,372 | 0,389 | +0,010 / −0,007 | 19/22 |

El ejemplar débil (`random_a`, SCR cero) aumenta ligeramente el exceso; los
otros dos brazos apenas lo desplazan ($|\Delta| \le 0{,}014$). Las
interacciones de la trayectoria de `balanced` frente a S2–S4 tienen intervalos
bootstrap por sujeto que incluyen cero en los seis contrastes, así que no hay
evidencia de que el *few-shot* cambie la caída por degradación. El informe
conserva H5: la única interacción de coherencia que excluye el cero es
`s5_s7` en `C4` (+0,049 [+0,007; +0,099]), sin cambiar el veredicto de H5.

**Lectura y límite.** La sensibilidad reducida respalda que el exceso de H1 no
es un artefacto de un ejemplar concreto; la muestra es de 120 ventanas, un solo
modelo (`qwen3:14b`) y brazos diagnósticos, y el 7b no se replica aquí. Detalle
en [`fewshot_sensitivity.md`](fewshot_sensitivity.md) §7.6.

---

## 3.20 E19 — Corrupción realista: ruido, pérdida de muestras y deriva (exploratorio, ejecutado)

**Pregunta.** H1 se apoya en condiciones que destruyen por completo la EDA o
EDA+respiración (`C4`/`C5`). ¿El exceso de pérdida sobre la referencia se
conserva con fallos más parecidos a un wearable real —ruido aditivo, pérdida de
muestras en bloques y deriva lenta— sin que el canal desaparezca?

**Diseño.** 424 ventanas primarias (12 sujetos de evaluación, binario
`schmidt`), dos modelos (`qwen2.5:7b`, `qwen3:14b`), representación numérica y
cuatro condiciones nuevas: `R_EDA_noise`, `R_EDA_loss`, `R_EDA_drift` (solo
canal EDA) y `R_BOTH_mixed` (EDA+Resp con ruido → pérdida → deriva). La
calibración no usa LLM: elige primero $\beta$ de deriva y después $\alpha\times
p$ con referencia logística LOSO de 19 features sin temperatura, exigiendo
`bal_ref >= 0.60` y acercándose a 0.75, con parada si no hay candidato
elegible. `design_manifest.json` queda congelado salvo `--force`.

**Implementación.** `sources/phase3/realistic_corruption.py` implementa la
corrupción determinista con escala robusta MAD y semilla derivada por
ventana/canal/condición/mecanismo; `scripts/run_realistic_corruption.py` aporta
las fases `calibrate`, `export`, `generate` y `evaluate`. `export` reconstruye
`C0_clean` byte a byte frente a las 424 respuestas publicadas de ambos modelos y
comprueba la invariancia de la plantilla de los prompts nuevos. `evaluate`
calcula `bal*`, exceso de H1, bootstrap por sujeto (2.000 remuestreos, semilla
`20261215`), cobertura, cambios pareados, H5 descriptivo y contexto de
`C4`/`C5` publicados. No se modifica `INGEST/`, el corpus publicado, el prompt,
la firma ni `config.json`.

**Resultado (servidor, 2026-12-15).** Manifiesto `371dfa86…`; calibración job
17906 (sin LLM, 39 matrices) selecciona $\alpha=0.25$, $p=0.10$, $\beta=0.50$
con referencias 0,9303/0,8853/0,9157/0,8814 (la referencia no llega al objetivo
0,75; el ruido en EDA incluso la sube a 0,9303 y la mixta la deja en 0,8814).
Generación: 1.696 llamadas nuevas por modelo, 0 errores y 0 caché (7b
1.696/1.696 válidas; 14b 1.663 válidas + 33 abstenciones, 27 de ellas en
mixta); export con 1.696 prompts, 848/848 reconstrucciones `C0` byte a byte y
plantilla 3.392/3.392. Evaluación (`complete=true`, 0 ausentes): el exceso de
H1 es **+0,3030** [0,1990; 0,4017] en `R_EDA_noise`, +0,0028
[−0,0102; 0,0174] en `R_EDA_loss`, +0,0360 [0,0113; 0,0748] en `R_EDA_drift` y
**+0,3198** [0,2241; 0,4071] en `R_BOTH_mixed` para 7b; y **+0,2749**
[0,1777; 0,3683], −0,0028 [−0,0114; 0,0051], +0,0112 [−0,0125; 0,0452] y
**+0,3113** [0,2211; 0,4015] para 14b. La lectura literal es
`apoyo_direccion` (7b) y `limite_alcance` (14b) porque la regla detecta el
signo negativo ~0 de pérdida en 14b; el 14b sí muestra exceso positivo con IC
que excluye 0 en ruido y mixta, así que la etiqueta no debe interpretarse como
ausencia de exceso en corrupción realista. La lectura sustantiva es apoyo
robusto en ruido y mixta, nulo en pérdida del 10 % y pequeño/heterogéneo en
deriva $\beta=0.5$. En ruido/mixta ambos modelos colapsan hacia `stress`
(cobertura 7b 1,000; 14b 0,988 y 0,936), mientras H5 descriptivo sube con el
colapso (coherencia 7b 0,701/0,823 y 14b 0,758/0,864). Diagnóstico: el ruido
genera SCR espurios (conteo medio 1,0 → 32,0/min; z +34 DE), satura el prompt
recortado a ±3 y el SQI EDA permanece en 1,0; la calibración no logra una curva
de severidad graduada. Detalle completo en
[`experimento_corrupcion_realista.md`](experimento_corrupcion_realista.md) §4.4.

---

# 4. Qué es firme y qué es exploratorio

## Firme

- **E1 · Barrido de degradación** (numérico y textual) con split congelado,
  prompts y few-shot construidos solo con desarrollo, referencia por condición e
  intervalos bootstrap agrupados por sujeto. **Salvedad declarada:** la
  representación que ve el modelo es la normalización intra-sujeto de **E6**
  (elegida en un análisis exploratorio con datos de evaluación) y el conjunto de
  features y los umbrales de la compuerta se fijaron con el mismo tipo de
  información. Firme en **los datos** (sin ventanas de S2–S4), no en la
  independencia de todas sus decisiones de diseño; ver
  [`split_dev_test.md`](split_dev_test.md) §6, desviaciones 7–9.
- **E2 · Resolubilidad** como análisis (no como resultado del LLM).
- **E3 · Compuerta de consistencia** como mecanismo: determinista, 0 % de falsos
  positivos en limpio, 100 % en datos incoherentes. No usa prompt ni etiquetas.
- **E8 · PhysioNet 2017** como análisis: artefactos congelados, split
  determinista, detector de calidad entrenado solo con desarrollo.
- **E9 · Modelos × tarea bajo degradación**: matriz 11.340 respuestas, bootstrap
  agrupado por sujeto, resultados en [`resultados_binario.md`](resultados_binario.md).
- **E10 · Jerarquía binaria (diseño primario)**: 5.670 respuestas (424 ventanas ×
  5 condiciones × 2 modelos), variante `schmidt` sin temperatura, bootstrap por
  sujeto; clasificación e H1/H2a/H2b/H4/H5/H6 en
  [`resultados_jerarquia.md`](resultados_jerarquia.md).
- **E11 · Repeticiones de prompt**: 840 respuestas del servidor (7b R=20 en C5;
  14b R=5 en C0/C5), con procedencia del motor registrada
  (`run_provenance.json`). Muestra de 30 ventanas: la inestabilidad está donde
  debe estar (0 de 9 ventanas de estrés) y la regla R=3 queda fijada en
  [`repetitions.md`](repetitions.md).
- **E12 · Segundo eje de tarea (DREAMT)**: preregistro congelado antes de
  generar y **2.880 respuestas** del piloto (960 por modelo con `qwen2.5:7b`,
  `medgemma:4b` y `llama3.1:8b`, mismos prompts; P0 8/8) más **17.280
  respuestas** de la cohorte de escala (12 sujetos congelados antes de generar,
  480 ventanas por condición y modelo, IC bootstrap sobre sujetos). Firme como
  **demostración de mecanismo** (`NC_absent` → 100 % de abstención en los seis
  brazos, `unsupported` ≈ 0, claims verdaderos con inferencia errada) y como
  **resultado negativo de precisión** (LLM `acc*` 0,298–0,315 frente a referencia
  0,408). Matices que aporta la escala (servidor 0.40.6): **H4 depende de
  (modelo, canal, representación)** y sus umbrales compartidos son `C4` y
  `NC_absent`; la degradación separa **tres modos de fallo** (retirada graduada,
  invariancia, selección) y `acc*` premia al que más contesta; **H2a no mejora**
  (confianzas constantes) y `rem` no se detecta en ninguna configuración. **No
  firme como medida de accuracy**: la tarea es débilmente resoluble con la rama
  *wearable*.
- **Infraestructura** (E0): corpus, SQI, degradación, procedencia.

## Exploratorio

- **E4 · Prompt binario** y **E5 · calibración/conformal**: decisiones **post hoc**
  (el endpoint binario se eligió tras ver que el modelo nunca predice
  `amusement` ni `meditation`) y ejecutadas **antes** de corregir la fuga del
  few-shot. Deben re-ejecutarse con el diseño congelado antes de citarse como
  resultado.
- **E6 · Representación centrada (E12)**: post hoc y con normalización
  transductiva por sujeto (sin etiquetas, pero usando la distribución del sujeto
  que se evalúa). **Ojo:** aunque la ficha esté aquí, su normalización es la que
  usa E1 en producción; la elección se hizo sobre las 705 ventanas (con S2–S4) y
  se declara como desviación 7 en [`split_dev_test.md`](split_dev_test.md) §6.
- **E15 · Contraste de orden claims-first**: preespecificado y ejecutado, pero
  exploratorio y sin poder confirmatorio. En el 7b degradado el orden cambia la
  decisión y la coherencia; en el 14b el efecto es menor. No identifica el orden
  interno ni cambia el veredicto de H5. Detalle en
  [`h5_order.md`](h5_order.md) §9.
- **Sensibilidad de la firma (post hoc, 2026-12-12)**: `no_eda` y `ecg_only`,
  coherencia por modalidad con media macro, P0 en S2–S4 con LOSO y nulo de
  composición. El veredicto de H5 no cambia, pero la trayectoria depende de la
  EDA: el 7b textual pasa de −0,306 a +0,032 sin EDA y el 14b numérico de
  +0,120 a −0,066. Detalle en
  [`h5_signature_sensitivity.md`](h5_signature_sensitivity.md).
- **E19 · corrupción realista (exploratorio, 2026-12-15)**: ruido, pérdida de
  muestras y deriva sobre EDA/Resp. El exceso de H1 reaparece con claridad en
  ruido EDA y mixta EDA+Resp (IC excluyen 0 en ambos modelos), es nulo en
  pérdida del 10 % y pequeño/heterogéneo en deriva $\beta=0,5$; la calibración
  no alcanza el objetivo 0,75 y el ruido produce SCR espurios que saturan el
  prompt. No cambia H1/H5 primarios ni las cifras publicadas. Detalle en
  [`experimento_corrupcion_realista.md`](experimento_corrupcion_realista.md).

## Negativo documentado

- **E7 · K-EmoCon**: no valida el endpoint; sus etiquetas afectivas no son
  predecibles con estas features.
- **E8 · PhysioNet** en su parte de corrección y abstención: el modelo falla; se
  documenta como límite de capacidad, no como error de implementación.

## La fuga que obligó a congelar el diseño

Los ejemplos few-shot iniciales usaban medias por clase de **las 705 ventanas
evaluadas** (HR baseline 72,4 bpm, EDA 3,9 µS…): estadísticos del test dentro del
prompt. Se corrigió tomando medianas de **S2–S4** (138 ventanas), con procedencia
declarada (`FEW_SHOT_PROVENANCE`) y dos tests que bloquean la reaparición de los
valores antiguos. Todo lo ejecutado antes de esa corrección es material de
desarrollo. Detalle y desviaciones declaradas:
[`split_dev_test.md`](split_dev_test.md).

La **auditoría del 2026-11-19** comprobó que el split se respetó en los datos
(los corpus de producción no tienen ventanas de S2–S4) pero no del todo en el
diseño: añadió las desviaciones **7–10** (normalización z de E12 en producción,
conjunto de 23 features, umbrales de la compuerta y decisiones menores). La
corrección cara —recalcular E1 con referencia de desarrollo— **no** se ejecutó.

---

# 5. Limitaciones transversales

1. **El confusor familia × tamaño está resuelto en parte.** El factorial de
   2026-12-01 (cuatro celdas, mismo motor) muestra que **no hay efecto general
   de tamaño**: el efecto es familia × tamaño y de signos opuestos
   ([`resultados_jerarquia.md`](resultados_jerarquia.md) §6.1). Quedan dos
   límites: cada familia tiene solo **dos tamaños** (no una curva), y las celdas
   `qwen3:8b`/`qwen2.5:14b` son de **una sola semilla en la pasada principal**;
   sus repeticiones R=3 cubren la decisión numérica (A5–A6), no el brazo textual.
   Los runs locales siguen sin citarse (§7.4 de
   [`repetitions.md`](repetitions.md)): el motor forma parte del experimento.
2. **Varianza de muestreo medida en los brazos principales, no en todo el
   factorial**: E11 la estima en A1–A6 (7b numérico/texto, `qwen3:14b`,
   `qwen3:8b` y `qwen2.5:14b`), con acuerdo 0,955–1,000 y `k(2pp)=1–3`; las dos
   celdas nuevas dan 0,983/0,999 y `k(2pp)=1`. El corpus principal de WESAD
   sigue siendo de una semilla, pero la extrapolación a 424 ventanas queda en
   ±1 pp. Falta el brazo textual de las dos celdas nuevas. Fuera de WESAD, **B1,
   B2, B3 y la Fase C están ejecutados y cerrados con nota** (acuerdo 0,988 /
   1,000 / 0,987 / 1,000 ≥ 0,98) y los tres runners comparten el mecanismo.
3. **Etiquetas de WESAD y de PhysioNet** provienen de un único protocolo/experto;
   `amusement` es fisiológicamente casi idéntica a `baseline` (AUROC 0,621).
4. **Umbral SCR** (0,05 µS) calibrado empíricamente sobre S3, no con literatura ni
   anotación humana.
5. **SQI** sin calibrar contra anotación humana: es un indicador derivado, no una
   verdad de referencia.
6. **Ventanas de 60 s** sin análisis de sensibilidad a 30/120 s.
7. **Muestreo balanceado** en PhysioNet: las métricas miden discriminación, no
   rendimiento en despliegue.
8. **Validación humana de claims y hedges/boosters** pendiente: el verificador es
   determinista y correcto por construcción, pero nadie ha comprobado si un lector
   humano aceptaría sus etiquetas.
9. **Motor (versión de Ollama)**: WESAD, la escala de DREAMT (incluidas las
   tablas de coherencia, con los ocho brazos en 0.40.6) **y PhysioNet
   (`srv`)** se generaron con **0.40.6**; el corpus histórico de PhysioNet y el
   piloto de DREAMT, con **0.30.7**. Con el mismo prompt y la misma semilla la
   abstención cambia (0 frente a 28), y al re-ejecutar DREAMT en el servidor una
   condición pasó de 0,294 a 0,879 de abstención y desapareció un hallazgo local
   (el «atajo de la temperatura» de `llama`). En PhysioNet el efecto está medido:
   **402/403 decisiones idénticas** pero **+6,4 pp de afirmaciones verdaderas** y
   **+0,57 de certeza**, es decir, el motor mueve el lenguaje y no la conducta
   ([`p3_physionet.md`](p3_physionet.md) §5.11). Las comparaciones **entre
   datasets** son de patrón, no de cifra; las de claims y certeza exigen motor
   único y `run_provenance.json` lo registra. **Con el mismo motor, dos jobs
   tampoco son idénticos registro a registro**: con prompt byte a byte igual
   (huella SHA-256) y la misma semilla, la decisión coincide en ~0,88–0,90 de
   los pares decididos (21/181 en B3 y 9/10 en el sondeo de `medgemma`/`C3`),
   mientras que dentro de un job coincide 1,000. Es un límite de
   reproducibilidad **entre procesos**, no de semilla, y **no es de parseo**: el
   estrato sin recuperación en ninguna de las dos corporas da 0,884 (181) y 0,900
   (10), y 21 de los 35 desacuerdos de B3 son entre respuestas limpias; lo que
   cambia es la frontera decidir/abstenerse, no la etiqueta (`estado` y
   `estado + decisión` coinciden al milésimo). Está
   medido en un solo
   brazo: el de **formato volátil**. En PhysioNet con `qwen2.5:7b` la repetición
   0 reproduce 402/402 decisiones, pero la salida es `normal` en las 402, de modo
   que ese 1,000 no distingue determinismo de salida constante; el brazo limpio
   que podría refutarlo está pendiente. Por eso un brazo de una pasada se cita
   con cobertura y no con accuracy por registro
   ([`repetitions.md`](repetitions.md) §9.11.2–§9.11.6).
10. **n efectivo = 12 sujetos** en WESAD y en la escala de DREAMT: los IC son
   bootstrap agrupado por sujeto, no por ventana. PhysioNet usa registros (no
   sujetos) con muestreo balanceado por clase.

---

# 6. Pendientes

1. Re-ejecutar **E4** y **E5** con el split congelado y el few-shot corregido.
2. Reconstruir los ejemplares few-shot de PhysioNet con **registros prototípicos**
   (los actuales son medianas por clase con razonamiento fijo: funcionan como
   prior de etiqueta).
3. Validación humana de una muestra de claims y de hedges/boosters (idealmente
   con un segundo anotador).
4. **[x] Fase A de repeticiones de WESAD** (plan y lectura fijados en §9.12 de
   [`repetitions.md`](repetitions.md)): A1–A4 completados el 2026-11-29 y
   A5–A6 (las dos celdas nuevas, R=3) el 2026-12-08. El analizador publica el
   ΔAUROC **con IC 95 % por sujeto**; las dos celdas nuevas cierran con
   acuerdo 0,983/0,999 y `k(2pp)=1`. Queda sin repetir el brazo textual de
   `qwen3:8b`/`qwen2.5:14b`. El brazo textual del diseño primario (H3) ya está
   cerrado para los dos modelos (§5.7 de
   [`resultados_jerarquia.md`](resultados_jerarquia.md)).
5. Dataset externo con **inducción de estrés** (UBFC-Phys / SWELL-KW) para
   validez externa del endpoint.
6. Análisis de sensibilidad del tamaño de ventana (30/120 s).
7. Validar el umbral SCR y calibrar el SQI con anotación humana.
8. **[x] Factorial familia × tamaño — completado el 2026-12-01.** Cuatro celdas
   (`qwen2.5:7b`/`14b`, `qwen3:8b`/`14b`) con el mismo motor (0.40.6), prompt y
   semilla: 2.835 respuestas por celda, 0 errores de llamada. Resultado: no hay
   efecto general de tamaño, el efecto es **familia × tamaño**
   ([`resultados_jerarquia.md`](resultados_jerarquia.md) §6.1). Lo que sigue
   abierto es la **curva** completa (tres tamaños por familia) y las repeticiones
   en las dos celdas nuevas.
9. **Piloto claims-only (E14) — cerrado (2026-12-08).** 2.058/2.058 llamadas;
   `H_desacopla` sostenida (`S(C0)` 0,737/0,811; `S(C4)` 0,579/0,490), P3
   concluyente en el 14b y estrecho en el 7b. El análisis de redundancia no
   justifica una sensibilidad de redundancia: los claims son diversos y aun así
   no reconstruyen; E15 contrasta el orden de salida. Resultado en
   [`h5_claims_only.md`](h5_claims_only.md) §9.2.
10. **Contraste de orden (E15) — cerrado (2026-12-12).** 1.634/1.634 llamadas;
    P0 mecánico y de manipulación 1.000. En el 7b, 202/840 cambios de lado
    (24,0 %), Δ`bal` +0,049 [−0,001; +0,098] y Δcoherencia +0,052
    [0,031; +0,072], concentrados en `C4`; en el 14b, 16/787 (2,0 %),
    Δ`bal` +0,005 [−0,015; +0,026] y Δcoherencia +0,027 [0,010; +0,044].
    No confirma ni refuta la «racionalización posterior» y no cambia H5.
    Resultado en [`h5_order.md`](h5_order.md) §9.

---

# 7. Mapa de documentos

| Necesitas… | Documento |
|---|---|
| Pregunta de tesis, hipótesis y objetivos | [`hipotesis.md`](hipotesis.md) |
| Cómo evolucionó el experimento (reorientaciones y descartes) | [`evolucion.md`](evolucion.md) |
| Experimento principal, tablas completas e IC | [`resultados_degradacion.md`](resultados_degradacion.md) |
| Preregistro y matriz de degradación | [`experiment_degradation.md`](experiment_degradation.md) |
| Diseño del barrido en el LLM | [`degradacion_llm.md`](degradacion_llm.md) |
| Pipeline de datos y contrato de artefactos | [`ingestion.md`](ingestion.md) |
| SQI: fórmulas y agregación | [`sqi.md`](sqi.md) |
| Diseño de Fase 2 (prompts, esquema, orquestador) | [`fase2_diseno.md`](fase2_diseno.md) |
| Compuerta de consistencia | [`consistencia.md`](consistencia.md) |
| Verificador de claims y certeza | [`claims_h5.md`](claims_h5.md) |
| Split desarrollo/evaluación y fuga corregida | [`split_dev_test.md`](split_dev_test.md) |
| Separabilidad y confusor temporal | [`resolubilidad.md`](resolubilidad.md) |
| Sensibilidad de la firma de H5 (composición, modalidad, P0 y nulo) | [`h5_signature_sensitivity.md`](h5_signature_sensitivity.md) |
| Prompt binario (exploratorio) | [`p2_binario.md`](p2_binario.md) |
| Calibración y conformal (exploratorio) | [`p4_calibracion.md`](p4_calibracion.md) |
| Representación centrada (exploratorio) | [`e12_resultados.md`](e12_resultados.md) |
| Validación externa K-EmoCon | [`p3_kemocon.md`](p3_kemocon.md) |
| Validación externa PhysioNet 2017 | [`p3_physionet.md`](p3_physionet.md) |
| Literatura y oportunidades (E1–E14) | [`literatura_slip.md`](literatura_slip.md) |
| Índice completo de documentación | [`README.md`](README.md) |

Memoria operativa: [`AGENTS.md`](../AGENTS.md),
[`SESSION_STATE.md`](../SESSION_STATE.md), [`CHANGELOG.md`](../CHANGELOG.md).
