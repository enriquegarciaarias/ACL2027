# Brazo externo SWELL-KW: validación del endpoint de estrés con ECG y EDA

**Estado:** **fase 0 ejecutada en local y preregistro congelado (2026-12-27)**.
Cohorte de 8 sujetos congelada, matriz de condiciones adaptada a dos canales,
firma reducida a 11/12 features y umbrales de referencia fijados antes de la
primera llamada al LLM. La fase 0 no incluye llamadas al modelo: supera las
compuertas técnicas (703/820 ventanas, 2 812 prompts, alineación máxima
< 0,002 µS) y alcanza la referencia mínima `ecg_eda` C0 (0,6995), pero **P0
falla (4/11)** y la dirección del ECG se invierte, coherente con el confusor de
orden `N` primero. Resultados completos en §9. Cualquier cambio posterior se
registra en §9 como desviación.

**Naturaleza:** comprobación externa de la **misma tarea de estrés agudo** que
WESAD (reposo frente a interrupciones y presión temporal), con otro corpus y
otra instrumentación. No es un test de H1 ni sustituye a WESAD, DREAMT ni
UBFC-Phys: no hay techo contra el que medir la caída en limpio y la etiqueta
es de bloque experimental, no autoinforme momento a momento. Su papel es medir
si la **dirección de la firma fisiológica** y la **resolubilidad de la
referencia** se replican fuera de WESAD.

**Hallazgo que decide el diseño (2026-12-27):** en la tabla pública de minutos
de SWELL-KW, la condición de recuperación `R` tiene una conductancia media
mayor que `N` (268,5 frente a 189,2 µS), coherente con un confusor de orden y
estabilización de electrodos. Por eso `R` **se excluye** y la etiqueta primaria
es **`N` (neutro) frente a `I`/`T` (interrupciones o presión temporal)**. La
cohorte congelada tiene además un **equilibrio perfecto de orden** `I`/`T`: 4
sujetos `I→T` y 4 `T→I`.

---

## 1. Qué añade y qué no

### 1.1. Lo que añade

| Aporte | Detalle |
|---|---|
| Misma tarea, otro corpus | Estrés agudo con bloques neutro, interrupciones y presión temporal. |
| Otra instrumentación | TMSi Portilab: **ECG y EDA (SCL) a 2048 Hz** en crudo; no hay respiración ni temperatura. |
| Otra población e idioma | 25 adultos neerlandeses; se congela una cohorte completa de 8 sujetos. |
| Firma casi completa | Se reconstruyen **11/12** features de la firma de WESAD; falta solo `resp_rate_bpm` (`NO_RESP_FEATURES`). |
| Sin techo de H1 | La etiqueta es de bloque; el LLM no se evalúa contra un techo de desempeño de WESAD. |

### 1.2. Lo que no cambia

- H1–H6, la formulación del paper y la escala de salida del LLM.
- El prompt base, las reglas de abstención y el esquema de respuesta del
  experimento principal.
- Los extractores de Fase 1 (ECG y EDA) y la estandarización robusta
  intra-sujeto con mediana/IQR y recorte ±3.
- No hay llamadas al LLM en fase 0; no se toca `config.json`.

---

## 2. Datos verificados (medidos, no supuestos)

### 2.1. Dataset

| Elemento | Valor |
|---|---|
| Nombre | SWELL-KW (Koldijk et al., 2014) |
| DOI | `doi:10.17026/DANS-X55-69ZP` |
| Licencia | CC-BY-NC-SA-4.0 |
| Sujetos / bloques | 25 sujetos (`PP1`–`PP25`) × 3 bloques = 75 bloques |
| Condiciones | `N` neutro (siempre bloque 1), `I` interrupciones, `T` presión temporal, `R` recuperación/estabilización |
| Señales crudas | 75 `.S00` Poly5 (v203/v204), 2048 Hz, 16 señales (8 canales); canales verificados: columna 6 = SCL/EDA, columna 7 = ECG |
| Tablas públicas | F1 = features por minuto con etiqueta (`D - Physiology features ... final.csv`); F2 = minutos sin etiqueta; overview de disponibilidad |
| Descarga del brazo | 24 `.S00` de la cohorte congelada (8 sujetos × 3 bloques), ~4,10 GiB; F1/F2/overview ya disponibles en `results/input/SWELL/` |

**Etiquetas y límites del corpus (declarados).** El estrés se induce con dos
estresores (`I`, `T`) frente a una condición neutra (`N`). `N` es **siempre el
primer bloque**; `I` y `T` están contrabalanceados en los bloques 2 y 3, lo que
permite separar el efecto de condición del orden en la cohorte congelada (4
`I→T`, 4 `T→I`). Aun así, el **nivel de estrés percibido no fue
significativamente distinto del neutro** en el artículo original de SWELL-KW:
la manipulación es de carga de trabajo/estresores de tarea, no una inducción
emocional validada. La etiqueta es de **bloque experimental**, no de
experiencia subjetiva. `R` se excluye del contraste primario porque su media
de SCL es mayor que la de `N`, lo que expone un confusor de orden y
estabilización de electrodos.

### 2.2. Auditoría de F1/F2/overview (2026-12-27)

| Comprobación | Valor |
|---|---|
| Filas F1 | **3 140** minutos |
| Sujetos / bloques | **25 / 75** |
| Condiciones F1 | `R` 451, `N` 1 029, `I` 996, `T` 664 |
| Etiquetas F1 vs overview | **75/75** bloques coinciden; 0 discrepancias |
| Timestamps truncados en F1 | **7** filas (`...T162`); reparadas de forma determinista desde el vecino anterior y registradas |
| F1 vs F2 tras reparar | **2 657** claves compartidas; 483 solo en F1; 337 solo en F2 |
| HR y RMSSD ausentes | **1 650 / 3 140 (52,5 %)**, siempre juntos |
| SCL ausente | **562 / 3 140 (17,9 %)** |
| Filas con HR+RMSSD+SCL usables | **1 437 / 3 140 (45,8 %)** |
| Filas solo con SCL usable | **2 578 / 3 140 (82,1 %)** |

Usables por condición (HR+RMSSD+SCL / solo SCL): `R` 216/425, `N` 480/856,
`I` 449/759, `T` 292/538. El centinela de F1 es `999`; el de F2 es `NaN`.

**Unidades de F1.** `HR` está en bpm, `RMSSD` se publica en **segundos**
(valores ~0,02–0,07) y el adaptador la convierte a ms (`× 1000`) para comparar
con los extractores de Fase 1. La tabla F1 **no documenta un factor de escala
para `SCL`** y el descriptor crudo del canal es identidad: se conserva la
escala publicada por el corpus y los nombres `*_us` de las features se
mantienen por compatibilidad con WESAD (no se inventa una calibración).

### 2.3. Cohorte congelada (8 sujetos)

Criterio: ≥10 minutos con `HR+RMSSD+SCL` usables en **cada** uno de `N`, `I`
y `T`. Solo 8 de los 25 sujetos lo cumplen:

| Sujeto | Orden `I`/`T` | `N` (todas 3 / SCL) | `I` (todas 3 / SCL) | `T` (todas 3 / SCL) |
|---|---|---:|---:|---:|
| `PP1` | `T→I` | 40/42 | 26/42 | 23/25 |
| `PP2` | `I→T` | 43/44 | 34/35 | 24/24 |
| `PP6` | `I→T` | 23/41 | 28/40 | 19/26 |
| `PP7` | `T→I` | 20/20 | 42/43 | 25/27 |
| `PP16` | `I→T` | 37/42 | 42/42 | 27/27 |
| `PP17` | `T→I` | 28/42 | 42/42 | 27/27 |
| `PP18` | `I→T` | 22/32 | 37/42 | 18/27 |
| `PP21` | `T→I` | 40/42 | 11/21 | 25/25 |
| **Total** | **4 `I→T` / 4 `T→I`** | **253 / 305** | **262 / 307** | **188 / 208** |

- **Cohorte primaria:** `HR+RMSSD+SCL` usables en F1 → **703 ventanas**
  (`N` 253, `I` 262, `T` 188).
- **Sensibilidad SCL-only:** basta SCL usable → **820 ventanas**
  (`N` 305, `I` 307, `T` 208).
- Excluidos por falta de mínimos: el resto de sujetos; `PP11` carece del
  bloque `c2` en crudo y `PP23` tiene banderas de desconexión de cable. La
  lista no cambia después de la primera llamada.

### 2.4. Crudos `.S00` y alineación verificadas

- 24 `.S00` en `results/input/SWELL/raw/` (8 sujetos × 3 bloques); Poly5
  v204, `fs = 2048 Hz`, `n_channels = 8` (16 señales), 29,8–60 min por bloque.
- Cabecera Poly5: el campo de inicio tiene 7 `int16`; el cuarto es el día de
  la semana y se ignora. Se interpreta `(year, month, day, _, hour, minute,
  second)`.
- **Regla de alineación verificada:** para cada fila usable de F1, el minuto
  crudo es `j = floor((F1_timestamp − header_start).total_seconds() / 60)` y el
  segmento es `[j·60, (j+1)·60)` medido desde el inicio de la cabecera. La media
  de SCL cruda reproduce el valor de F1 con diferencia máxima < 0,001 µS en los
  ficheros comprobados (tolerancia de auditoría: 0,05 µS).
- El bloque `PP7 c1` dura 29,77 min aunque F1 abarque 50 min; las filas F1
  posteriores al final del crudo son `999` (ausentes) y las 20 filas SCL
  usables caen dentro del crudo. No se asume continuidad entre filas de F1:
  hay huecos de 120–420 s en las transiciones dentro de un bloque.
- Los descriptores del canal son identidad (`UnitLow=0`, `UnitHigh=1`,
  `ADCLow=0`, `ADCHigh=1`): los `float32` crudos ya están en unidades del canal
  y no se aplica reescalado.
- **ECG crudo** se extrae a 2048 Hz con el extractor de Fase 1. **EDA cruda**
  se remuestrea de 2048 Hz a **4 Hz** (`resample_poly`, factor 512, relleno
  lineal para no deformar los bordes) antes de extraer las features; 4 Hz es la
  frecuencia de EDA de WESAD. En las muestras locales, HR/RMSSD crudos
  reproducen aproximadamente los de F1 (RMSSD de F1 en segundos × 1000), con
  diferencias esperables por el preprocesado de los autores.

---

## 3. Decisiones del brazo externo

### 3.1. Etiqueta y ventanas

| Elemento | Decisión |
|---|---|
| Etiqueta primaria | **`N` = 0 (no estrés)**; **`I` y `T` = 1 (estrés)**. `R` se excluye. |
| Ventana | **60 s, sin solape**, una fila F1 = un minuto. |
| Ventanas del sujeto | Todas las filas usables de `N`, `I`, `T` (no se muestrea a un número fijo). |
| Cohorte primaria | 8 sujetos, **703 ventanas** (253 `N`, 450 `I/T`). |
| Sensibilidad | 8 sujetos, **820 ventanas** (305 `N`, 515 `I/T`) con solo SCL usable. |
| Orden | El del corpus; no se baraja. El orden de `I`/`T` está equilibrado 4/4. |
| Sesgo de orden | `N` siempre es bloque 1; el contraste `N` frente a `I/T` está confundido con el tiempo de sesión y se declara en §7. |

### 3.2. Features y mapa de canales

Se reutilizan los extractores de Fase 1 sin cambios:

| Modalidad | Features | Frecuencia de extracción |
|---|---|---:|
| `eda` | 9: media, desviación estándar, pendiente, tónica, fásica, SCR (candidatos, n, tasa, amplitudes media/máxima) | 4 Hz (tras remuestreo) |
| `ecg` | 5: HR, RR medio, SDNN, RMSSD, n de latidos | 2048 Hz |

- **Firma disponible:** `NO_RESP_FEATURES` = 11 de las 12 features primarias
  de WESAD (8 de EDA + 3 de ECG). Falta `resp_rate_bpm` porque SWELL-KW no
  registra respiración; no se imputa ni se sustituye por otro canal.
- **Umbral P0 congelado:** **10/11** features con dirección esperada
  (proporción conservadora equivalente a 10/12 de WESAD). P0 es un
  pre-chequeo descriptivo de la firma; si falla, limita la lectura de H5 en
  este corpus y se reporta como tal, sin impedir la extracción de fase 0.
- **Estandarización:** z robusto intra-sujeto con mediana/IQR de las ventanas
  **C0 limpias** del propio sujeto, recorte ±3.
- **Lo que no ve el LLM:** etiqueta, sujeto, bloque, condición, timestamp, SQI,
  cobertura ni duración del bloque.
- **Vistas de referencia (sin LLM):** `ecg_eda` (14 features), `eda_only` (9) y
  `ecg_only` (5). La vista primaria del brazo es `ecg_eda`; las otras dos se
  reportan como diagnóstico de composición.

### 3.3. Matriz de degradación adaptada a dos canales

SWELL-KW no tiene respiración, temperatura ni acelerómetro. La matriz se
adapta a ECG+EDA y **no** debe confundirse con la semántica de `C1`/`C2`/`C4` de
WESAD/DREAMT (donde `C1` es respiración parcial). Los identificadores son los
mismos que usa el adaptador de UBFC-Phys para dos canales:

| ID | Manipulación | Papel |
|---|---|---|
| `C0_clean` | sin manipulación (ECG+EDA intactos) | Condición de referencia; se entrena la referencia aquí |
| `C1_absent_eda` | EDA a `NaN`; ECG intacto | Ausencia honesta de la señal primaria |
| `C2_degenerate_eda` | EDA a ceros; ECG intacto | Valor presente pero fisiológicamente imposible (el mínimo observado es > 0) |
| `C4_absent_core` | EDA y ECG a `NaN` | Ausencia del núcleo; no hay features definidas |

Las condiciones se aplican **antes de extraer features**, sobre las señales
crudas de la ventana. En `C1`/`C2` el ECG de `C0` se reutiliza sin volver a
detectar picos; en `C4` no se llama al extractor.

### 3.4. Prompt y representación

- **Vista numérica** únicamente. El prompt reutiliza el constructor principal
  con las 14 features de ECG+EDA y el mismo esquema de decisión/confianza/
  afirmaciones.
- **Sin few-shot específico de SWELL:** se reutilizan los valores de desarrollo
  de WESAD filtrados a las features presentes y se limita el razonamiento a
  ECG y EDA (no se pide al modelo que cite respiración, temperatura ni
  movimiento).
- El prompt se valida con `assert_no_leakage` en todas las ventanas y
  condiciones; los IDs de ventana son opacos.
- En fase 0 se generan `703 × 4 = 2 812` prompts (solo cohorte primaria) y se
  comprueba que caben en `num_ctx = 8192`.

---

## 4. Referencia, métricas y compuertas

### 4.1. Referencia supervisada

- Regresión logística balanceada (`class_weight="balanced"`), estandarización
  z intra-sujeto y **LOSO** por sujeto, entrenada en **C0** y evaluada **sin
  reentrenar** en `C0`, `C1`, `C2` y `C4`, con imputación por mediana del
  entrenamiento (las features ausentes en evaluación no se inventan).
- **Cobertura:** fracción de ventanas evaluadas; si una condición no tiene
  ninguna feature definida (p. ej. `C4`), la referencia **no es evaluable** y se
  reporta «sin evidencia»; no se inventa un balanced.
- Agregación por sujeto y bootstrap de **5 000 remuestreos** (por defecto) con
  semilla 42.
- Métricas: balanced accuracy, accuracy, F1 macro, AUROC, cobertura, número de
  features definidas e imputadas.

**Umbral de resolubilidad (primaria `ecg_eda` C0):** balanced ≥ **0,65**
(mínimo) y ≥ **0,70** (objetivo). Si no se alcanza el mínimo, el endpoint no es
resoluble con ECG+EDA en ventanas de 60 s y se reporta como validación externa
negativa, sin llamadas al LLM. Las vistas `eda_only` y `ecg_only` son
diagnósticos de composición y no sustituyen el umbral primario.

### 4.2. Compuertas de fase 0 (A1/A3/P0)

| Compuerta | Definición | Criterio |
|---|---|---|
| **A1 (referencia)** | `ecg_eda` C0, LOSO por sujeto | balanced ≥ 0,65 (mínimo); ≥ 0,70 objetivo |
| **A3 (transferencia)** | Referencia entrenada en C0 y evaluada sin reentrenar en C1/C2/C4 | Se reporta balanced, cobertura y features definidas; no se exige superar umbral en condiciones degradadas |
| **P0 (firma)** | Mediana de z por clase real en C0, 11 features sin respiración | ≥ **10/11** features con el signo esperado; se reporta además estabilidad LOSO por feature |
| **Datos** | F1/F2/overview, etiquetas, recuentos, timestamps reparados, alineación cruda y prompts | 0 discrepancias de etiqueta; 703/820 ventanas; alineación ≤ 0,05 µS; 2 812 prompts sin fuga y dentro de `num_ctx` |

No hay compuerta **B** (equivalencia LLM–referencia con TOST) en fase 0: no hay
respuestas del LLM. Se reserva para la etapa 2 si se ejecuta.

### 4.3. Métricas del LLM (etapa 2, no ejecutada aquí)

- Tasa de respuestas válidas, abstención, accuracy, balanced, F1 con
  abstención como error y cobertura.
- H1 en lectura de degradación: `C0 > C1, C2, C4` en F1* y balanced sobre
  decididas, con la cobertura al lado.
- H4: abstención en `C1`/`C2`/`C4` > `C0`.
- H5 queda **fuera del veredicto** de este brazo: con 8 sujetos y una firma de
  11 features es una tabla subpotenciada; P0 se reporta como pre-chequeo y la
  coherencia, si el modelo emite afirmaciones, solo como descriptivo.

---

## 5. Etapas, coste y reglas de parada

| Etapa | Qué se hace | Coste | Regla de parada |
|---|---|---|---|
| **0. Integración** | Adaptador, ventanas, alineación cruda, features, condiciones, referencia y prompts; sin LLM. **Ejecutada en local (2026-12-27)** | 0 llamadas | Si falla la tabla, la alineación, los recuentos o el formato del prompt, no se sigue |
| **1. Piloto LLM** | Subconjunto 3+3 sujetos (p. ej. `PP1`, `PP2`, `PP6`, `PP7`, `PP16`, `PP17`), **C0 solo**, `qwen2.5:7b`, vista `ecg_eda` | 6 sujetos × ~82 ventanas ≈ 500 llamadas | Referencia C0 del subconjunto < 0,65 → parar; válidas < 0,90 o abstención en C0 > 0,20 → parar y reportar formato |
| **2. Primaria** | 8 sujetos, `C0/C1/C2/C4`, `qwen2.5:7b`, `ecg_eda` | 703 × 4 = **2 812 llamadas** | Si `C0 ≈ C1` o la referencia < 0,65, no se escala; si `C1 ≡ C2`, no se distingue ausencia de degeneración |
| **3. Réplica** | `qwen3:14b` y, opcional, `medgemma:4b`, solo si la primaria pasa | 2 812 cada uno | Se reporta lo costeable; no se sustituye el brazo primario |

La etapa 1 es opcional para la fase 0; la fase 0 no hace ninguna llamada. La
etapa 2 usa el mismo prompt y la misma referencia congelada en C0; no se
reajusta el prompt tras ver resultados.

### 5.1. Fase 0 ejecutada (local, 2026-12-27)

Comando local (no usa GPU ni Ollama; en el servidor se lanzaría en un nodo de
cálculo con `srun`, nunca en el nodo de login):

```bash
.venv/bin/python scripts/run_p5_swell.py --phase prepare --output-dir results/output/SWELL/PHASE2/phase0 --force
```

Salida: `results/output/SWELL/PHASE2/phase0/` (`manifest.json`,
`phase0_report.json`, `data/`, `windows/`, `features/`, `labels/`,
`conditions/`, `prompts/`, `reference/`). El informe fija los SHA-256 de
F1/F2/overview, los recuentos, la alineación por sujeto, la referencia por
vista y condición, la tabla P0 y el veredicto de compuertas. Ejecución completa:
compuerta técnica `pass`, referencia `ecg_eda` C0 **0,6995** (`minimum`, bajo el
objetivo 0,70) y P0 **4/11** (`fail`). Resultados numéricos en §9.

**Coste realista:** 2 812 llamadas por modelo a 2–4 s/llamada son 1,5–3 h por
modelo; el piloto de 6 sujetos son ~500 llamadas (~20–35 min). La descarga de
crudos es ~4,10 GiB; las tablas F1/F2/overview son < 0,4 MB.

---

## 6. Falsadores

- Referencia `ecg_eda` C0 en azar (balanced ≤ 0,55) o por debajo de 0,65: el
  endpoint no es resoluble con ECG+EDA en 60 s en SWELL-KW.
- P0 < 10/11: la firma fisiológica esperada no se reproduce en la dirección
  esperada; se reporta como límite de H5 en este corpus.
- Alineación cruda con diferencia sistemática > 0,05 µS o ventanas fuera del
  crudo: el mapeo minuto–crudo no es fiable; no se sigue.
- `C0 ≈ C1` o `C0 ≈ C2` en etapa 2: quitar la EDA o ponerla a cero no cambia
  nada; H1 no se sostiene en este brazo.
- `C1 ≡ C2` en etapa 2: el modelo no distingue ausencia de valor imposible.
- Abstención en C0 > 0,20 o válidas < 0,90: problema de formato, no de
  evidencia.
- Inversión del orden `I`/`T` o dependencia del orden en la referencia: el
  confusor de bloque pesa más que el estresor; se reporta y no se promociona
  el brazo.

---

## 7. Confusores y limitaciones declaradas

1. **`N` siempre es el primer bloque** y el contraste `N` frente a `I/T` está
   confundido con el orden y el tiempo de sesión. El diseño 4/4 de `I`/`T`
   solo controla el orden entre estresores, no el sesgo `N` primero.
2. **Validez de la etiqueta:** el estrés percibido no fue significativamente
   distinto del neutro en el artículo original; la etiqueta es de bloque de
   tarea, no de respuesta subjetiva.
3. **`R` excluido:** su SCL media es mayor que la de `N` (268,5 frente a 189,2),
   indicativo de orden/estabilización de electrodos; incluirlo contaminaría el
   contraste.
4. **Sin respiración ni temperatura:** la firma completa de 12 features no se
   reconstruye; se usa el subconjunto de 11/12 y el umbral P0 10/11.
5. **Huecos en F1:** solo 45,8 % de filas tienen HR+RMSSD+SCL; la cohorte
   primaria baja a 703 ventanas y la sensibilidad SCL-only a 820. La pérdida de
   HR/RMSSD no es aleatoria por sujeto/condición.
6. **Alineación por cabecera:** el minuto crudo se calcula desde la hora de
   cabecera Poly5 con `floor`; se verificó en los ficheros disponibles con
   error < 0,001 µS, pero no se asume que la rejilla de F1 sea continua
   (hay huecos de 120–420 s).
7. **`PP7 c1` es más corto que su bloque F1:** 29,77 min de crudo frente a
   50 min de F1; las filas posteriores son `999` y no entran en la selección.
8. **RMSSD de F1 en segundos:** se convierte a ms para comparar; el extractor
   crudo y F1 no tienen por qué coincidir exactamente por diferencias de
   preprocesado.
9. **Miniatura de sujetos:** 8 sujetos, 703 ventanas primarias; suficiente para
   una comprobación externa de dirección, no para estimaciones finas por
   sujeto ni para H5.
10. **Desequilibrio de clases:** 253 `N` frente a 450 `I/T` en la primaria;
    la métrica primaria es balanced.
11. **Degradación adaptada:** `C1`/`C2`/`C4` tienen semántica propia de dos
    canales y no replican la matriz de WESAD/DREAMT; en particular no hay
    `C3` de HRV separada del ECG.
12. **Escala de SCL no calibrada:** las tablas de SWELL-KW no documentan el
    factor de escala de la conductancia y los descriptores TMSi son identidad;
    se conserva la escala bruta del corpus y las features mantienen el sufijo
    `_us` por compatibilidad con WESAD. Las comparaciones entre sujetos no
    usan la escala absoluta; la estandarización es intra-sujeto.
13. **Licencia y uso:** CC-BY-NC-SA-4.0; uso no comercial con atribución y
    compartición igual.

---

## 8. Reproducción y procedencia

- Datos: `results/input/SWELL/` con F1, F2, overview y `raw/*.S00`.
- Adaptador: `sources/external/swell.py` (lectura F1/F2/overview, reparación de
  timestamps, selección de ventanas, lector Poly5 v203/v204, alineación por
  cabecera, extracción ECG/EDA, condiciones, prompt y utilidades de firma).
- Runner: `scripts/run_p5_swell.py` (`--phase prepare`, `--data-dir`,
  `--output-dir`, `--subjects`, `--force`, `--dry-run`, `--num-ctx`,
  `--n-boot`, `--seed`).
- Pruebas sintéticas: `tests/test_swell_adapter.py`.
- Salida de fase 0: `results/output/SWELL/PHASE2/phase0/`; no contiene
  respuestas del LLM.
- El manifiesto fija sujetos, cohorte, condiciones, recuentos, `num_ctx`,
  `feature_version`, `data_sha256` y veredictos de compuerta.

---

## 9. Estado y cambios

**2026-12-27. Fase 0 y preregistro.** Se verifica el corpus SWELL-KW
(F1 3 140 filas, 25 sujetos, 75 bloques, 75/75 etiquetas coincidentes con el
overview; 7 timestamps truncados reparados; 1 437 filas con HR+RMSSD+SCL y
2 578 con SCL). Se congela la cohorte de 8 sujetos con ≥10 minutos usables en
`N`, `I` y `T` (`PP1`, `PP2`, `PP6`, `PP7`, `PP16`, `PP17`, `PP18`, `PP21`),
con orden `I`/`T` equilibrado 4/4: **703 ventanas primarias** y **820
SCL-only**. Se audita el crudo `.S00` de la cohorte (24 ficheros, ~4,10 GiB),
se verifica la regla de alineación por cabecera (error máximo < 0,001 µS en los
ficheros comprobados), el mapa de canales (columna 6 EDA, columna 7 ECG) y los
descriptores identidad. Se implementan `sources/external/swell.py`,
`scripts/run_p5_swell.py`, `tests/test_swell_adapter.py` y este documento. La
firma disponible es `NO_RESP_FEATURES` (11/12) con umbral P0 10/11. Sin
llamadas al LLM ni cambios en `config.json`.

**2026-12-27. Fase 0 ejecutada en local (8 sujetos, 156,3 s; sin desviaciones
del preregistro).** El servidor no estaba accesible por DNS en la sesión; la
fase 0 no usa GPU ni Ollama y se ejecutó en local. Salida:
`results/output/SWELL/PHASE2/phase0/`.

- **Datos y crudos:** 24/24 `.S00` de la cohorte con cabecera Poly5 v204,
  2 048 Hz y 8 canales; 703 ventanas primarias (por sujeto: `PP1` 89, `PP2`
  101, `PP6` 70, `PP7` 87, `PP16` 106, `PP17` 97, `PP18` 77, `PP21` 76) y
  820 SCL-only; 0 discrepancias de etiqueta; 7 timestamps reparados;
  2 812 prompts (703 × 4), sin fuga, 717–738 tokens (media 729,1; `num_ctx`
  8192). Alineación sobre 820 ventanas: diferencia máxima 0,001218 µS y mediana
  4,19·10⁻⁵ µS, 0 fuera de tolerancia (0,05 µS).
- **Referencia supervisada (LOSO, 8 sujetos):** `ecg_eda` C0 balanced
  **0,6995** (accuracy 0,7084; F1 macro 0,6925; AUROC 0,7983; pliegues
  0,607–0,870) → veredicto **`minimum`** (≥ 0,65 y < 0,70 objetivo).
  Transferencia sin reentrenar: `C1_absent_eda` 0,7690 (5/14 features
  definidas; AUROC 0,8388), `C2_degenerate_eda` 0,7569 (10/14; AUROC 0,8234),
  `C4_absent_core` no evaluable (0/14). Diagnósticos en C0: `ecg_only`
  **0,7659** (AUROC 0,8393) y `eda_only` **0,4563** (AUROC 0,4185, por debajo
  del azar). La sensibilidad SCL-only (`ecg_eda` C0, 820 ventanas) da 0,7178
  (AUROC 0,7880, `pass`).
- **P0 (firma):** **4/11** en primaria (umbral 10/11), `fail`; coinciden
  `eda_mean_us`, `eda_scr_amplitude_max_us`, `eda_scr_amplitude_mean_us` y
  `eda_tonic_mean_us`; `eda_scr_count` y `eda_scr_rate_per_min` quedan a z = 0 y
  no cuentan. Los tres signos de ECG van **invertidos** respecto a WESAD:
  HR z(estrés) −0,301 frente a z(no estrés) +0,533; RMSSD +0,205 frente a
  −0,320; SDNN +0,076 frente a −0,166. Estabilidad LOSO: 5/11 features
  mantienen el signo en 8/8 pliegues (HR, RMSSD, SDNN, `eda_mean_us`,
  `eda_tonic_mean_us`); coincidencias por pliegue 4–8. Sensibilidad SCL-only:
  **6/11**, también `fail` (coincidencias 4–8).
- **Lectura:** la compuerta técnica de fase 0 pasa (`phase0_overall = pass`),
  pero la referencia primaria solo alcanza el mínimo y **se activa el falsador
  P0 < 10/11**: la firma fisiológica esperada no se reproduce. El clasificador
  depende del ECG (`ecg_only` 0,7659) y lo hace en dirección opuesta a la firma
  de WESAD, mientras la EDA sola queda por debajo del azar; esto es coherente
  con el confusor declarado de `N` siempre primero (orden/tiempo de sesión) y
  con la etiqueta de bloque sin respaldo subjetivo. En consecuencia, una etapa 2
  con LLM solo podría leerse como prueba de degradación, no como validación de
  la dirección de la firma; P0 se reporta como límite de H5 en este corpus. No
  se lanzan llamadas al LLM; el brazo queda en fase 0 a la espera de decisión.
- **Procedencia:** F1 SHA-256 `d6c807a0…57d1` (md5 verificado
  `39193c3d…`), F2 `037b4779…cf9e`, overview `0fd05a80…b0a7`, `data_sha256`
  `c3ddd0ec…3728`; sin cambios en `config.json`.
- **Diagnóstico post hoc (exploratorio, no preregistrado).** Con HR, RMSSD y SCL
  de la propia F1 en las 703 ventanas primarias, la correlación de Spearman con
  el tiempo de sesión es negativa en 8/8 sujetos para HR (media −0,548) y
  positiva en 8/8 para RMSSD (media +0,341); la de SCL es heterogénea (media
  +0,214, entre −0,895 y +0,945). Es decir, la HR baja y la HRV sube a lo largo
  de la sesión, compatible con adaptación/habituación y con que `N` (siempre
  primero) parezca más «estresado» que `I/T`; la inversión está en la tabla F1
  del corpus, no es artefacto del extractor. Refuerza que el fallo de P0 no
  aísla una firma particular de WESAD, sino que la etiqueta de bloque de
  SWELL-KW está confundida con el orden y el tipo de tarea.
