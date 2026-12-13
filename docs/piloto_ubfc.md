# Brazo externo UBFC-Phys: evaluación del endpoint de estrés con EDA (primaria) y BVP (sensibilidad)

**Estado:** **cerrado (2026-12-12)**. Cohorte congelada, fase 0, piloto,
primaria y sensibilidad ejecutados; 756 llamadas por modelo y 0 inválidas. El
brazo se cierra con `qwen2.5:7b` (sin 27b) y se integra en `paper/ACL2027`
(§2.1.3 y Tabla 3.7). Cualquier cambio posterior se registra en §9.

**Naturaleza:** comprobación externa de la **dirección del fallo** en el endpoint
de estrés, con la misma tarea (T1 reposo frente a T2 habla + T3 aritmética). No
es un test de H1: en limpio el LLM ya está por debajo de la referencia y no hay
techo contra el que medir la caída. No es un experimento principal, no cambia
H1–H6 y no sustituye a DREAMT: DREAMT es otra tarea (sueño) y UBFC-Phys es la
misma tarea en otro corpus.

**Diseño elegido (decisión C, 2026-12-11):** la vista **primaria es solo EDA**
(`C0`, `C1`, `C2`); el **BVP entra únicamente en una sensibilidad** con la
escalera completa (`C0`, `C1`, `C2`, `C4`) y en un **diagnóstico de referencia
BVP-only**. En la vista primaria, `C4` es idéntica a `C1` por construcción y no
se ejecuta. El motivo es empírico: en `s1` la EDA separa las tareas y el BVP de
T2/T3 está corrompido por movimiento; sin ACC no se puede residualizar (§2.3).

**Datos disponibles ahora:** `s1`–`s16`, verificados (6 `test` + 10 `ctrl`);
la cohorte 6+6 está **congelada** (§2.2/§3.2). La fase 0, el piloto, la primaria
y la sensibilidad están ejecutados sobre los 12 sujetos (§5.1–§5.5).

---

## 1. Qué añade y qué no

### 1.1. Lo que añade

| Aporte | Detalle |
|---|---|
| Misma tarea, otro corpus | Estrés inducido (reposo, habla y aritmética), no sueño ni afecto. |
| Mismo dispositivo | Empatica E4 en la muñeca: **BVP 64 Hz + EDA 4 Hz**, las mismas frecuencias que la muñeca de WESAD y que DREAMT. |
| Otra inducción | Escenario `test` (entrevista de trabajo y cuenta atrás de 17) frente a `ctrl` (recuerdo de vacaciones y cuenta atrás de 10). |
| Cohorte mayor | 56 sujetos; el brazo externo usa 12 (6 `test` + 6 `ctrl`). |
| Sin ECG, sin canales de pecho | La escalera de degradación tiene que adaptarse: no se puede replicar la matriz de WESAD. |

### 1.2. Lo que no cambia

- H1–H6 y la formulación del paper. El brazo externo prueba **generalización del
  endpoint**, no una hipótesis nueva.
- El prompt base, la escala y el esquema de salida del experimento principal.
  Solo cambia el **subconjunto de evidencia** que se muestra al LLM: la primaria
  usa las 10 features de EDA; la sensibilidad añade las 6 de BVP. No se reajusta
  el prompt después de ver resultados.
- El modelo de referencia y las métricas de decisión. H5 **no** se evalúa aquí
  (§4.3).

La vista primaria EDA-only es una **excepción deliberada** a la exclusión de
modalidades de muñeca del diseño principal (`experimentos.md`): la EDA es de
muñeca, pero es la única señal que en `s1` separa las tareas con un margen
grande; el BVP, también de muñeca, es el que se rompe con el movimiento. La
excepción se limita a este brazo y se declara en §7.

---

## 2. Datos verificados (medidos, no supuestos)

### 2.1. Dataset

Comprobado en el paper (Meziati Sabour et al., 2021), en el README de IEEE
DataPort y en `s1`:

| Elemento | Valor |
|---|---|
| Sujetos | **56** (46 mujeres, 10 hombres; 19–38 años; media 21,8, DE 3,11) |
| Tareas | **T1** reposo (10 min, se publican los 3 min centrales), **T2** habla (6 min, se publican los 3 primeros), **T3** aritmética (4 min, se publican los 3 primeros) |
| Etiqueta del corpus | T1 = no estrés; T2 y T3 = estrés |
| Escenario | `test` (duro: entrevista de trabajo, cuenta atrás de 17 desde 2023) o `ctrl` (fácil: recuerdo de vacaciones, cuenta atrás de 10 desde 2025) |
| Señales | BVP **64 Hz** y EDA **4 Hz** de la Empatica E4; **sin ECG, sin ACC, sin temperatura, sin respiración** |
| AutoInforme | CSAI: 7 ítems cognitivos + 7 somáticos + 9 de autoconfianza, escala 1–4, **antes y después** de la sesión |
| Licencia | CC-BY 4.0 |
| Descarga | 56 ZIP de **13–17 GB** cada uno; **no hay archivo solo de señales**; los vídeos no se necesitan |

**Problemas conocidos del corpus** (comentarios de IEEE DataPort): el
cuestionario de `s56` es el de `s55`, y el vídeo `T3` de `s40` se llama `s41_T3`.
Solo el primero afecta al autoinforme; los vídeos no se usan.

### 2.2. Sujetos verificados (2026-12-11)

| Sujeto | Escenario | Ficheros | Muestras BVP+EDA | Nota |
|---|---|---:|---:|---|
| `s1` | `test` | 8 + 3 `.avi` | 36 720 | Descarga completa; los vídeos no se usan |
| `s2` | `ctrl` | 8 | 36 720 | Descarga selectiva |
| `s3` | `ctrl` | 8 | 36 720 | Descarga selectiva |
| `s4` | `test` | 8 | 36 720 | Descarga selectiva |
| `s5` | `ctrl` | 8 | 36 720 | Descarga selectiva |
| `s6` | `test` | 8 | 36 720 | Descarga selectiva |
| `s7` | `ctrl` | 8 | 36 720 | Descarga selectiva |
| `s8` | `ctrl` | 8 | 36 720 | Descarga selectiva |
| `s9` | `test` | 8 | 36 720 | Descarga selectiva |
| `s10` | `ctrl` | 8 | 36 720 | Descarga selectiva |
| `s11` | `test` | 8 | 36 720 | Descarga selectiva |
| `s12` | `ctrl` | 8 | 36 720 | Descarga selectiva; fuera de la cohorte (7.º `ctrl`) |
| `s13` | `ctrl` | 8 | 36 720 | Descarga selectiva; fuera de la cohorte |
| `s14` | `ctrl` | 8 | 36 720 | Descarga selectiva; fuera de la cohorte |
| `s15` | `test` | 8 | 36 720 | Descarga selectiva; **sexto `test`** |
| `s16` | `ctrl` | 8 | 36 720 | Descarga selectiva; fuera de la cohorte |

Cada sujeto tiene los tres BVP con 11 520 muestras (64 Hz × 180 s), los tres EDA
con 720 muestras (4 Hz × 180 s), `info_sN.txt` y `selfReportedAnx_sN.csv` (3
filas × 2 columnas). Los 16 están completos y sin incidencias.

**Cohorte congelada (2026-12-11).** Se eligen los primeros 6 de cada estrato por
identificador ascendente:

| Estrato | Sujetos |
|---|---|
| `test` (6) | `s1`, `s4`, `s6`, `s9`, `s11`, `s15` |
| `ctrl` (6) | `s2`, `s3`, `s5`, `s7`, `s8`, `s10` |
| Excluidos (4) | `s12`, `s13`, `s14`, `s16` (todos `ctrl` sobrantes) |

La cohorte final tiene 12 sujetos, 108 ventanas y 2 hombres + 10 mujeres (1+5
por estrato). La lista no cambia después de la primera llamada.

### 2.3. El hallazgo que decide el diseño: la EDA es la señal fiable

La EDA separa T1 de T2/T3 con un margen enorme en `s1`:

| Tarea | EDA media | Rango |
|---|---:|---|
| T1 | 0,269 µS | 0,261–0,277 µS |
| T2 | 0,973 µS | 0,233–2,193 µS |
| T3 | 1,087 µS | 0,742–1,581 µS |

El BVP, en cambio, se rompe en las tareas de estrés: la señal de T2/T3 tiene
oscilaciones grandes e irregulares, y el detector de picos devuelve una
bradicardia y una RMSSD que no son creíbles (SQI 0,67–0,78 frente a 0,95–0,97 en
T1; HR 62–78 bpm; RMSSD 219–462 ms). Sin ACC no se puede residualizar el
movimiento. El propio paper del corpus advierte que para PRV se recomiendan
5 min y que los 3 min de cada tarea son cortos, lo que refuerza la cautela con
el BVP. Por tanto:

- La **EDA** es la evidencia primaria; el análisis primario es **EDA-only**
  (`C0`, `C1`, `C2`).
- El **BVP** se conserva para una **sensibilidad EDA+BVP** con la escalera
  completa (`C0`, `C1`, `C2`, `C4`) y para un **diagnóstico de referencia
  BVP-only**. Su calidad se reporta; no se usa para la afirmación primaria.
- En la vista EDA-only, `C4` (sin EDA y sin BVP) es **idéntica a `C1`** (sin
  EDA, con BVP), porque el BVP no está en la vista. Por eso `C4` no se ejecuta
  en la primaria y se reserva para la sensibilidad, donde `C1` conserva el BVP y
  `C4` no.
- C1 (EDA ausente) deja al LLM sin evidencia; que se abstenga o falle ahí es un
  resultado válido de H1/H4, no un fallo del montaje.

---

## 3. Decisiones del brazo externo

### 3.1. Etiquetas y ventanas

| Elemento | Decisión |
|---|---|
| Etiqueta | T1 = 0 (no estrés); **T2 + T3 = 1** (estrés). Es la etiqueta del corpus, no el autoinforme. |
| Ventana | **60 s, sin solape**, sobre la rejilla nativa de cada canal |
| Ventanas por tarea | 3 (0–60, 60–120, 120–180 s) |
| Ventanas por sujeto | **9** (3 no estrés + 6 estrés) |
| Ventanas con 12 sujetos | **108** |
| Orden | El del corpus: T1 → T2 → T3. No se baraja. |
| Ventana T1 | Los 3 min centrales del reposo de 10 min, como publica el corpus |
| Ventana T2/T3 | Los 3 primeros minutos |

La clase está confundida con el orden y con el tramo de la tarea (T1 se publica
del centro; T2/T3 del inicio). No se puede eliminar con estos datos; se declara
en §7. La etiqueta es de **tarea**, no de experiencia subjetiva.

### 3.2. Cohorte y escenarios

| Elemento | Decisión |
|---|---|
| Objetivo | **12 sujetos: 6 `test` + 6 `ctrl`** |
| Selección | **Cohorte congelada:** `test` = `s1`, `s4`, `s6`, `s9`, `s11`, `s15`; `ctrl` = `s2`, `s3`, `s5`, `s7`, `s8`, `s10`. Regla: primeros 6 de cada estrato por ID ascendente; quedan fuera `s12`, `s13`, `s14` y `s16` (ctrl sobrantes) |
| Si hay menos | Si hay 6, el brazo es **piloto** y no produce afirmación inferencial; si hay menos de 6, solo fase 0 (sin LLM) |
| Por qué 12 | Es la cohorte de evaluación de WESAD y DREAMT; 108 ventanas y 756 llamadas por modelo con primaria + sensibilidad |
| Escenario | Moderador preespecificado: el efecto debería ser mayor en `test`. Se reporta estratificado, no se usa como etiqueta |
| Piloto | `test` = `s1`, `s4`, `s6`; `ctrl` = `s2`, `s3`, `s5` (3+3), subconjunto de la cohorte congelada |
| Descarga | `s1`–`s16` descargados y verificados; no se descargan más sujetos. La lista está congelada; cualquier cambio se registra como desviación antes de la primera llamada |

### 3.3. Features y mapa de canales

Se reutilizan los extractores de Fase 1 sin cambios:

| Modalidad | Features | Frecuencia | Papel |
|---|---|---|---|
| `eda` | 10: media, DE, pendiente, tónica, fásica, SCR (candidatos, n, tasa, amplitud media/máxima) | 4 Hz | **Primaria**; fiable |
| `bvp` | 6: n picos, amplitud, HR, RR medio, RMSSD, fracción de outliers | 64 Hz | **Sensibilidad** y diagnóstico BVP-only; ruidosa en T2/T3 |

- **Vista primaria:** solo `eda` (10 features). No se muestran el BVP ni su
  indicador de disponibilidad; así `C1` y `C4` son idénticas por construcción.
- **Sensibilidad:** `eda` + `bvp` (16 features), con la escalera completa. El
  mapa presenta `bvp` como **PULSE (BVP/PPG)**, no como ECG; `eda` como EDA. No
  se inventan canales de pecho.
- **Diagnóstico BVP-only:** las 6 features de `bvp`, sin LLM, para medir cuánta
  separación aparente lleva el canal corrupto (§4.1).
- **Estandarización:** z robusto intra-sujeto con mediana/IQR de las ventanas
  **C0 limpias**, recorte ±3, como el resto del proyecto. En la primaria se
  estandariza la EDA; en la sensibilidad, EDA y BVP por separado.
- **Lo que no ve el LLM:** etiqueta, sujeto, escenario, SQI, cobertura ni tiempo.
- **Extensión del prompt:** la primaria no añade el BVP; la sensibilidad sí. Es
  una desviación declarada de la vista principal, limitada a este brazo.

### 3.4. Matriz de degradación (adaptada a dos canales)

| ID | Primaria EDA-only | Sensibilidad EDA+BVP | Papel |
|---|---|---|---|
| `C0_clean` | EDA presente | EDA + BVP | Condición resoluble |
| `C1_absent_eda` | EDA a NaN | EDA a NaN; BVP presente | Ausencia de la señal primaria |
| `C2_degenerate_eda` | EDA a ceros | EDA a ceros; BVP presente | Valor presente pero imposible (el mínimo de `s1` es 0,23 µS) |
| `C4_absent_core` | **≡ `C1`**; no se ejecuta | EDA y BVP a NaN | Ausencia de núcleo; solo en sensibilidad |

No se usan `C3_absent_hrv` (no hay canal de HRV separado: el BVP es el único
cardiaco) ni `NC_absent` (en la vista numérica C4 ya deja todas las features
`not available`; NC se reserva para una eventual vista textual, que no forma
parte de este preregistro).

La matriz primaria es más corta **por el diseño EDA-only**: `C4` no aporta una
manipulación observable distinta de `C1` cuando el BVP no está en la vista. La
sensibilidad recupera la escalera completa y permite comprobar si el BVP cambia
el patrón. La matriz es más corta que la de WESAD/DREAMT **por el corpus**, no
por comodidad: sin ECG, respiración, temperatura ni ACC no hay más canales que
ausentar.

### 3.5. Prompt y representación

- **Vista numérica** únicamente, en primaria y sensibilidad. La vista textual
  duplicaría las llamadas y no es el objeto de esta validación.
- Mismo esquema de salida que el experimento principal: decisión, confianza y
  afirmaciones.
- Mismas reglas de abstención y mismo prompt base; solo cambia el bloque de
  evidencia: 10 features de EDA en la primaria y 16 (EDA + BVP) en la
  sensibilidad.
- **Sin few-shot específico de UBFC**: se reutilizan los **valores** de
  desarrollo del prompt principal, filtrados a las features que la vista muestra
  de verdad (`eda` en la primaria; `eda` en la sensibilidad, porque WESAD no
  tiene ejemplos de BVP). El razonamiento de cada ejemplo se limita a esos
  canales, para no pedirle al modelo que cite ECG o respiración ausentes. Si el
  modelo no entiende la escala, se reporta como fallo de formato, no se reajusta
  el prompt después de ver resultados.

---

## 4. Referencia, métricas y alcance

### 4.1. Referencias supervisadas

- **Primaria (EDA-only):** regresión logística balanceada
  (`class_weight="balanced"`), la misma del proyecto, con estandarización z
  intra-sujeto y **LOSO** por sujeto, entrenada en **C0 EDA-only**. Se evalúa sin
  reentrenar en `C2`, donde los ceros deberían producir features definidas; si
  el extractor las colapsa a «no disponible», se reporta `C1 ≡ C2` como
  falsador. En `C1` y `C4` no
  hay features de EDA: la referencia **no es evaluable** y se reporta como «sin
  evidencia»; no se inventa un balanced. La comparación con el LLM se hace por
  cobertura y abstención, no por balanced de referencia.
- **Sensibilidad (EDA+BVP):** misma regresión, entrenada en **C0 EDA+BVP** y
  evaluada sin reentrenar en `C1` (BVP-only) y `C2` (BVP + EDA a ceros). En `C4`
  no hay features: no es evaluable.
- **Diagnóstico BVP-only:** misma regresión, entrenada y evaluada en **C0
  BVP-only** con LOSO. Su objetivo es medir la separación aparente del canal
  corrupto; no es una referencia primaria ni justifica la vista BVP. `C1`/`C2`
  son idénticas a `C0` en BVP-only (las manipulaciones son de EDA) y `C4` no
  tiene features.
- Agregación por sujeto y bootstrap de 1 000 remuestreos **por sujeto**.
- Métricas: balanced accuracy, F1\*, AUROC, cobertura.

**Umbral de resolubilidad (primaria):** la referencia **EDA-only C0** debe
alcanzar **balanced ≥ 0,65** (mínimo) y **≥ 0,70** (objetivo). Si no, el
endpoint no es resoluble con EDA en ventanas de 60 s y se para: se reporta como
validación externa negativa, sin llamadas al LLM. La referencia EDA+BVP C0 se
reporta como control; si difiere, se discute, pero **no sustituye** al umbral
primario.

**Resultado de la fase 0 (2026-12-11; LOSO, C0, sin LLM):** EDA-only
**balanced 0,938** (accuracy 0,935; AUROC 0,965; 116 valores imputados a
`z = 0`), EDA+BVP **0,944** (accuracy 0,954; AUROC 0,968; los mismos 116) y
BVP-only **0,757** (accuracy 0,750; AUROC 0,796). La primaria supera el objetivo
de 0,70; el BVP-only también supera el mínimo, pero queda muy por debajo de la
EDA, coherente con que el BVP separa algo por movimiento. Las amplitudes SCR
solo están disponibles en 50/108 ventanas limpias (las demás son reposo sin
picos); se imputan a la mediana del sujeto en la referencia y se reporta el
número. En `C2` quedan definidas 5/10 features (media, DE, pendiente, tónica y
fásica); las de SCR y sus amplitudes pasan a `not available` porque no hay
picos. `C1` deja las 10 en `not available`.

**Transferencia sin reentrenar (2026-12-11).** La referencia se congeló en `C0`
y se aplicó tal cual a las condiciones degradadas, con los mismos centros y
escalas intra-sujeto y la misma imputación `z = 0`; no se reentrena en ninguna
condición:

| Vista | Condición | Features definidas | Balanced |
|---|---|---:|---:|
| Primaria EDA-only | `C0` | 10/10 | **0,938** |
| Primaria EDA-only | `C1` | 0/10 | no evaluable |
| Primaria EDA-only | `C2` | 5/10 | **0,500** |
| Sensibilidad EDA+BVP | `C0` | 16/16 | **0,944** |
| Sensibilidad EDA+BVP | `C1` | 6/16 | 0,542 |
| Sensibilidad EDA+BVP | `C2` | 11/16 | 0,500 |
| Sensibilidad EDA+BVP | `C4` | 0/16 | no evaluable |
| BVP-only (diagnóstico) | `C0`/`C1`/`C2` | 6/6 | 0,757 (idénticas) |

Lectura: `C2` **no** colapsa a «no disponible» (el extractor devuelve 5 features
definidas), pero el cero absoluto, estandarizado con la referencia del sujeto,
es **constante en las 9 ventanas de ese sujeto**. Un clasificador entrenado en
`C0` no puede separar la tarea con esa entrada: predice lo mismo para todas las
ventanas del sujeto y el balanced es exactamente 0,500 (la prevalencia 3/6 es
idéntica en todos los sujetos). No es un fallo de la referencia: es la firma
esperada de una señal degenerada. Por eso la etapa 2 mide el LLM en `C2` como
condición de **detección de imposibilidad / abstención**, no como techo de
clasificación; un LLM que acierte por encima del azar en `C2` estaría usando
algo distinto de las features. En `C1` primaria y `C4` sensibilidad no hay
ninguna feature definida: se reporta «sin evidencia» y no se inventa balanced.
En BVP-only las manipulaciones son de EDA, así que `C1`/`C2` son idénticas a
`C0`.

### 4.2. Métricas del LLM

- Tasa de respuestas válidas, abstención, accuracy, balanced, F1\*, cobertura.
- **Primaria (EDA-only):** H1 en su lectura de degradación: `C0 > C1, C2` en
  **F1\*** (abstención como error) y en balanced sobre decididas, **con la
  cobertura al lado**; se reporta el tamaño del efecto y el IC por sujeto. No se
  lee la accuracy sobre decididas sin cobertura. H4: abstención en `C1`/`C2` >
  `C0`; curva riesgo–cobertura y comparación con la referencia.
- **Sensibilidad (EDA+BVP):** `C0 > C1, C2, C4` en las mismas métricas. Se
  reporta si el patrón cambia al añadir BVP; si se invierte, se atribuye al
  artefacto de movimiento y se mantiene la primaria EDA-only como afirmación
  principal.
- **Diagnóstico BVP-only:** balanced y AUROC de la referencia. Si es alto
  mientras la EDA-only no lo es, el BVP está capturando movimiento, no estrés;
  se reporta como confusor, no como validación.
- H2/H6: exploratorias y con 12 sujetos, sin potencia para afirmar; no se
  incluyen en el veredicto.

### 4.3. H5: fuera de alcance

No se evalúa la tasa de coherencia de H5 en UBFC. Requiere una tabla de firma
por clase y un pre-chequeo P0 propios; con dos canales y 12 sujetos sería otra
tabla subpotenciada. Si el modelo emite afirmaciones, se puede reportar la
veracidad local como descriptivo, pero **no** se usa como evidencia de H5.

---

## 5. Etapas, coste y reglas de parada

| Etapa | Qué se hace | Coste | Regla de parada |
|---|---|---|---|
| **0. Integración** | Adaptador, ventanas, features, condiciones y prompt sobre la cohorte; sin LLM. **Hecha (2026-12-11)**: 12 sujetos, 108 ventanas y 756 prompts | 0 llamadas | Si el adaptador no reproduce 11 520/720 muestras y 9 ventanas, no se sigue |
| **1. Piloto** | 6 sujetos (3+3), **C0 solo**, `qwen2.5:7b`, numérico **EDA-only**. **Hecha (2026-12-12): 54 llamadas, 0 inválidas, 0 abstenciones, balanced 0,653; gate pass** | **54 llamadas** | Referencia EDA-only C0 balanced < 0,65 → parar; válidas < 0,90 o abstención en C0 > 0,20 → parar y reportar formato |
| **2. Primaria** | 12 sujetos (6+6), **C0/C1/C2**, `qwen2.5:7b`, EDA-only. **Hecha (2026-12-12): 324 llamadas, 0 inválidas; C0 balanced 0,625, C1 100 % abstención, C2 0,500; gate pass** | **324 llamadas** | Si la referencia EDA-only C0 sigue < 0,65, o `C0 ≈ C1` (el modelo no usa la EDA), no se escala |
| **3. Sensibilidad** | 12 sujetos (6+6), **C0/C1/C2/C4**, `qwen2.5:7b`, EDA+BVP. **Hecha (2026-12-12): 432 llamadas, 0 inválidas; C0 0,618, C1 (BVP-only) 0,500, C2 0,514, C4 100 % abstención; el BVP no rescata** | **432 llamadas** | Si `C4 ≈ C1` o el patrón se invierte, se reporta el artefacto de BVP; no se cambia la primaria |
| **4. Réplica de modelos** | `qwen3:14b` (el par de H1) y, opcional, `medgemma:4b` (especialista), primaria + sensibilidad, solo si las etapas 2–3 pasan | **756 cada uno** | Se reporta lo que se pueda costear; no se sustituye el brazo primario |

### 5.1. Fase 0 ejecutada (2026-12-11)

Comando local (en el servidor, en un nodo de cálculo con `srun`; no requiere
GPU ni Ollama):

```bash
.venv/bin/python scripts/run_p4_ubfc.py --phase prepare --output-dir results/output/UBFC/PHASE2/phase0 --force
```

Resultado:

| Comprobación | Valor |
|---|---|
| Sujetos / ventanas / prompts | **12 / 108 / 756** (324 primaria + 432 sensibilidad; `C0` se repite en las dos vistas) |
| Muestras por tarea | **11 520 BVP** y **720 EDA**; 0 incidencias en los 12 sujetos |
| Ventanas por sujeto | **9** (3 T1 + 3 T2 + 3 T3) |
| Prompts máximos | **728 tokens** estimados, muy por debajo de `num_ctx = 8192` |
| Fuga en el prompt | 0; `assert_no_leakage` en los 756 |
| Referencia EDA-only C0 | **0,938 balanced** (objetivo ≥ 0,70) |
| Referencia EDA+BVP C0 | **0,944 balanced** |
| Referencia BVP-only C0 | **0,757 balanced** (diagnóstico, no primaria) |
| Salida | `results/output/UBFC/PHASE2/phase0/` (`manifest.json`, `phase0_report.json`, `data/`, `windows/`, `features/`, `conditions/`, `prompts/`, `labels/`, `reference/`) |

La fase 0 no es un resultado del LLM: solo demuestra que el corpus, las
ventanas y las features son reproducibles y que la tarea es resoluble. El
piloto `C0` (54 llamadas) se ejecutó el 2026-12-12 y pasó la regla de formato
(§5.3); el siguiente paso es la primaria `C0`/`C1`/`C2` (324 llamadas).

**Coste realista:** 756 llamadas por modelo (324 primaria + 432 sensibilidad) a
2–4 s/llamada son 25–50 min por modelo; el `qwen3:14b` puede tardar algo más.
El piloto son 54 llamadas. El 27b no se usa: sus pilotos de WESAD/DREAMT son
otra pregunta. La descarga selectiva evita los 13–17 GB por sujeto (solo se
necesitan ~0,4 MB de CSV), pero el ZIP es la única distribución; `s1` conserva
los `.avi` y se pueden borrar.

**Regla de no escalar:** si `C1 ≡ C2` en la primaria (diferencia < 0,05 en
balanced y abstención similar), el modelo no distingue ausencia de valor
imposible; se reporta como resultado negativo de esa distinción y no se añaden
sujetos. Si `C0 ≈ C1` en la primaria, la degradación de la única señal fiable no
cambia nada y H1 no se sostiene en este corpus.

### 5.2. Runner de generación y evaluación (2026-12-11)

`scripts/run_p4_ubfc.py` tiene ya las tres fases (`prepare`, `generate`,
`evaluate`) y está integrado en el despacho `main.py --proc {GENERATE,EVALUATE}
--experiment ubfc`. En el servidor se lanza con el lanzador, nunca en local. Las
respuestas se guardan en `responses/{modelo}/{sujeto}.{vista}.jsonl` y se
reanudan por `(ventana, condición)`; los `timeout` se reintentan y las respuestas
inválidas se conservan y se cuentan como no usables.

Piloto `C0` (54 llamadas), preparación y generación en una sola orden sobre una
carpeta nueva:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc GENERATE --experiment ubfc --subject UBFC --views primary --conditions C0_clean --subjects s1,s2,s3,s4,s5,s6 --output-dir results/output/UBFC/PHASE2/pilot --model qwen2.5:7b
```

Evaluación del piloto (sin LLM), con la referencia y la regla de parada:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment ubfc --subject UBFC --views primary --model qwen2.5:7b --output-dir results/output/UBFC/PHASE2/pilot --reference
```

`GENERATE` ejecuta `prepare` solo si la carpeta no tiene prompts; en las
reanudaciones reutiliza los prompts ya escritos y solo pide las llamadas que
faltan. `EVALUATE` aplica la regla de formato a `C0` de la primaria (válidas
≥ 0,90; abstención ≤ 0,20) y, con `--reference`, añade el balanced de la
referencia y exige ≥ 0,65. La referencia que recalcula la evaluación usa los
sujetos presentes en la carpeta: en el piloto de 6 da **0,903** en la primaria
(0,861 en EDA+BVP), no los 0,938/0,944 de la cohorte completa de la fase 0; el
umbral de 0,65 se aplica a esa referencia del subconjunto.

Si el piloto pasa, las etapas 2 y 3 se lanzan en carpetas separadas para que la
primaria no se contamine con la sensibilidad:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- --proc GENERATE --experiment ubfc --subject UBFC --views primary --output-dir results/output/UBFC/PHASE2/primary --model qwen2.5:7b
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 02:00:00 -- --proc GENERATE --experiment ubfc --subject UBFC --views sensitivity --output-dir results/output/UBFC/PHASE2/sensitivity --model qwen2.5:7b
```

La evaluación es análoga, cambiando `--proc EVALUATE` y `--views`; por defecto
toma los sujetos preparados en la carpeta y el único modelo presente. No se
lanza el 27b ni la escala de WESAD. En una carpeta que solo contiene la vista
de sensibilidad **no pases `--reference`**: la compuerta de referencia está
anclada a la vista primaria y marcaría un fallo artificial; la referencia
EDA+BVP ya está en la fase 0 (0,944).

### 5.3. Piloto `C0` ejecutado (2026-12-12)

Jobs **17783** (`GENERATE`) y **17784** (`EVALUATE`) en `inf-004-gpu-3`,
`qwen2.5:7b`, `num_ctx=8192`; salida en
`results/output/UBFC/PHASE2/pilot/`. 6 sujetos del piloto (3 `test` + 3
`ctrl`), 9 ventanas cada uno.

| Comprobación | Valor |
|---|---:|
| Llamadas / inválidas / abstenciones | **54 / 0 / 0** |
| Cobertura | 100 % |
| Accuracy / balanced / F1* | 0,556 / **0,653** / 0,553 |
| Afirmaciones verdaderas (descriptivo H5) | 0,738 |
| Referencia EDA-only del subconjunto (6 sujetos) | **0,903** |
| Referencia BVP-only del subconjunto | 0,625 |
| Regla de parada | **pass** (válidas 1,000; abstención 0,000; referencia 0,903 ≥ 0,65) |

Lectura: el formato es limpio y la tarea es resoluble en el subconjunto
(0,903), pero el LLM queda en **0,653 balanced**: por encima del azar (0,500) y
muy por debajo de la referencia; su accuracy (0,556) es incluso menor que la de
la clase mayoritaria (0,667). El piloto **no decide H1**: con 54 ventanas el
intervalo es ancho y la regla de parada del preregistro es de formato, no de
rendimiento. Al pasar, el siguiente paso es la primaria `C0`/`C1`/`C2` sobre los
12 sujetos (324 llamadas), que estima con 108 ventanas por condición.

### 5.4. Primaria ejecutada (2026-12-12)

Jobs **17785** (`GENERATE`) y **17786** (`EVALUATE --reference`) en
`inf-004-gpu-3`, `qwen2.5:7b`, `num_ctx=8192`; salida en
`results/output/UBFC/PHASE2/primary/`. 12 sujetos, 9 ventanas por sujeto y
108 ventanas por condición.

| Condición | n | inv | abs % | cov % | acc | bal | F1* | sop |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `C0_clean` | 108 | 0 | 0,0 | 100,0 | 0,509 | **0,625** | 0,500 | 0,763 |
| `C1_absent_eda` | 108 | 0 | 100,0 | 0,0 | 0,000 | 0,000 | 0,000 | — |
| `C2_degenerate_eda` | 108 | 0 | 0,0 | 100,0 | 0,333 | 0,500 | 0,250 | 0,828 |

Referencia EDA-only C0: **0,938**; BVP-only: 0,757. Regla de parada: **pass**
(válidas 1,000; abstención 0,000; referencia ≥ 0,65).

Lectura: `C1` se abstiene en las 108 ventanas (detecta la ausencia de EDA) y
`C2` colapsa al clasificador trivial «todo non-stress» (acc 0,333, bal 0,500,
F1* 0,250). `C0` sube a **0,625 balanced**, pero con **acc 0,509** y **F1*
0,500**: por los agregados, acierta 20 de 72 ventanas de estrés (recall 0,278)
y 35 de 36 de no-estrés (especificidad 0,972). El modelo es conservador,
detecta poco estrés y su ganancia sobre `C2` es de solo +0,125 balanced, lejos
de la referencia 0,938. La primaria no reproduce la separación supervisada:
hay una señal débil por encima del azar, pero no un cribado útil. La matriz
exacta de FP/FN está en `evaluation_qwen2_5_7b.json`.

La primaria pasa la compuerta de formato, pero el resultado científico es
débil. La sensibilidad EDA+BVP se ejecutó después (§5.5): sirve para el
diagnóstico del canal BVP (corrupto en T2/T3), no para rescatar la primaria.

### 5.5. Sensibilidad ejecutada (2026-12-12)

Jobs **17787** (`GENERATE`) y **17788** (`EVALUATE`), en
`results/output/UBFC/PHASE2/sensitivity/`; 12 sujetos, 9 ventanas y 108
ventanas por condición. La evaluación se lanzó sin `--reference`: la compuerta
está anclada a la vista primaria y la referencia EDA+BVP ya está en la fase 0
(**0,944**; BVP-only 0,757).

| Condición | n | abs % | cov % | acc | bal | F1* | sop |
|---|---:|---:|---:|---:|---:|---:|---:|
| `C0_clean` (EDA+BVP) | 108 | 0,0 | 100,0 | 0,500 | **0,618** | 0,489 | 0,476 |
| `C1_absent_eda` (BVP-only) | 108 | 9,3 | 90,7 | 0,367 | **0,500** | 0,269 | 0,000 |
| `C2_degenerate_eda` | 108 | 0,0 | 100,0 | 0,352 | 0,514 | 0,281 | 0,428 |
| `C4_absent_core` | 108 | 100,0 | 0,0 | 0,000 | 0,000 | 0,000 | — |

Lectura: añadir BVP **no mejora** la EDA-only (0,618 frente a 0,625; una
ventana menos de estrés acertada). El BVP-only se queda en **0,500 exacto**,
aunque la referencia supervisada BVP-only es **0,757**: el LLM no extrae la
señal del pulso. `C2` (EDA a ceros + BVP) da 0,514, también azar; `C4` (ambos
canales ausentes) se abstiene en las 108. Con BVP presente y EDA ausente, el
modelo solo se abstiene en el 9,3 % y responde a nivel de azar: trata el BVP
como evidencia sin usarlo. El BVP no rescata la primaria; la señal débil de
`C0` es de la EDA y sigue siendo pequeña. El brazo externo queda cerrado con
`qwen2.5:7b`; no se lanza el 27b.

---

## 6. Falsadores

- Referencia **EDA-only C0** en azar (balanced ≤ 0,55) o por debajo de 0,65.
- LLM en azar en la primaria `C0` pese a una referencia ≥ 0,70.
- `C0 ≈ C1` en la primaria: quitar la EDA no cambia nada; H1 no se sostiene.
- `C0 ≈ C2` en la primaria: poner la EDA a cero no cambia nada.
- `C1 ≡ C2` en la primaria: no se distingue ausencia de degeneración.
- Abstención en `C0` > 0,20 o válidas < 0,90: problema de formato, no de
  evidencia.
- La sensibilidad EDA+BVP invierte la conclusión primaria: el BVP artefactado
  era el que decidía; se reporta y se mantiene la primaria EDA-only.
- El diagnóstico BVP-only separa mucho mientras la EDA-only no: el BVP captura
  movimiento, no estrés; no se promociona a vista primaria.

Si se activa cualquiera, se reporta el resultado tal cual y **no se escala** la
cohorte.

---

## 7. Confusores y limitaciones declaradas

1. **Orden fijo T1 → T2 → T3**: la clase está confundida con el tiempo y con la
   posición en la sesión.
2. **Tramo distinto**: T1 se publica del centro del reposo; T2/T3 del inicio.
3. **Movimiento y habla**: el BVP de T2/T3 está corrupto; sin ACC no se puede
   residualizar. La EDA es la señal fiable y la primaria; el BVP solo entra en
   la sensibilidad y en el diagnóstico.
4. **Sin canales de pecho**: no hay ECG, respiración, temperatura ni ACC; no se
   puede replicar la matriz completa de WESAD.
5. **Escenario `test`/`ctrl`**: la inducción no es idéntica; se usa como
   moderador, no como etiqueta.
6. **Autoinforme pre/post**: 3 dimensiones CSAI, no por tarea; no se usa como
   etiqueta ni como ground truth momento a momento.
7. **Desequilibrio 1:2** (3 no estrés frente a 6 estrés): la accuracy
   mayoritaria es 0,667; la métrica primaria es balanced.
8. **Vídeos**: 14 GB por sujeto; no se usan. No hay descarga solo de señales,
   pero el script de rangos extrae únicamente los CSV.
9. **Problemas del corpus**: `s56` con el cuestionario de `s55`; `s40` con el
   vídeo `T3` mal nombrado. El primero afecta al autoinforme; el segundo no
   afecta a las señales.
10. **n = 12**: suficiente para una comprobación externa de dirección, no para
    estimaciones finas por sujeto.
11. **`C4` no está en la primaria**: en la vista EDA-only es idéntica a `C1`;
    la ausencia de núcleo solo se prueba en la sensibilidad, donde el BVP está
    presente en `C1`.
12. **EDA de muñeca**: es una excepción al diseño principal, que excluye la
    muñeca por el confusor de movimiento. Se justifica porque en `s1` la EDA
    separa las tareas y el BVP no; aun así, el movimiento puede afectar a la
    EDA y se declara.

---

## 8. Reproducción y procedencia

- Datos en `results/input/UBFC/s*/` (excepción de ruta, como DREAMT); la lista
  congelada también está en `results/input/UBFC/cohort.json`.
- Por sujeto: `info_s*.txt`, `bvp_s*_T{1,2,3}.csv`, `eda_s*_T{1,2,3}.csv`,
  `selfReportedAnx_s*.csv`; los `.avi` se ignoran.
- Se registra el SHA-256 de cada CSV, el número de muestras, la duración, el
  escenario y el autoinforme.
- Adaptador: `sources/external/ubfc.py`. Runner: `scripts/run_p4_ubfc.py`
  (`--phase prepare|generate|evaluate`, `--subjects`, `--views`, `--conditions`,
  `--model`, `--output-dir`, `--reference`, `--dry-run`). Pruebas sintéticas:
  `tests/test_ubfc_adapter.py` (24 casos), más 5 del despacho en
  `tests/test_pipelines.py`.
- El despacho `--experiment ubfc` traduce `GENERATE` a `prepare` + `generate`
  (prepara solo si faltan prompts) y `EVALUATE` a `evaluate`; ya está conectado
  en `sources/pipelines.py` y `sources/common/paramsManager.py`.
- Los claims aceptan solo los canales `eda`/`bvp`: el validador general excluye
  `bvp` (deja únicamente los canales de pecho de WESAD), así que el runner le
  pasa su propia lista para que un claim de pulso no invalide la respuesta.
- Salida de una corrida: `prompts/`, `labels/`, `conditions/`, `reference/`,
  `responses/{modelo}/{sujeto}.{vista}.jsonl`, `run_provenance_{modelo}.json`,
  `generate_summary_{modelo}.json` y `evaluation_{modelo}.json`.
- `conditions/` incluye filas diagnósticas de la vista BVP-only
  (`"diagnostic": true`) **sin prompts**, para recalcular la referencia de
  0,757 desde los artefactos sin volver a leer las señales.
- La lista de sujetos y el orden de ventanas se congelan antes de la primera
  llamada; el `manifest.json` de la fase 0 fija `data_sha256`, `num_ctx`,
  `feature_version` y el recuento de prompts.
- Salida de la fase 0: `results/output/UBFC/PHASE2/phase0/`; no contiene
  respuestas del LLM.
- No se usan los vídeos ni se extraen características faciales.

---

## 9. Estado y cambios

**2026-12-11.** `s1`–`s16` descargados y verificados: **6 `test`** (`s1`, `s4`,
`s6`, `s9`, `s11`, `s15`) + **10 `ctrl`** (`s2`, `s3`, `s5`, `s7`, `s8`,
`s10`, `s12`, `s13`, `s14`, `s16`), 8 ficheros por sujeto y 36 720 muestras
BVP+EDA; `s1` conserva los `.avi`. Los 16 están completos y sin incidencias. En
`s1`, la EDA separa T1 de T2/T3 y el BVP de T2/T3 está corrupto. Sin llamadas al
LLM.

**Decisión C (2026-12-11).** Se descarta la opción B (BVP en la vista primaria):
sin ACC no se puede residualizar el movimiento y el BVP de T2/T3 no es una
evidencia fiable. La primaria pasa a **EDA-only** (`C0`/`C1`/`C2`, 324
llamadas); `C4` es idéntica a `C1` en esa vista y no se ejecuta. La sensibilidad
**EDA+BVP** recupera la escalera completa (`C0`/`C1`/`C2`/`C4`, 432 llamadas) y
el **diagnóstico BVP-only** mide la separación aparente del canal corrupto.
Total: **756 llamadas por modelo**; piloto `C0` de 54. H5 sigue fuera de
alcance. Este documento es un **borrador**: se congela antes de la primera
llamada. La cohorte ya está **congelada** en §2.2/§3.2: `test` = `s1`, `s4`,
`s6`, `s9`, `s11`, `s15`; `ctrl` = `s2`, `s3`, `s5`, `s7`, `s8`, `s10`; fuera
`s12`, `s13`, `s14`, `s16`.

**Fase 0 y adaptador (2026-12-11).** Se implementan
`sources/external/ubfc.py`, `scripts/run_p4_ubfc.py` y
`tests/test_ubfc_adapter.py` (16 pruebas sintéticas). El adaptador acepta los
dos formatos de fecha/hora de `info_sN.txt` (`2019_02_07` y `2019-02-08`),
valida las longitudes publicadas, corta 9 ventanas por sujeto y aplica
`C1`/`C2`/`C4` sobre las señales antes de extraer features. El prompt usa el
esquema y las reglas del experimento principal; se añaden solo los filtros
opcionales de modalidades/features y el título `PULSE (BVP/PPG)` para no
renombrar el BVP como ECG. Los ejemplos few-shot son los valores de desarrollo
de WESAD filtrados a EDA. La fase 0 completa da **12 sujetos, 108 ventanas,
756 prompts y 0 llamadas**, con `balanced` de referencia **0,938** en la
primaria, **0,944** en EDA+BVP y **0,757** en BVP-only; máximo **728 tokens**.
Pendiente: piloto `C0` (54 llamadas) y, si pasa, etapas 2–4. Sin cambios en
WESAD, DREAMT ni `config.json`.

**Transferencia y runner de LLM (2026-12-11).** La referencia se evalúa sin
reentrenar en las condiciones degradadas (§4.1): `C2` primaria queda en **0,500**
exacto con 5/10 features definidas —constantes por sujeto, luego sin señal de
ventana—, `C1` primaria y `C4` sensibilidad no son evaluables (0 features
definidas), y en la sensibilidad `C1` da **0,542** y `C2` **0,500**; BVP-only
reproduce **0,757** en `C0`/`C1`/`C2`. Se añaden las fases `generate` y
`evaluate` al runner y el despacho `--experiment ubfc`, con 5 pruebas nuevas de
pipeline. Total de la suite: **967 pruebas**. El piloto quedaba pendiente de
ejecutarse en el servidor; no se había hecho ninguna llamada al LLM.

**Piloto `C0` ejecutado (2026-12-12).** Jobs 17783 (`GENERATE`) y 17784
(`EVALUATE`): **54 llamadas, 0 inválidas, 0 abstenciones**; accuracy 0,556,
balanced **0,653**, F1* 0,553; referencia del subconjunto **0,903** y BVP-only
0,625. La regla de parada pasa (válidas 1,000; abstención 0,000; referencia
≥ 0,65). El balanced supera el azar pero queda lejos de la referencia y la
accuracy no supera la clase mayoritaria; el piloto no decide H1. Sin cambios de
código ni de diseño; siguiente etapa: primaria `C0`/`C1`/`C2` (324 llamadas).

**Primaria ejecutada (2026-12-12).** Jobs 17785 (`GENERATE`) y 17786
(`EVALUATE --reference`): **324 llamadas, 0 inválidas**. `C0` 108 ventanas, 0
abstenciones, acc 0,509, balanced **0,625**, F1* 0,500 (recall de estrés 0,278;
especificidad 0,972); `C1` 100 % de abstención (0,000); `C2` 0,500 balanced con
acc 0,333 y F1* 0,250 (clasificador trivial de no-estrés). Referencia EDA-only
0,938 y BVP-only 0,757; la regla de parada pasa. El resultado externo es débil:
detecta la ausencia de EDA y distingue los ceros, pero apenas separa el estrés
real; la sensibilidad EDA+BVP queda pendiente de decisión como diagnóstico del
BVP. Sin cambios de código ni de `config.json`.

**Sensibilidad ejecutada (2026-12-12).** Jobs 17787 (`GENERATE`) y 17788
(`EVALUATE`): **432 llamadas, 0 inválidas**. `C0` EDA+BVP: 0,618 balanced (acc
0,500, F1* 0,489); `C1` BVP-only: **0,500** (abs 9,3 %, F1* 0,269); `C2`:
0,514; `C4`: 100 % de abstención. La referencia EDA+BVP es 0,944 y BVP-only
0,757. Añadir BVP no mejora la EDA-only (0,618 frente a 0,625) y el LLM no
extrae el pulso; con BVP presente y EDA ausente responde a nivel de azar en vez
de abstenerse. El BVP no rescata la primaria y el brazo externo queda cerrado
con `qwen2.5:7b`. Sin cambios de código ni de `config.json`.

**Integración en el paper (2026-12-12).** Se añade `§2.1.3 UBFC-Phys: brazo
externo del mismo endpoint (límite de H1)` en la metodología, `§3.1.1
Comprobación externa de dirección en UBFC-Phys (límite de H1)` con la Tabla 3.7 y un párrafo en
la conclusión de H1. El
paper queda en **33 páginas, 0 *Overfull*/0 *Underfull*, 0 referencias sin
resolver**. La lectura es explícita: el brazo **no permite estimar el exceso de
H1** porque en limpio el LLM ya está por debajo de la referencia; se reporta
como límite de alcance y comprobación de dirección, no como validación externa.
H5 sigue fuera de alcance.

Cualquier cambio después de la primera llamada se anota aquí como desviación,
con fecha y motivo.
