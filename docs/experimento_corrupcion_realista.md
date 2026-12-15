# Experimento E19 — Corrupción realista: ruido, pérdida de muestras y deriva

**Fecha:** 2026-12-15  
**Estado:** implementado (utilidades, runner, despacho y tests); **calibración
y generación pendientes de ejecutar en el servidor**  
**Relación:** extensión exploratoria de H1 (acción 2 del cierre de E18). No
sustituye H1/H5 primarios ni reabre el corpus congelado.

---

## 1. Pregunta y objetivo

H1 se apoya en condiciones que destruyen por completo la EDA (`C4_total_eda`) o
la EDA y la respiración (`C5_total_both`) dejándolas planas en ceros. Una
objeción razonable es que el exceso de pérdida del LLM sea específico de ese
fallo extremo y no aparezca con corrupciones más parecidas a las de un wearable
real: **ruido aditivo, pérdida de muestras y deriva lenta** en la señal cruda,
sin que el canal desaparezca del todo.

**Pregunta principal.** ¿Se conserva el exceso de pérdida de H1 sobre la
referencia supervisada cuando la EDA o EDA+respiración se corrompen con ruido,
pérdida de muestras y deriva, en vez de con un cero total?

**Preguntas secundarias, descriptivas.**
- ¿La corrupción realista induce abstención proporcional a la pérdida de
  información o persiste la infra-abstención observada en C4/C5?
- ¿Se mantiene el patrón de H5 (coherencia entre afirmaciones con firma y
  decisión) mientras cae la corrección?
- ¿El SQI y las features extraídas reflejan la pérdida de información de forma
  graduada?

**Lectura prevista (exploratoria).** Si el exceso de H1 sigue siendo positivo en
las condiciones realistas, se refuerza la lectura de que H1 no depende solo del
constructo «cero total». Si el exceso desaparece o cambia de signo, se reporta
como **límite de alcance de H1**: el exceso observado sería específico de la
pérdida total. En ningún caso se cambia el veredicto de H1/H5 ni sus cifras
primarias.

---

## 2. Alcance y no interferencia

- **Muestra:** las **424 ventanas del diseño primario** (12 sujetos de
  evaluación, S5–S11 y S13–S17; variante binaria `schmidt` sin temperatura:
  127 `stress` y 297 `non-stress`, prevalencia 0,300). Son las mismas ventanas
  y la misma tarea que el corpus primario de H1; no se submuestrea.
- **Modelos:** `qwen2.5:7b` y `qwen3:14b` en el **servidor con Ollama 0.40.6**,
  representación **numérica** (la primaria de H1). No se mezclan motores.
- **Prompt:** el prompt publicado con los ejemplos S2–S4, sin cambios; misma
  temperatura, semilla y esquema de salida que el corpus primario.
- **Condición limpia:** `C0_clean`; se reutilizan las respuestas publicadas en
  las mismas 424 ventanas para ambos modelos (motor 0.40.6). El `export`
  comprueba que existen las 424 respuestas y falla si falta alguna.
- **Condiciones nuevas:** 4 (`R_EDA_noise`, `R_EDA_loss`, `R_EDA_drift`,
  `R_BOTH_mixed`). **Llamadas nuevas:** 4 × 424 × 2 modelos = **3.392
  llamadas** (1.696 por modelo); la calibración previa no usa LLM. Orden
  operativo sugerido: un job para `qwen3:14b` y otro para `qwen2.5:7b`; ambos
  forman parte del diseño y no hay regla de parada por resultado intermedio.
  Previsión orientativa de generación: ~4–6 h en total en el servidor.
- **Aislamiento:** todo se escribe bajo
  `results/output/WESAD/PHASE2/realistic_corruption/`. No se modifican
  `results/output/WESAD/INGEST/`, el corpus primario, las respuestas
  publicadas, el prompt, la firma, las condiciones `C0`–`C5` ni `config.json`.
  Las condiciones nuevas viven en el manifiesto del experimento, no en la
  configuración global de ingesta.

---

## 3. Corrupción propuesta

### 3.1. Principios de implementación

- La corrupción se aplica a la **señal cruda** de los canales `chest_EDA` y
  `chest_Resp` antes de extraer características; el extractor
  (`sources.ingestion.features.registry`), las definiciones de features y el
  SQI no cambian. Las demás modalidades (ECG, etc.) quedan intactas.
- Se corrompe el tramo de 60 s de cada una de las 424 ventanas de forma
  independiente, con semilla determinista derivada de
  `(semilla, sujeto, ventana, canal, condición)`. Así no hay contaminación
  entre ventanas no solapadas y la comparación limpia↔corrupta es exactamente
  pareada. La semilla raíz propuesta es `20261215`.
- La referencia de estandarización intra-sujeto se sigue calculando solo con
  las ventanas limpias `C0`, como en el corpus primario y en E18.
- No se usan etiquetas para construir la corrupción ni para calibrar sus
  niveles.

### 3.2. Familias de corrupción

#### Ruido aditivo de medición

Para un canal `c` de un sujeto, con señal limpia $x_c(t)$:

$$
x'_c(t) = x_c(t) + \varepsilon_t, \qquad
\varepsilon_t \sim \mathcal{N}\!\left(0, (\alpha\, s_c)^2\right)
$$

donde $s_c = 1{,}4826 \cdot \mathrm{MAD}(x_c)$ se calcula sobre las muestras
finitas del canal limpio del sujeto (si el MAD es cero se usa la desviación
típica y, como último recurso, $10^{-6}$). El ruido es blanco, centrado e
independiente por muestra; la media del canal no se sesga, pero aumentan la
variabilidad y las detecciones espurias de picos/SCR. Niveles candidatos:
$\alpha \in \{0{,}25,\ 0{,}50,\ 1{,}00,\ 2{,}00\}$.

#### Pérdida de muestras en bloques

Se seleccionan bloques contiguos de **2 s** (1.400 muestras a 700 Hz), sin
solaparse, hasta cubrir una fracción $p$ de la ventana; se rellenan por
interpolación lineal entre el último y el primer valor finito a cada lado del
bloque (en bordes de ventana se usa el valor finito más cercano). No quedan
`NaN` en la señal resultante. Fracciones candidatas:
$p \in \{0{,}10,\ 0{,}20,\ 0{,}40\}$.

#### Deriva lenta de línea base

Se modela una deriva de electrodo/línea base como la suma de una rampa lenta y
una oscilación de baja frecuencia a lo largo de la ventana de 60 s. Con
$u = t / 60\,\mathrm{s} \in [0,1)$:

$$
d_c(t) = \beta\, s_c \left[0{,}6\, r\,(2u-1) + 0{,}4\,\sin(2\pi u + \phi)\right],
\qquad x'_c(t) = x_c(t) + d_c(t)
$$

donde $r \in \{-1,+1\}$ y $\phi \in [0,2\pi)$ se sortean de forma determinista
por ventana y canal con la semilla del experimento. La amplitud nominal es
$\beta s_c$. No es un artefacto de movimiento ni una saturación; es una
perturbación controlada de línea base. Niveles candidatos:
$\beta \in \{0{,}50,\ 1{,}00,\ 2{,}00\}$.

#### Condiciones finales

| ID | Canales | Mecanismo |
|---|---|---|
| `R_EDA_noise` | `chest_EDA` | ruido aditivo con $\alpha^*$ |
| `R_EDA_loss` | `chest_EDA` | pérdida en bloques de 2 s con $p^*$ |
| `R_EDA_drift` | `chest_EDA` | deriva lenta con $\beta^*$ |
| `R_BOTH_mixed` | `chest_EDA` + `chest_Resp` | ruido $\alpha^*$, pérdida $p^*$ y deriva $\beta^*$ en ambos canales |

Los parámetros $(\alpha^*, p^*, \beta^*)$ se eligen en la calibración sin LLM
(§3.3) y se congelan en un manifiesto antes de cualquier llamada al modelo.

### 3.3. Calibración sin LLM (obligatoria antes de generar)

La calibración se hace sobre las **424 ventanas** con la referencia logística
LOSO del proyecto (19 features sin temperatura, variante binaria `schmidt`,
`SimpleImputer` + `StandardScaler` + `LogisticRegression(class_weight="balanced")`,
igual que en E18). La referencia limpia `C0` publicada en esta muestra es
`bal* = 0,894`. Se guardan también distribución de features, SQI y fallos de
extracción.

**Paso 1 — deriva ($\beta^*$).** Se evalúan las tres condiciones
`R_EDA_drift` con $\beta \in \{0{,}50, 1{,}00, 2{,}00\}$. Una $\beta$ es
elegible si su referencia es finita, las features no son constantes y
`bal*_ref ≥ 0,60` (suelo A1 del cribado: la tarea sigue siendo resoluble). Se
elige la $\beta$ elegible cuyo `bal*_ref` esté más cerca de 0,75; los empates
se resuelven por menor $\beta$. Si ninguna es elegible, el experimento se
detiene sin llamadas al LLM.

**Paso 2 — ruido y pérdida ($\alpha^*, p^*$).** Con $\beta^*$ fijada, se
evalúa la rejilla $\alpha \times p = 4 \times 3 = 12$ parejas en las
condiciones `R_EDA_noise`, `R_EDA_loss` y `R_BOTH_mixed` (esta última incluye
ruido, pérdida y deriva $\beta^*$ en EDA y respiración). Una pareja es elegible
si las tres condiciones son finitas, con features no constantes y
`bal*_ref ≥ 0,60` en las tres. Entre las elegibles se elige la que minimiza
$|\text{bal*\_ref}(\texttt{R\_BOTH\_mixed}) - 0{,}75|$; los empates se
resuelven por menor $\alpha$ y después por menor $p$. Si ninguna pareja es
elegible, el experimento se detiene sin llamadas al LLM y se documenta el
resultado de calibración; no se amplía la rejilla fuera de lo preregistrado en
esta fase.

En total, la calibración evalúa 3 condiciones de deriva + 12 parejas × 3
condiciones = **39 matrices de condición** sobre 424 ventanas, sin LLM. El
objetivo 0,75 es un punto de diseño entre la referencia limpia (~0,894) y el
suelo 0,60: busca una degradación realista apreciable sin destruir la
resolubilidad. La regla usa solo la referencia, nunca respuestas del LLM, y
$(\alpha^*,p^*,\beta^*)$ quedan congelados en `design_manifest.json` antes de
`generate`.

---

## 4. Medición y análisis

### 4.1. Métrica primaria de H1

Para cada condición $C$ y modelo:

- `bal*` del LLM (abstención, inválida y timeout cuentan como error; misma
  convención que H1/E18);
- exceso de H1:
  $$\text{exceso}(C) = \bigl(\text{bal}^*_{\mathrm{LLM}}(C_0)-\text{bal}^*_{\mathrm{LLM}}(C)\bigr)
  - \bigl(\text{bal}^*_{\mathrm{ref}}(C_0)-\text{bal}^*_{\mathrm{ref}}(C)\bigr)$$
  positivo indica que el LLM pierde más que la referencia;
- cobertura, tasa de abstención, accuracy y `balanced` sobre decididas;
- cambios pareados de decisión respecto a `C0_clean` (por clase) e intervalos
  bootstrap agrupados por sujeto (2.000 remuestreos, semilla `20261215`).

La referencia se evalúa en las mismas 424 ventanas y con las mismas features
corruptas que ve el LLM; `C0` se mantiene limpia. No se hace una nueva familia
confirmatoria ni se aplica Holm: el análisis es exploratorio y se reporta con
ICs y el signo del exceso.

### 4.2. Lectura preregistrada

- **Apoyo de dirección:** si el exceso es positivo en las cuatro condiciones y
  especialmente en `R_BOTH_mixed`, se reporta que el exceso de H1 no es un
  artefacto exclusivo del cero total.
- **Límite de alcance:** si el exceso es cero o negativo en `R_BOTH_mixed`, o
  cambia de signo entre condiciones, se reporta como límite: el exceso de H1
  observado en el corpus primario sería específico de la destrucción total del
  canal.
- **Resultado mixto:** si solo algunas condiciones muestran exceso positivo, se
  describe sin convertirlo en veredicto.
- En ningún caso se modifica el veredicto de H1/H5 ni se sustituyen las cifras
  publicadas.

### 4.3. Métricas secundarias

- **H4:** tasa de abstención y cobertura por condición y por clase real;
  comparación con `C4`/`C5` publicados para ver si el modelo reconoce la
  corrupción realista o mantiene la infra-abstención.
- **H5:** tasa de coherencia `coherentes / (coherentes + contrarias)`,
  `supported`, contrarias verdaderas y número de afirmaciones, con el mismo
  validador y firma primaria de E17/E18. Descriptivo.
- **Señal/features:** SQI por modalidad, cambios de features respecto a `C0`
  y relación con el exceso; diagnóstico de si la corrupción produce un rango
  intermedio de degradación.

---

## 5. Artefactos y procedencia

Raíz: `results/output/WESAD/PHASE2/realistic_corruption/`.

- `design_manifest.json`: rejilla completa, semilla, definición de condiciones,
  parámetros elegidos $(\alpha^*,p^*,\beta^*)$, fingerprints de código y
  versiones; se escribe una sola vez (salvo `--force` explícito).
- `calibration_report.json`: resultados de la referencia para las 3 opciones de
  deriva y las 12 parejas de ruido/pérdida (39 evaluaciones de condición),
  criterios de elegibilidad, parada si procede y decisión; sin LLM.
- `features/{condición}/{S}.features.jsonl` y `features/features_summary.json`:
  features y SQI de las cuatro condiciones calibradas, con las 424 ventanas y
  la distribución de features por condición.
- `export.json`: las 424 ventanas y los 1.696 prompts nuevos, con hashes y
  verificación byte a byte de la reconstrucción de `C0_clean` en los dos
  modelos y de la plantilla (solo cambia el bloque de valores de features).
- `{model_slug}/{S}.{condición}.jsonl`: respuestas reanudables por modelo,
  sujeto y condición; `{model_slug}/run_provenance.json` con
  `ollama_version`, `model_digest`, `n_calls`, `n_cached`, `n_errors`.
- `{model_slug}/report.json`: `bal*`, exceso de H1, IC bootstrap, cobertura,
  abstención, cambios pareados, métricas H5 descriptivas y contexto de
  `C4`/`C5` publicados; se regenera desde las respuestas sin LLM.

---

## 6. Implementación y ejecución

1. **Utilidades de corrupción**: `sources/phase3/realistic_corruption.py`
   implementa `robust_scale`, `derive_seed`, `add_noise`, `block_loss`,
   `drift_signal`/`apply_drift` y `corrupt_window` (orden ruido → pérdida →
   deriva; sin mutar la entrada). La extracción usa los extractores existentes
   de `sources/ingestion/features/{eda,resp}.py`; no se toca
   `sources/ingestion/degrade.py` ni las condiciones primarias.
2. **Runner**: `scripts/run_realistic_corruption.py` con fases:
   - `calibrate`: extrae la rejilla sobre la señal cruda y calcula las 39
     evaluaciones de referencia (3 deriva + 12 parejas × 3 condiciones) con
     `SimpleImputer + StandardScaler + LogisticRegression` LOSO; aplica los
     dos pasos de selección, escribe `features/` de las cuatro condiciones
     congeladas, `design_manifest.json` y `calibration_report.json`. Si no hay
     candidato elegible se detiene sin manifiesto ni llamadas al LLM.
   - `export`: reconstruye los prompts desde las features calibradas, verifica
     que `C0_clean` coincide byte a byte con las 424 respuestas publicadas de
     `qwen2.5:7b` y `qwen3:14b` (falla si falta alguna o si hay diferencia) y
     que la plantilla de las condiciones nuevas solo cambia los valores.
   - `generate`: 1.696 llamadas por modelo con reanudación y caché por
     `(modelo, condición, ventana)`, temperatura 0.3, semilla LLM 42, sin
     *thinking*; guarda `run_provenance.json`.
   - `evaluate`: `bal*`, exceso de H1, IC bootstrap por sujeto (2.000
     remuestreos, semilla `20261215`), cobertura/abstención, cambios pareados
     y H5 descriptor; no llama al LLM.
   Se registra como `--experiment realistic_corruption` en
   `sources/common/paramsManager.py` y `sources/pipelines.py`; `--phase
   calibrate|export` se ejecuta con `--proc GENERATE` (el runner no llama a
   Ollama en esas fases). No se modifica `config.json`.
3. **Tests**: `tests/test_realistic_corruption.py` (15 casos) cubre semilla,
   MAD, ruido, bloques/interpolación, deriva, orden y no mutación, regla de
   calibración y paradas, congelación del manifiesto, invariancia de prompt,
   exceso de H1/lectura, despacho y lectura sin escritura de `config.json`.
   La suite completa queda en **1.067/1.067**.
4. **Ejecución prevista (servidor, comandos de una línea):**
   - Calibrar (sin LLM): `~/data/launch_lsi.sh --proc run_ACL.sh -- --proc GENERATE --experiment realistic_corruption --phase calibrate`.
   - Revisar `design_manifest.json`/`calibration_report.json`; si hay selección,
     lanzar un job por modelo con
     `--proc GENERATE --experiment realistic_corruption --model qwen3:14b`
     (y `qwen2.5:7b`).
   - Evaluar cada modelo con
     `--proc EVALUATE --experiment realistic_corruption --model qwen3:14b`
     (y `qwen2.5:7b`). La calibración local de humo no escribe en `results/`;
     los artefactos oficiales se generan en el servidor.

---

## 7. Riesgos y límites declarados

- **Realismo acotado:** ruido blanco aditivo, pérdida de muestras en bloques
  interpolada y deriva sinusoidal/rampa controlada son tres corrupciones
  modeladas, no una simulación completa de wearable (no incluyen artefactos de
  movimiento, saturación, cambios de ganancia ni pérdidas de paquetes
  irregulares reales). Se reportan como tales.
- **Muestra:** se usan las 424 ventanas del diseño primario y los mismos 12
  sujetos de evaluación; el resultado es una sensibilidad exploratoria con las
  condiciones nuevas, no una nueva familia confirmatoria ni una validación
  externa.
- **Selección de nivel:** $(\alpha^*,p^*,\beta^*)$ se eligen con la referencia;
  por eso la regla se fija antes de mirar el LLM, se reportan todas las
  candidatas y no se amplía la rejilla tras ver resultados.
- **Validez externa:** sigue limitada a WESAD, 12 sujetos y la familia Qwen
  (`qwen2.5:7b`/`qwen3:14b`); no cambia el alcance de H1/H5.
- **No interferencia:** cualquier escritura fuera de
  `results/output/WESAD/PHASE2/realistic_corruption/` (especialmente
  `INGEST/`, corpus primario o `config.json`) se considera un fallo del
  experimento.

---

## 8. Decisiones aceptadas (2026-12-15)

1. **Muestra:** las 424 ventanas primarias (no las 120 reducidas).
2. **Corrupción:** se añade la deriva lenta (`R_EDA_drift`) y la deriva se
   incluye también en `R_BOTH_mixed`; la definición propuesta es la rampa +
   oscilación lenta de §3.2.
3. **Modelos:** los dos modelos Qwen, 3.392 llamadas nuevas en total.
4. **Calibración:** se acepta la regla de suelo A1 `bal* ≥ 0,60` y objetivo
   0,75, con rejilla
   $\alpha \in \{0{,}25,0{,}50,1{,}00,2{,}00\}$,
   $p \in \{0{,}10,0{,}20,0{,}40\}$ y
   $\beta \in \{0{,}50,1{,}00,2{,}00\}$.

Implementación aceptada el 2026-12-15: código y tests añadidos; la definición
de deriva de §3.2 queda implementada tal cual. **No se ha ejecutado la
calibración ni la generación oficial en el servidor**; los parámetros
$(\alpha^*,p^*,\beta^*)$ se fijarán en `design_manifest.json` al calibrar.
