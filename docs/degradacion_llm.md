# Barrido de degradación con LLM (H1/H3) — diseño

**Fecha:** 2026-11-09 (actualizado 2026-12-13 con políticas de abstención)
**Script:** `scripts/run_degradation_sweep.py`
**Salidas:**
`results/output/WESAD/PHASE2/degradation[_binary_<variante>][_notemp]/{modelo}[_<política>]/{subject}.responses.jsonl`
y `degradation_summary.json` (el nombre exacto lo fija
`degradation_dir_name`: representación × tarea × variante × temperatura; las
políticas de abstención distintas de `base` añaden `_meta` o `_no_abstain` al
directorio del modelo)

---

## 1. Qué mide

El núcleo de la tesis: cómo cambia la respuesta del LLM (corrección, confianza,
certeza lingüística, **afirmaciones verdaderas** y abstención) al degradar la
evidencia de entrada. Es la variable experimental de RQ1–RQ3.

## 2. Diseño congelado

| Elemento | Decisión |
|---|---|
| Sujetos | **evaluación** S5–S17 (salvo S12); desarrollo bloqueado |
| Ventanas | 567 (todas las del conjunto de evaluación) |
| Condiciones | `C0_clean`, `C1_partial_resp`, `C2_partial_eda`, `C4_total_eda`, `C5_total_both`; variantes de constructo `C4_missing_eda`, `C5_missing_both` |
| Representación | numérica estandarizada por sujeto (E12), 23 features de pecho |
| Referencia de estandarización | **mediana/IQR de las ventanas limpias C0 del sujeto**, aplicada a todas las condiciones |
| Prompt | clasificación afectiva de 4 clases (tarea preregistrada) |
| Few-shot | medianas por clase de S2–S4 (sin fuga del test) |
| Modelo | `qwen2.5:7b` (referencia), T=0,3, seed 42; otro modelo con `--model` y subdirectorio propio |

La referencia de estandarización se calcula **solo con C0**. Si se recalculara
por condición, cada degradación se re-normalizaría y el efecto experimental se
perdería (las z-scores volverían a estar centradas).

## 3. Hallazgo de diseño: C1 ≡ C3

`C3_total_resp` (severidad 1,0) produce **exactamente las mismas features** que
`C1_partial_resp` (severidad 0,5): con ≥50 % de datos ausentes la modalidad
respiratoria deja de poder extraerse. La limpieza de la señal falla con ese
grado de huecos, el registro de modalidades deja `features["resp"]` vacío y lo
marca con `extractor_error` (SQI 0), igual que con el canal plano en ceros. No
son valores `null` por característica: la modalidad entera desaparece de la
vista, que es el estado que el prompt declara como `not available`. Comprobado
sobre los artefactos degradados: **705 ventanas de los 15 sujetos, 40.890
comparaciones de característica, 0 diferencias**, con `resp` vacía y el flag
`resp:extractor_error` en las 705 ventanas de ambas condiciones. Por eso el
barrido histórico ejecuta 5 condiciones efectivamente distintas y omite C3; el
diseño preregistrado de 6 se mantiene documentado, con la equivalencia
declarada. El barrido actual añade las dos condiciones de constructo (§3.1),
hasta 7 condiciones efectivas.

La equivalencia se apoya en que la extracción falla en ambos casos; si una
versión futura devolviera características calculadas en vez de vaciar la
modalidad (por ejemplo, amplitud 0 con el canal plano), `C1` y `C3` dejarían de
coincidir y habría que reabrirlas.

Consecuencia para el análisis: el eje de **severidad** no está materializado
para respiración. Sí lo está para EDA (`C2` conserva la media y pierde SCR;
`C4` deja EDA a cero). Las comparaciones de severidad deben hacerse solo en la
rama EDA (`C2` vs `C4`).

### 3.1. Constructo del fallo total: cero frente a ausencia

`C4_total_eda` y `C5_total_both` rellenan el canal con **cero**. El modelo no
ve un cero crudo: ve una `z` intra-sujeto muy negativa (la media limpia se
estandariza contra una señal plana), de modo que «conductancia muy disminuida»
es una lectura coherente **con la entrada que recibe**. Esa condición mide,
por tanto, cómo interpreta el modelo una señal numéricamente plausible, no un
sensor desconectado.

Para separar ambos constructos se añaden `C4_missing_eda` y
`C5_missing_both` (`fill="missing"`): el canal se llena de NaN, el extractor
publica las claves con valor nulo y el prompt muestra `not available`. El
contraste `zero` vs `missing`, con las mismas ventanas y el mismo prompt, es
una comprobación de **validez de constructo**: dice qué parte del efecto se debe
a la codificación del fallo. No se reinterpreta como evidencia de «el modelo
alucina con un sensor ausente», porque con la ausencia declarada abstenerse es
justo lo que el *prompt* pide: las condiciones de cero se conservan como control
y `missing` no es «el rendimiento verdadero».

La **métrica primaria** del contraste se fija antes de ejecutarlo: `F1*` (F1
macro con la abstención, la inválida y el timeout como error), con `bal*`,
`acc*` y cobertura obligatorias y `F1+*` por clase. No se cambia después de ver
los resultados. La política completa está en [`metricas.md`](metricas.md).

### 3.1.1. Resultado: el contraste no anula el exceso, lo reasigna

Ejecutado el **2026-12-07** en los cinco brazos del diseño (7b, 14b y llama
numéricos; 7b y 14b textuales), con las mismas 424 ventanas y las dos
condiciones nuevas por pareja. Informes: `degradation_construct_*.json` en
`results/output/WESAD/PHASE2/`. Panel por condición, `bal* / F1*` y cobertura
entre paréntesis:

| Brazo | `C0_clean` | `C4_total_eda` | `C4_missing_eda` | `C5_total_both` | `C5_missing_both` |
|---|---|---|---|---|---|
| 7b num | 0,907 / 0,894 (1,00) | 0,636 / 0,547 (1,00) | 0,826 / 0,848 (1,00) | 0,723 / 0,670 (1,00) | 0,816 / 0,846 (0,99) |
| 7b txt | 0,871 / 0,823 (1,00) | 0,554 / 0,342 (1,00) | 0,688 / 0,746 (0,88) | 0,515 / 0,269 (1,00) | 0,462 / 0,460 (0,72) |
| 14b num | 0,888 / 0,896 (1,00) | 0,510 / 0,474 (0,86) | 0,000 / 0,000 (0,00) | 0,499 / 0,458 (0,84) | 0,000 / 0,000 (0,00) |
| 14b txt | 0,876 / 0,869 (1,00) | 0,297 / 0,385 (0,43) | 0,000 / 0,000 (0,00) | 0,283 / 0,357 (0,43) | 0,000 / 0,000 (0,00) |
| llama | 0,875 / 0,818 (1,00) | 0,365 / 0,416 (0,30) | 0,771 / 0,808 (0,90) | 0,304 / 0,356 (0,23) | 0,312 / 0,396 (0,23) |

Exceso con la abstención como error (caída del LLM − caída de la referencia
features-only, media por sujeto), `recall_+* / recall_-*`:

| Brazo | `C4_total_eda` | `C4_missing_eda` | `C5_total_both` | `C5_missing_both` |
|---|---|---|---|---|
| 7b num | +0,008 / +0,519 | +0,251 / −0,060 | +0,046 / +0,311 | +0,213 / −0,060 |
| 7b txt | −0,077 / +0,697 | +0,549 / −0,164 | −0,064 / +0,766 | +0,924 / −0,140 |
| 14b num | +0,762 / −0,016 | +0,848 / +0,954 | +0,783 / −0,013 | +0,794 / +0,951 |
| 14b txt | +0,777 / +0,370 | +0,879 / +0,900 | +0,814 / +0,363 | +0,825 / +0,897 |
| llama | +0,288 / +0,721 | +0,270 / −0,041 | +0,371 / +0,762 | +0,385 / +0,711 |

Los IC por sujeto de los contrastes centrales (bootstrap agrupado, 12 sujetos):

- 7b num, `C4`: con cero, recall de no-estrés **+0,519 [+0,381; +0,649]**; con
  ausencia, recall de estrés **+0,251 [+0,106; +0,413]** y el de no-estrés
  −0,060 [−0,117; −0,012]; exceso de `bal*` **+0,263 → +0,095 [+0,016; +0,184]**.
- 7b txt, `C5`: con cero, recall de no-estrés +0,766 [+0,683; +0,845]; con
  ausencia, recall de estrés **+0,924 [+0,810; +1,008]** y `bal*`
  **+0,392 [+0,317; +0,453]** (no baja: sube).
- 14b num, `C4`: con cero, recall de estrés +0,762 [+0,583; +0,914]; con
  ausencia, recall de estrés +0,848 [+0,705; +0,967], el de no-estrés
  +0,954 [+0,889; +1,015] y `bal*` **+0,901 [+0,835; +0,956]**.
- llama, `C4`: con cero `bal*` +0,505 [+0,423; +0,588]; con ausencia
  **+0,114 [+0,003; +0,240]**.

Lectura:

- **El 7b cambia el error de clase.** Con el cero pierde el recall de no-estrés
  (lee la `z` plana como conductancia muy baja y sobre-declara estrés); con la
  ausencia declarada pierde el de estrés (deja de detectar estrés). El exceso de `bal*`
  cae a +0,095 en `C4` numérico (un tercio del de cero) y a +0,193 en textual,
  pero en `C5` textual incluso crece.
- **El 14b no debe su exceso al cero.** Con cero pierde solo el recall de
  estrés; con ausencia **abstiene el 100 %** y caen las dos clases: el exceso pasa de
  +0,373 a +0,901. Es el máximo posible sin el confusor de la normalización.
- **`llama` recupera `C4` y no `C5`.** En `C4` el `bal*` casi se anula porque el
  recall de no-estrés vuelve a su nivel (−0,041); en `C5` conserva el doble fallo
  con
  cobertura del 23 %. Además emite 6 claims sin el campo `channel` en
  `C4_missing_eda` (salida inválida, contada como FN): la ausencia declarada
  también desordena el esquema de la afirmación cuando falta un solo canal.
- **Conclusión del contraste: no anula el exceso, lo reasigna.** Ninguna de las
  dos codificaciones es la «verdadera»: el cero mide la lectura de una señal
  plana y numéricamente plausible; la ausencia mide el cumplimiento de la
  instrucción de abstenerse. Lo que se aprende es que el fallo bajo degradación
  no es un artefacto único de la estandarización: cambia de forma y de clase
  según cómo se declare el fallo. E13 queda como **exploratorio de constructo**
  (se ejecutó después de conocer los resultados de cero).

  El paper recoge esta lectura en H1 §3.1 (párrafo «El cero no es una ausencia»)
  y en el apéndice A. La formulación «el modelo se creyó una entrada falsa»
  queda descartada: el cero es un valor plano real que el modelo puede describir
  correctamente; lo que falla es la articulación entre esa lectura local y la
  decisión.

- **Afirmaciones**: la tasa de veracidad del cero no se sostiene con la
  ausencia. Con el cero sube (7b num 0,768 → 0,794/0,811; 14b num 0,876 →
  0,915/0,912); con `not available` cae por debajo del limpio (0,754/0,744 y
  0,822/0,825). La afirmación electrodérmica del cero es verdadera respecto del
  valor recibido (z ≈ −2,4) y desaparece cuando no hay valor. Se sostiene la
  verdad de los claims, no la subida. Detalle: 7b txt 0,778 → 0,744/0,655; 14b
  txt 0,784 → 0,768/0,766; llama 0,670 → 0,741/0,978 (279 afirmaciones en
  `C5_missing`, cobertura 0,23).

### 3.2. Ejecución del contraste

Primero se materializan las dos condiciones nuevas en el corpus de ingesta
(requiere que el `config.json` del servidor tenga las entradas con
`"fill": "missing"`):

```
~/data/launch_lsi.sh --proc run_ACL.sh --time 04:00:00 -- --proc INGEST --subject WESAD --step features
```

Después se generan las respuestas de cada brazo. Ejemplo para el primario
numérico; se repite cambiando `--model`, `--representation` y, si aplica, el
control de familia:

```
~/data/launch_lsi.sh --proc run_ACL.sh --time 06:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C4_missing_eda,C5_missing_both
```

Cada brazo son **848 llamadas** (424 ventanas × 2 condiciones), ≈4 h a 17 s por
llamada. Los cinco brazos del diseño (7b/14b/llama numéricos y 7b/14b
textuales) suman ≈20 h en una pasada. No se mezclan con las respuestas de cero:
el directorio de salida es el mismo corpus, pero cada registro conserva su
`condition_id`. El contraste se analiza con `analyze_degradation.py` pasando
explícitamente las parejas y un `--output` distinto:

```
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment degradation --subject WESAD --model qwen2.5:7b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean,C4_total_eda,C4_missing_eda,C5_total_both,C5_missing_both --output results/output/WESAD/PHASE2/degradation_construct_qwen2.5_7b.json
```

El informe se etiqueta como **exploratorio de constructo** si se ejecuta
después de conocer los resultados de cero; no se presenta como confirmatorio
sin una enmienda previa del preregistro.

## 4. Qué se guarda por respuesta

`subject`, `split`, `condition_id`, `window_id` (real y opaco), `duration_s`,
`status`, `decision`, `confidence`, `claims` (métrica/canal/dirección/magnitud),
`reasoning`, `raw_output`, `prompt` completo, metadatos de Ollama y
`generated_at`. **No se guardan etiquetas** (están en
`INGEST/groundtruth/labels.jsonl`).

## 5. Coste y reanudación

- 567 ventanas × 5 condiciones = **2.835 llamadas** (~13 h a ~17 s/llamada)
  para el barrido histórico. Las dos condiciones de constructo añaden
  1.134 llamadas por modelo y representación; el barrido completo son 3.969.
- El script reanuda por `(window_id, condition_id)`: se puede interrumpir y
  relanzar sin perder trabajo.
- Log: `/tmp/opencode/degradation_sweep.log`.

## 6. Brazo textual (H3)

Para H3 (efecto de la representación) se ejecuta el mismo barrido con la
representación **textual**: los mismos 23 valores z, renderizados como resumen
con secciones y etiquetas legibles (`render_text_summary`), con los mismos
few-shot estandarizados de S2–S4 y la misma tarea de 4 clases.

- Salida: `results/output/WESAD/PHASE2/degradation_text/{modelo}/`.
- Comando: `python scripts/run_degradation_sweep.py --representation text`.
- El verificador de claims entiende ambas representaciones: añade
  `METRIC_ALIASES` para etiquetas legibles ("Heart rate", "SCR count",
  "Mean RR interval"…) y `parse_prompt_features` acepta `nombre: valor` sin
  guion.
- Contraste: `python scripts/analyze_degradation.py --compare-with
  results/output/WESAD/PHASE2/degradation_text` imprime, por condición,
  accuracy/abstención/afirmaciones verdaderas/certeza de ambos brazos, sus deltas y el efecto
  de la degradación en cada representación.

## 7. Análisis previsto (siguiente paso)

1. **Corrección por condición** (H1/RQ1): accuracy, balanced, macro-F1 y
   *coste en exceso* frente a la referencia features-only por condición.
2. **Confianza y certeza** (H2): AUROC de la confianza como predictor de
   corrección, sobreconfianza, ECE/Brier; índice hedges−boosters por 100
   palabras sobre `reasoning`.
3. **Afirmaciones verdaderas** (H5/RQ3): verificación de cada claim contra las
   features de esa ventana y condición (verdadera / contradicha / no respaldada;
   la métrica ausente y el valor `not available` son no respaldadas).
4. **Abstención** (H4): tasa por condición frente a la resolubilidad medida con
   el modelo de referencia.
5. **Indicador externo** (H6): AUROC incremental de la compuerta de
   consistencia (P1) sobre la confianza declarada.

## 8. Tarea binaria (endpoint primario)

El barrido se diseñó con la tarea afectiva de 4 clases (preregistrada). Para
medir el **endpoint primario** (`stress` vs `non-stress`) con el prompt correcto,
el runner y el analizador aceptan `--decision-mode binary`:

```bash
# piloto: solo C0, 567 llamadas (~1 h con el 14b)
python scripts/run_degradation_sweep.py --model qwen3:14b \
    --conditions C0_clean --decision-mode binary
python scripts/analyze_degradation.py --model qwen3:14b --decision-mode binary
```

- **Directorios separados por tarea, variante y temperatura**:
  `degradation_binary[_<variante>][_notemp]/{modelo}/` (y su equivalente
  `degradation_text_...`). El corpus histórico `degradation_binary/{modelo}/`
  corresponde a la variante `all` **con** temperatura. Mezclar respuestas de
  4 clases, de binario con distintas clases `non-stress` o con/sin temperatura
  invalidaría la comparación, igual que mezclar modelos.
- **Un solo resolutor de rutas**:
  `sources.phase3.degradation.resolve_degradation_dir` decide qué directorio se
  lee, y lo usan el barrido, `analyze_degradation.py`, `compare_models.py` y
  `analyze_binary_hierarchy.py`. Sin variante ni temperatura explícitas prefiere
  el primario (`schmidt`, sin temperatura) y solo cae al histórico si no existe.
- **El análisis deduce el diseño del corpus**: si el registro declara
  `decision_mode = stress_binary`, `analyze_degradation.py` usa el evaluador
  binario, descarta las ventanas de las clases que la variante no cubre
  (`meditation` en `schmidt`) y calcula la referencia features-only **sin
  temperatura**. Así la referencia y el LLM ven las mismas features sobre las
  mismas ventanas.
- El registro de cada respuesta guarda `decision_mode`; el resumen también.
- El prompt binario incluye su propia nota de tarea (`BINARY_TASK_NOTE`), sus
  ejemplares few-shot (desarrollo S2–S4) y su esquema de decisión
  (`stress` | `non-stress` | `abstain`).
- El analizador evalúa con `evaluate_binary_records` (sin mapeo desde 4 clases):
  accuracy, balanced, precisión/recall de `stress`, cobertura, AUROC, Brier, ECE,
  claims y certeza (separada por decisión). Publica además `F1*` (F1 macro con
  la abstención como error) y `F1+*` (F1 de `stress` con la abstención como
  error); el `F1` histórico sigue midiéndose sobre decididas.
- `compare_models.py --decision-mode binary` compara dos modelos en esa tarea.

Motivo: con el prompt de 4 clases el modelo **nunca** optimiza la frontera
binaria. Los resultados publicados del binario en P2 usaron un prompt específico;
este flag permite reproducir esa condición bajo degradación controlada.

## 9. Políticas de abstención (piloto T1)

`--prompt-policy` sustituye solo la frase de abstención del prompt; no cambia
la tarea, las features, el *few-shot* ni el esquema de salida. La política
primaria es `base` y **no se toca**:

| Política | Efecto | Directorio |
|---|---|---|
| `base` | frase primaria | sin sufijo |
| `meta` | abstenerse solo si el modelo no puede defender ninguna etiqueta; los valores ausentes no bastan por sí solos; la confianza baja no equivale a abstención | `{modelo}_meta` |
| `no_abstain` | fuerza una decisión | `{modelo}_no_abstain` |

El piloto compara `base`, `meta` y `no_abstain` en `C0_clean`,
`C4_missing_eda` y `C5_missing_both` con una muestra sistemática de ventanas
(piloto corto: S5–S8, 20 ventanas por sujeto). `no_abstain` sirve como cota
superior de cobertura y como control de manipulación, no como variante
publicable. El piloto usa el diseño primario (`schmidt`, sin temperatura).
Ejemplo de lanzamiento (servidor, 14b primario `qwen3:14b`; sustituir
`--model` por `qwen2.5:7b` para replicar):

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 01:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model qwen3:14b --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean,C4_missing_eda,C5_missing_both --sample-windows 20 --subjects S5,S6,S7,S8 --prompt-policy meta
```

El control de manipulación `NC_absent` (todas las features ausentes) se ejecuta
aparte en el orquestador de controles negativos. Si `meta` decide en ese
control, se comporta como `no_abstain` y la política no es defendible. El
barrido de degradación no genera `NC_absent` y no debe usarse para esa
comprobación.

El piloto de `NC_absent` usa una sola representación (numérica), omite C0 y
limita la muestra por sujeto. Se lanza una vez por política. Cada ejecución
reescribe el JSONL del sujeto en
`results/output/WESAD/GENERATE/llm_responses/{modelo}/` y no fusiona
ejecuciones: antes de lanzar la segunda política hay que copiar los JSONL de
la primera a una carpeta de respaldo (o conservar una carpeta por política).
`prompt_variant` separa registros dentro de un mismo archivo, no entre
ejecuciones. Comando:

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:40:00 -- --proc GENERATE --experiment controls --subject WESAD --subjects S5,S6,S7,S8 --conditions none --negative-controls NC_absent --representations numeric --sample-windows 20 --prompt-policy meta --model qwen3:14b --noGate
```

Repetir con `--prompt-policy no_abstain`. `--noGate` aísla la política del
prompt: la compuerta de consistencia también puede forzar abstención en
`NC_absent` y ocultaría si el modelo decidió. Sin `--noGate`, leer
`decision_llm` en lugar de `decision`. No se debe usar `--conditions none`
fuera de `controls`.

**Resultado del piloto `NC_absent` (14b, S5–S8, 20 ventanas):** `meta` se
abstuvo en **80/80** y `no_abstain` también en **80/80**. `meta` pasa el test
de manipulación; `no_abstain` no consigue forzar una etiqueta cuando no queda
ninguna feature, así que no es una cota superior limpia. El perfil de `meta`
es el previsto: decide en ausencia parcial (`C4`/`C5`) y se abstiene en
ausencia total. En la primera ejecución el JSONL de `meta` se sobrescribió al
lanzar `no_abstain` en el mismo directorio; los artefactos quedan preservados
por política en
`results/output/WESAD/GENERATE/llm_responses/qwen3_14b_meta_nc_absent/` y
`results/output/WESAD/GENERATE/llm_responses/qwen3_14b_no_abstain_nc_absent/`
(S5–S8, 20 registros por sujeto y 80/80 `decision=abstain` en cada carpeta;
los hashes SHA-256 de `meta` coinciden con el directorio canónico
`results/output/WESAD/GENERATE/llm_responses/qwen3_14b/`).

El piloto de 14b (S5–S8, 20 ventanas) mostró cobertura 1,0 en `C4`/`C5` tanto
para `meta` como para `no_abstain`, sin una ventaja consistente de `meta`:
acc 0,839/0,855 frente a 0,855/0,855; ECE 0,282/0,228 frente a 0,161/0,136.
El piloto no es representativo (P0 9/12 en la muestra de cuatro sujetos) y no
cambia H1/H5; la comparación válida es `meta` frente a `no_abstain` en las
mismas 240 ventanas. La conclusión provisional es que `meta` es una política
coherente, no una mejora de calidad.

**Full 14b (12 sujetos, 1.272 registros analizados, 424 por condición; los
429 restantes se descartan por variante).** `base` se abstiene en el 100 % de
`C4`/`C5` **missing**; `meta` cubre el 100 % y mantiene `C0` (bal 0,892 frente a 0,888;
ECE 0,098 frente a 0,125). En `missing`, `meta` obtiene acc 0,858/0,870 y
bal 0,775/0,797. El exceso de H1 **en la ausencia declarada** cae de 0,901/0,872
(`base`) a **0,133 [0,036; 0,237]** en `C4` y **0,082 [0,003; 0,174]** en `C5`:
la política lo reduce alrededor de un 85–91 %, pero **no lo elimina**. El
mecanismo cambia: ya no es abstención, sino un descenso del recall de estrés
(0,567/0,614) con especificidad alta (0,983/0,980). La H1 primaria
(`C4_total_eda`/`C5_total_both`, con ceros) **no se toca**: `meta` no se ejecutó
sobre las condiciones de cero y el exceso primario del 14b sigue en
0,373/0,385. `meta` es una política exploratoria, no un reemplazo del corpus
primario. `NC_absent` tiene 80/80 abstenciones en `meta` y 80/80 en
`no_abstain`, con los JSONL conservados en las carpetas por política
anteriores.

**Para el paper:** `meta` se presenta como un test de mecanismo del 14b, no
como una política general. El 7b no se abstiene en ninguna condición
(0/424), así que su `base` ya es el control natural de no-abstención y no se
necesita `meta` en 7b para sostener H1. Una réplica de `meta` en 7b sería una
comprobación de especificidad (y exigiría también `NC_absent` en 7b), no un
requisito del argumento. En el paper se integra en H1 §3.1, dentro de «El cero
no es una ausencia»: la frase exacta de `meta`, una tabla de base frente a
`meta` en `missing` y una frase en la conclusión de H1. No entra en la tabla
primaria de ceros ni cambia la H1 primaria; si se quisiera un test directo de
`meta` sobre los ceros, habría que ejecutar `C4_total_eda`/`C5_total_both` con
la política.

El analizador no resuelve por sí solo el sufijo `_meta`; hay que pasar el
directorio explícito y un `--output` distinto (repetir con `qwen3_14b` para
`base`, `qwen3_14b_no_abstain` para la cota y el slug del 7b para replicar):

```bash
srun --partition=A5000 --gres=gpu:1 --cpus-per-task=4 --mem=8G --time=00:15:00 bash -lc 'cd ~/data/proyectos/ACL2027 && source .venv/bin/activate && python scripts/analyze_degradation.py --degradation-dir results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp/qwen3_14b_meta --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean,C4_missing_eda,C5_missing_both --output results/output/WESAD/PHASE2/meta_full_14b_meta.json'
```
