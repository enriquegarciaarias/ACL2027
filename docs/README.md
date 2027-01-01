# Documentación del proyecto ACL2027

Esta carpeta contiene **toda** la documentación del proyecto. Este índice está
pensado para dos lectores:

- **Quien llega sin contexto técnico**: lee los tres documentos de «Empezar
  aquí» en orden; en ~30 minutos tendrá el qué, el cómo y el qué se encontró.
- **Quien quiere el detalle**: usa las tablas por área y entra directamente al
  documento que necesite.

---

## 1. Empezar aquí (lectura mínima)

| Orden | Documento | Qué responde |
|---:|---|---|
| 1 | [`hipotesis.md`](hipotesis.md) | Qué pregunta la tesis, con qué hipótesis y criterios de refutación |
| 2 | [`experimentos.md`](experimentos.md) | **Resumen ejecutivo + inventario de experimentos**: qué se construyó, qué se midió, resultados y qué es firme |
| 3 | [`conclusiones.md`](conclusiones.md) | **Síntesis entre modelos y datasets**: qué replica y qué no (WESAD × DREAMT × PhysioNet), amenazas a la validez y las cinco afirmaciones que sostiene la evidencia |
| 4 | [`resultados_jerarquia.md`](resultados_jerarquia.md) | **Resultados del diseño primario**: binario `schmidt` sin temperatura (424 ventanas), dos modelos, con cobertura, tasa base e IC por sujeto |
| 5 | [`deriva.md`](deriva.md) | **Por qué** cambia (no solo cuánto): hacia dónde deriva la decisión, qué parte del error induce la degradación y si la deriva es de la información o de la política de decisión |
| 6 | [`resultados_degradacion.md`](resultados_degradacion.md) | Resultados completos del experimento principal (tablas y lecturas) |
| 7 | [`prompting.md`](prompting.md) | **El prompt y la respuesta, pieza a pieza**: qué ve el modelo, qué devuelve, cómo lo juzga el verificador y por qué se equivoca si el valor está escrito delante (5 ejemplos trabajados) |
| 8 | [`evolucion.md`](evolucion.md) | Cómo se llegó hasta aquí: qué se descartó y por qué (útil para escribir la tesis) |

Si solo se lee un documento, que sea [`experimentos.md`](experimentos.md).

---

## 2. Documentos por área

### Datos e ingesta

| Documento | Contenido | Estado |
|---|---|---|
| [`ingestion.md`](ingestion.md) | Pipeline `INGEST` de WESAD: pasos, contrato de artefactos, ventanas, features, representaciones, empaquetado | Firme |
| [`dataIngestion.md`](dataIngestion.md) | Notas extensas de ingesta y estructura del dataset | Referencia |
| [`sqi.md`](sqi.md) | Indicador de calidad de señal (SQI): fórmulas por modalidad, agregación, ejemplos | Firme |
| [`experiment_degradation.md`](experiment_degradation.md) | Preregistro de la degradación controlada: canales mínimos y matriz de condiciones | Firme (diseño) |
| [`experimento_corrupcion_realista.md`](experimento_corrupcion_realista.md) | **E19 (exploratorio, ejecutado)**: corrupción realista con ruido aditivo, pérdida de muestras en bloques y deriva lenta sobre EDA/Resp; calibración sin LLM con referencia LOSO en dos pasos y suelo A1 0,60; 4 condiciones × 424 ventanas × 2 modelos (3.392 llamadas nuevas); extensión exploratoria de H1. Exceso robusto en ruido EDA y mixta EDA+Resp, nulo en pérdida del 10 % y pequeño/heterogéneo en deriva; H1/H5 primarios sin cambios. Runner `scripts/run_realistic_corruption.py` (fases `calibrate`/`export`/`generate`/`evaluate`) y utilidades `sources/phase3/realistic_corruption.py` | Ejecutado y evaluado en servidor (2026-12-15); resultados en §4.4 |
| [`datos_entrada.md`](datos_entrada.md) | Qué datos de entrada necesita cada experimento, dónde viven dentro del proyecto y cómo replicarlos en el servidor | Firme |
| [`verificacion_corpus.md`](verificacion_corpus.md) | Fingerprints por contenido de código y verificación de que el corpus reconstruido es el que alimentó las respuestas | Firme |
| [`ejecucion_slurm.md`](ejecucion_slurm.md) | Lanzamiento en el clúster: `launch_lsi.sh` (lanzador + monitor) y `run_ACL.sh` (trabajo Slurm), GPU, Ollama, logs y códigos de salida | Firme |

### Diseño experimental

| Documento | Contenido | Estado |
|---|---|---|
| [`split_dev_test.md`](split_dev_test.md) | Split congelado (dev S2–S4, test S5–S17), corrección de la fuga del few-shot y desviaciones declaradas | Firme |
| [`fewshot_sensitivity.md`](fewshot_sensitivity.md) | **Sensibilidad del *few-shot* a la elección de sujetos**: auditoría de los 455 triples (HR 0,41–3,00; EDA 0,26–2,54; SCR 0–3) y piloto exploratorio 7b (S2–S4 reproduce 119/120; S5–S7 y aleatorio B estables; aleatorio A con ejemplar débil baja a 0,825 y Δ`bal` −0,111); brazos diagnósticos, no un split válido. **Extensión H5 (7b y 14b, `C0`/`C4`/`C5`, numérico/texto):** en el 7b `random_a` atenúa la caída textual `C0→C5` de −0,383 a −0,153 (interacción +0,230) pero conserva la dirección; en numérico la interacción es +0,007 y el patrón de H5 se mantiene; coste en cobertura (`C4`/`C5`: 5/10 abstenciones texto, 12/29 numérico). En el 14b (servidor, 720 llamadas) la decisión y cobertura apenas cambian, baja `supported` (texto `C0` 0,819→0,707) y la brecha textual−numérica de coherencia sigue ≈0. **Sensibilidad reducida de H1 (14b, §7.6):** el exceso sobre la referencia se conserva con los tres brazos diagnósticos en `C4`/`C5` (0,371–0,448 frente a 0,361/0,396 de S2–S4; 720 llamadas nuevas, 0 errores). Scripts `scripts/run_fewshot_sensitivity.py` y `scripts/run_fewshot_h5_sensitivity.py` | Exploratorio (7b, 14b y E18 ejecutados, 2026-12-12/15) |
| [`fase2_diseno.md`](fase2_diseno.md) | Diseño de Fase 2: prompts, JSON de salida, configuración del modelo, controles negativos, compuerta | Firme |
| [`prompting.md`](prompting.md) | **Anatomía del prompt y de la respuesta**: notas de tarea/escala, few-shot, bloque de 19 features, esquema, validador, verificador de claims y la pregunta del signo con 5 ejemplos (prompt → respuesta → lectura de H1–H5) | Firme (instrumento) |
| [`fase3_evaluacion.md`](fase3_evaluacion.md) | Diseño de Fase 3: métricas de corrección, calibración, abstención | Firme |
| [`metricas.md`](metricas.md) | **Política operativa de métricas**: panel obligatorio, `F1*` con abstención como error, jerarquía por hipótesis, nulos, agregación por sujeto frente a por ventana y qué no mide el panel | Firme |
| [`degradacion_llm.md`](degradacion_llm.md) | Diseño del barrido de degradación con LLM (condiciones, referencia solo C0, coste) | Firme |
| [`cribado_referencia.md`](cribado_referencia.md) | **Cribado de un segundo corpus**: A1–A3 (referencia) y B (paridad LLM-referencia), por qué B no identifica H1 (el estimando es la diferencia de caídas), auditoría WESAD/UBFC (A2 no discrimina; A3 y B sí; 0,05 es demasiado estricto con 12 sujetos) y procedimiento revisado. Script `scripts/analyze_reference_adequacy.py` | Firme (auditoría) · criterios revisados |
| [`h1_inferencia.md`](h1_inferencia.md) | **Inferencia confirmatoria de H1**: familia de cuatro excesos de `bal*` (7b/14b × C4/C5); RQ2 con dos contrastes modelo × condición en coherencia (14b−7b; `p_Holm` 0,007 numérico y 0,002 textual), interacciones representación × condición y celdas 40/64 descriptivas, LOSO, permutación pareada exacta, Holm y MDE a 80 %. Resultados: LOSO positivo y cambio ≤ 0,030; `p_Holm ≤ 0,002`; MDE 0,084–0,133; H5′ fuera del veredicto. Script `scripts/analyze_h1_inference.py` | Firme (corrección estadística) |
| [`experimento_binario_jerarquia.md`](experimento_binario_jerarquia.md) | Preregistro de la jerarquía binaria: `schmidt` (baseline+amusement) como primaria, sensibilidades 355/498/567, exclusión de temperatura y bootstrap agrupado por sujeto | Firme (especificación) |
| [`repetitions.md`](repetitions.md) | Repeticiones de prompt: diseño, regla de decisión congelada (`R=3` para el agregado, `k≈20` para describir una ventana), resultados de los pilotos, **§9 plan completo pendiente** por brazo, `R` y coste, **§10 varianza de `J`/`R`** en 7B `C5` (`J` sd 0,010/0,007; `R` sd 0,010/0,005; script `scripts/analyze_repetition_coherence.py`) y **§11 réplica acotada ejecutada** (7B/14B textual, `C0`/`C4`/`C5`, semillas 42–44, 6.804 llamadas; el bloque `replica` del script escribe media ± sd, IC bootstrap y acuerdo modal en `repetition_coherence_report.json`; `J` 7B 0,585 ± 0,042 en `C4`, 14B 0,259 ± 0,025, cobertura 14B `C4`/`C5` 0,393/0,388) | Firme (pilotos) · plan de campaña guardado |
| [`h5_relevancia.md`](h5_relevancia.md) | **Coherencia en H5 (tasa de coherencia)**: formulación vigente en `paper/ACL2027` —coherencia sobre afirmaciones con firma, **independiente de la veracidad**; la veracidad es control separado rule-based—; tabla de firma por clase (12 features primarias, 10 sin firma, 1 en sensibilidad), regla de coherencia, métricas, predicciones P0–P4 y falsadores F1–F5 (**P0/P1 gates, P2 mecanística auxiliar, P3 replicación, P4 exploratoria; F2 es falsador de P1, no de H5**); **resultados del diseño primario** (sensibilidad a los conjuntos y eje de selección, §12), blindaje en §12.6 y **composición/modalidad/P0/LOSO/nulo** en §12.1.1. Implementado (`signatures.py`, `claims.py`, `selection.py`, `--coherence-set`) | Firme (especificación congelada) · selección y composición **exploratorias** |
| [`h5_signature_sensitivity.md`](h5_signature_sensitivity.md) | **Sensibilidad de la firma de H5 (post hoc, 2026-12-12)**: `no_eda` (4) y `ecg_only` (3), coherencia por modalidad y media macro, P0 en S2–S4 con LOSO y nulo de composición exhaustivo. El veredicto no cambia, pero la trayectoria depende de la EDA: 7b textual −0,306 → +0,032 sin EDA; 14b numérico +0,120 → −0,066. Scripts `scripts/analyze_signature_p0.py`, `scripts/analyze_coherence_sets.py` y `scripts/analyze_composition_null.py`; suite **1.029** | Exploratorio (2026-12-12) |
| [`h5_firma_empirica.md`](h5_firma_empirica.md) | **Patrón empírico de `C0` para la coherencia (reformulación post-V1, 2026-12-27)**: baseline v1 pooled, **protocolo v2 congelado** (efecto por sujeto, mediana entre sujetos, Wilcoxon y BH-FDR, LOSO anidado; 14/19 features seleccionadas con 12/12 estabilidad y control nulo ≤ 4 vs 14 observadas) y **DREAMT como exploración secundaria y frágil de coherencia en otro corpus y otra tarea, no validación externa** (14 features sin temperatura; 7 seleccionadas con 12/12 estabilidad, tres de aceleración, y nulo medio 0,065; compuerta marginal 0,718; cobertura, índice conjunto y acierto sobre decididas reportados), con WESAD referencia C0 0,894. **Jerarquía descriptiva y exploratoria de RQ2:** dos resultados distintos —índice conjunto `J` como tasa de decisiones coherentes y métrica de calidad de decisión, y coherencia condicionada a canales disponibles como medida de constructo principal (máscara estricta; `C2` conservadora como sensibilidad)—, ambos leídos con cobertura, acierto sobre decididas y pares evaluables; patrón completo como lectura secundaria. En WESAD `J` cae `C0→C4/C5`: 14B numérico 0,741→0,417/0,300; 14B textual 0,741→0,292/0,309 (cobertura 0,425, acierto 0,536); Gemma 2 0,814→0,410/0,269 y 0,804→0,446/0,446; y `R` en la lectura descriptiva por condición cae en `C4` en los seis brazos y en `C5` de forma heterogénea (7B textual 0,831→0,713; 14B numérico 0,762→0,391; Gemma 2 0,913→0,813 y 0,877→0,767). La inferencia principal de cambio aplica la misma máscara de canales a `C0` y a la condición destino y solo deja caída concluyente en 14B numérico (`C4` −0,138 [−0,237; −0,026]; `C5` −0,166 [−0,274; −0,045]); los otros cinco brazos incluyen el cero. `scripts/plot_rq2_trajectories.py` genera la Figura 1 del manuscrito (`V`, `R(c)`, `J`, cobertura por brazo, rejilla 2×3 con numéricos arriba y textuales abajo; 3 tests). En DREAMT `J` cae en `C3` en 7B textual (0,627→0,100), Llama textual (0,706→0,194), MedGemma textual (0,254→0,017) y, en el cuarto brazo `qwen3:14b`, textual 0,329→0,037 con coherencia condicionada 0,463→0,167 y `V` 0,646, y numérico 0,492→0,046 con cobertura 0,075; con `J` balanceado por clase (Llama textual 0,688→0,185; MedGemma textual 0,281→0,022; Qwen3 14B textual 0,308→0,031) y por clase en S9; `C4`/`NC` no evaluables. Los ocho brazos usan respuestas del servidor con Ollama 0.40.6 (auditoría de motor; para `llama3.1:8b` y `medgemma:4b` verificado en los logs de los jobs 16653 y 16692). Scripts `scripts/analyze_empirical_signature.py` (12 tests), `scripts/analyze_empirical_dreamt.py` (9 tests; brazos `qwen3_14b` numérico/textual y auditoría de motor), `scripts/analyze_coherence_companion.py` (9 tests: veracidad, contrarias, condicionada por máscara, emparejado, índice conjunto, balanceo/clase, acierto sobre decididas, bootstrap y delta con la misma máscara) y `scripts/plot_rq2_trajectories.py` (3 tests); los tres analizadores comparativos incluyen `engine_audit` y abortan si mezclan motor o falta procedencia | Exploratorio (2026-12-27/28) · cuarto brazo 14B ejecutado y Figura 1 con ΔR de misma máscara (2026-12-29) |
| [`h5_suficiencia.md`](h5_suficiencia.md) | **Suficiencia en H5**: cuarto eje, preregistro congelado antes de medir. Contraste **citadas − aleatorio emparejado** sobre la misma entrada (mismas features de la respuesta publicada, nunca regeneradas): la entrada citada contiene solo las features que el modelo citó y el control un subconjunto aleatorio del mismo tamaño. Métricas, predicciones P0–P4 y falsadores F1–F5; resultados en §12, cotas de Manski en §12.9. La suficiencia se restringe a `C0` y `C4`; `C5` no es concluyente (Manski [−0,071; +0,083]) | Medido (2026-12-06; alcance revisado 2026-12-12) |
| [`h5_robustez.md`](h5_robustez.md) | **Blindaje de H5 y contraste confirmatorio de RQ2**: dos contrastes modelo × condición en coherencia (14b−7b en numérico y textual; Holm sobre dos; decisión de diseño 2026-12-25), con interacción formal textual−numérico descriptiva; constructo `stress` vs `baseline` (no es `amusement`), nulo de firma, cotas de Manski de suficiencia y estabilidad en tres repeticiones. Sin llamadas nuevas; script `scripts/analyze_h5_robustness.py`; incluye el puntero a la extensión de RQ2 a `gemma2:27b` | Familia confirmatoria RQ2 + blindaje exploratorio |
| [`h5_rq2_gemma.md`](h5_rq2_gemma.md) | **Extensión de RQ2 a una segunda familia (`gemma2:27b`)**: interacciones representación × condición en numérico y texto (`C0`/`C4`/`C5`), 1.701 llamadas nuevas, y **grid completo `C0`–`C5` desde 2026-12-20** (1.134 llamadas nuevas por representación); declaración de desenmascaramiento parcial, contraste principal, Holm, gates P0–P2 y reglas de lectura. Resultado: efecto de condición no monotónico y similar en ambas representaciones (coherencia 0,782/0,864/0,655/0,741/0,820 numérico y 0,751/0,798/0,711/0,727/0,763 textual) y, como dato adicional, sin interacción detectable en coherencia (−0,015 [−0,086; +0,048]) y contrarias (−0,006 [−0,056; +0,051]), n = 12; no cambia la familia confirmatoria Qwen | Ejecutado y analizado (2026-12-17; grid completo 2026-12-20) · efecto de condición descrito por brazo; extensión sin interacción detectable |
| [`h5_auditoria.md`](h5_auditoria.md) | **Auditoría de errores y composición de la veracidad**: AUROC de coherencia frente a confianza y repeticiones, lectura por clase verdadera, control estratificado exacto de la suficiencia (C4 145/151 frente a 4/151; C5 descriptivo, no concluyente), desglose de veracidad por condición, canal y `|z|`, y **H5′** (ΔAUROC de veracidad a veracidad+coherencia: +0,143/+0,075 en el 7b, sin incremento en el 14b). Sin llamadas nuevas; cifras definitivas del servidor (job 17789) | Exploratorio (2026-12-12) |
| [`post_hoc_y_rq2.md`](post_hoc_y_rq2.md) | **Post hoc, circularidad y familia confirmatoria en RQ2**: distingue la historia interna (no se narra en el manuscrito), el estatus epistémico del análisis (descriptivo/exploratorio), la circularidad del patrón derivado de `C0` (consistencia con el corpus, no fisiología), las métricas que corrigen selección y condición (dos resultados —índice conjunto `J` como tasa de decisiones coherentes y métrica de calidad de decisión, y coherencia condicionada como medida de constructo principal—, leídos con cobertura, acierto sobre decididas y pares evaluables; patrón completo secundario), DREAMT como exploración secundaria y frágil en otro corpus y otra tarea (no validación externa) y la auditoría sin etiqueta con alcance offline; incluye lista de comprobación editorial | Referencia conceptual (2026-12-28) |
| [`h5_claims_only.md`](h5_claims_only.md) | **Claims sin decisión (E14)**: ¿los claims, leídos con una regla fija, contienen la decisión publicada? Brazos `R` (regla sobre claims publicados), `S` (solo claims, sin token de decisión) y `N` (permutación por sujeto); regla sobre la firma congelada, `bal_fid` + `gap_bal`, predicciones P0–P4 y las lecturas `H_contiene`/`H_desacopla`/`H_posthoc` | Ejecutado (2026-12-08; 2.058/2.058 llamadas) · `H_desacopla` sostenida |
| [`h5_order.md`](h5_order.md) | **Contraste de orden claims → decisión (E15)**: misma entrada y prompt, solo cambia el orden del bloque de salida. 7b y 14b en `C0`/`C4`, 1.634 llamadas; decisión, `bal`, coherencia propia y cruzada, cambios de lado y bootstrap por sujeto. P0 mecánico y de manipulación. Resultado: 7b 202/840 cambios de lado y Δcoherencia +0,052 [0,031; +0,072], concentrado en `C4`; 14b 16/787 y +0,027 [0,010; +0,044]; no cambia el veredicto de H5 | Ejecutado (2026-12-12) · exploratorio |
| [`piloto_dreamt.md`](piloto_dreamt.md) | **Segunda tarea: estadios de sueño (DREAMT, wearable)**. Preregistro congelado (mapa de canales, ventana de 60 s, exclusión de N3, matriz ausencia/degeneración, tabla de firma con P0, falsadores), **resultados del piloto** (4 sujetos, 960 llamadas con `qwen2.5:7b`) y **comparación con dos modelos más** (960 más cada uno, `medgemma:4b` y `llama3.1:8b`: el único invariante es `NC_absent`, la detección de ausencia como propiedad del par modelo × canal × representación, y la corrección de medición de `verify_claims`) | Ejecutado 2026-11-22/24 (n=4, dirección) |
| [`escala_dreamt.md`](escala_dreamt.md) | **Escala de DREAMT**: cohorte de 12 sujetos congelada antes de generar (regla de disponibilidad ≥ 12 ventanas puras por clase, exclusión de desarrollo/piloto, reparto uniforme sobre 50 candidatos), 10 ventanas por clase, 5.760 llamadas por modelo en las dos vistas, y reglas de lectura con IC bootstrap **sobre sujetos**. Resultados de los tres modelos y del cuarto brazo `qwen3:14b` (job 18788 `GENERATE`, 6 h 00, 55 inválidas recuperables; job 18796 `EVALUATE`): la abstención es del par (modelo, canal, vista), `NC_absent` es el único invariante y ningún brazo alcanza la referencia. **§7.9:** patrón empírico v2 de `C0` (`wake` vs sueño, 14 features sin temperatura; 7 seleccionadas, referencia 0,718) y lectura de patrón completo; **§7.10:** coherencia condicionada a canales disponibles (primaria) y celdas no evaluables `C4`/`NC`; **§5.1/§7.6** procedencia: los ocho brazos de coherencia usan respuestas del servidor con Ollama 0.40.6 (para `llama3.1:8b` y `medgemma:4b` verificado en los logs de los jobs 16653 y 16692); el run local 0.30.7 queda como desarrollo | Final (23.040 respuestas) · v2 exploratorio (2026-12-27/28) · cuarto brazo 14B ejecutado y motor alineado (2026-12-29) |
| [`modelos.md`](modelos.md) | **Modelos del proyecto, consolidado**: inventario de los seis modelos abiertos en uso (digest, tamaño, motor), su papel por dataset y brazo, qué se aprendió (el tamaño no compra capacidad, el formato es del modelo, la abstención depende del par modelo × tarea), qué no se puede afirmar, criterios de incorporación, candidatos con coste, **preregistro de un sondeo externo** (Claude Opus / DeepSeek, 120 llamadas pareadas en `C0`/`C5`, McNemar), **§7.5: tercera familia para H1** (`gemma2:27b`, grid completo en numérico y textual, 2026-12-20) y **§7.6: extensión de RQ2** (efecto de condición descrito por brazo y comparado con Qwen; sin interacción detectable en las dos representaciones) | Firme (inventario) · sondeo externo pendiente |

### Resultados

| Documento | Contenido | Estado |
|---|---|---|
| [`experimentos.md`](experimentos.md) | **Resumen ejecutivo, inventario (E0–E14) y detalle de todos los experimentos** (WESAD, K-EmoCon, PhysioNet, DREAMT); punto de entrada único | Firme |
| [`conclusiones.md`](conclusiones.md) | **Síntesis entre modelos y datasets**: seis resultados transversales (ausencia ≠ inutilidad, trampa de la accuracy, claims locales, representación como modo de fallo, confianza ≠ incertidumbre, calidad específica de la tarea), tabla de replicación cruzada, amenazas a la validez y cinco afirmaciones para el paper | Firme (síntesis) |
| [`evolucion.md`](evolucion.md) | **Sinopsis de la evolución**: cómo cambió el experimento con cada resultado, reorientaciones y registro por sesión | Firme (memoria) |
| [`resultados_degradacion.md`](resultados_degradacion.md) | H1–H6 y H3: corrección, abstención, claims, certeza, indicadores de calidad (4 clases, `qwen2.5:7b`) | **Final** |
| [`resultados_jerarquia.md`](resultados_jerarquia.md) | **Diseño primario**: binario `schmidt` sin temperatura, 424 ventanas, `qwen2.5:7b` vs `qwen3:14b`; empate en limpio, abstención dependiente de la etiqueta del 14b, colapso opuesto con EDA destruida y trampa de la accuracy sobre decididas | **Final (clasificación y H1–H6)** |
| [`resultados_binario.md`](resultados_binario.md) | Matriz 2 modelos × 2 tareas × 5 condiciones (**variante `all` con temperatura**): empate en limpio, fallos opuestos bajo destrucción, trampa accuracy/balanced, H2b dependiente de modelo×tarea y H6 como sustituto de la confianza. El primario `schmidt` sin temperatura está en [`resultados_jerarquia.md`](resultados_jerarquia.md) | **Final (variante `all`)** |
| [`consistencia.md`](consistencia.md) | Compuerta de consistencia fisiológica: 0 % de falsos vetos en limpio, 100 % en datos incoherentes, robustez | Firme |
| [`deriva.md`](deriva.md) | **Deriva de la decisión bajo degradación** (capa de mecanismo): marginal frente al prior con **tasa de reclamación**, matriz pareada `C0→Cx` con descomposición error inducido/preexistente, destino por clase real, flujos de abstención, cruce con claims y **control con la referencia sobre las mismas features**. Incluye el preliminar exploratorio (4 clases) donde el LLM mueve 220/220 ventanas hacia `stress` y la referencia deriva de forma difusa | Implementado · resultados definitivos pendientes (servidor) |
| [`claims_h5.md`](claims_h5.md) | Verificador de claims y certeza lingüística: definiciones y resultados; el eje de **coherencia** está preregistrado en [`h5_relevancia.md`](h5_relevancia.md) e implementado | Firme (método) |
| [`p2_binario.md`](p2_binario.md) | Prompt binario stress/no-stress: resultados | **Exploratorio** |
| [`e12_resultados.md`](e12_resultados.md) | Representación centrada por sujeto (E12) | **Exploratorio** |
| [`p4_calibracion.md`](p4_calibracion.md) | Calibración, temperatura, conformal y rúbrica graduada | **Exploratorio** |
| [`resolubilidad.md`](resolubilidad.md) | Separabilidad de clases, confusor temporal y modelos de referencia | Firme (análisis) |

### Validación externa

| Documento | Contenido | Resultado |
|---|---|---|
| [`p3_kemocon.md`](p3_kemocon.md) | K-EmoCon: por qué no sirve para estrés; arousal/valencia no predecibles | Negativo documentado |
| [`p3_physionet.md`](p3_physionet.md) | PhysioNet/CinC 2017: colapso a `normal` (balanced 0,25 vs 0,55 de la referencia), 0 % de abstención con 103 registros `noisy`, claims 47,6 % contradichos, certeza *mayor* en ruido; la calidad sí es detectable (AUROC 0,873). Re-ejecutado en el servidor (0.40.6) y contrastado pareado con el histórico (0.30.7): 402/403 decisiones idénticas, +6,4 pp de afirmaciones verdaderas y +0,57 de certeza (§5.11). Integrado en `paper/ACL2027` §2.1.4 como control externo de H5, no como corpus de H1 | Negativo documentado (con matices de H6) |
| [`piloto_ubfc.md`](piloto_ubfc.md) | UBFC-Phys: segundo corpus de estrés (BVP 64 Hz + EDA 4 Hz, **sin ECG**); 12 sujetos (6 `test` + 6 `ctrl`), ventanas de 60 s; primaria **EDA-only** (`C0`/`C1`/`C2`), sensibilidad EDA+BVP (`C0`/`C1`/`C2`/`C4`) y diagnóstico BVP-only; H5 fuera de alcance | **Fase 0, piloto, primaria y sensibilidad hechos (2026-12-12):** 12 sujetos, 108 ventanas, 756 prompts; referencias EDA-only **0,938**, EDA+BVP 0,944 y BVP-only 0,757; transferencia sin reentrenar: C2 primaria 0,500, C1 primaria y C4 no evaluables; piloto `C0` 0,653; primaria `C0` **0,625** (recall de estrés 0,278), `C1` 100 % abstención y `C2` 0,500; sensibilidad `C0` 0,618, `C1` BVP-only **0,500**, `C2` 0,514 y `C4` 100 % abstención. El BVP no rescata; brazo externo cerrado con `qwen2.5:7b` (sin 27b). Integrado en `paper/ACL2027` §2.1.3/§3.1.1 y Tabla 3.7 |
| [`piloto_swell.md`](piloto_swell.md) | SWELL-KW: mismo estrés agudo (neutro `N` frente a interrupciones `I` y presión temporal `T`; `R` excluido), ECG+EDA crudos a 2048 Hz; cohorte congelada de 8 sujetos (`PP1`, `PP2`, `PP6`, `PP7`, `PP16`, `PP17`, `PP18`, `PP21`) con orden `I`/`T` equilibrado 4/4, 703 ventanas primarias y 820 de sensibilidad SCL-only; firma 11/12 sin respiración (`NO_RESP_FEATURES`), P0 10/11 y degradación de dos canales `C0`/`C1`/`C2`/`C4` | **Fase 0 ejecutada en local (2026-12-27):** 24/24 crudos `.S00` (~4,10 GiB) con cabecera v204/2048 Hz/8 canales, alineación máx. 0,00122 µS (0 fuera de tolerancia), 2 812 prompts sin fuga (máx. 738 tokens); referencia `ecg_eda` C0 **0,6995** (mínimo; AUROC 0,798), `ecg_only` 0,766 y `eda_only` 0,456; P0 **4/11** falla con ECG invertido respecto a WESAD (confusor de orden `N` primero). Sin llamadas al LLM |

### Literatura y material de apoyo

| Documento | Contenido |
|---|---|
| [`literatura_slip.md`](literatura_slip.md) | Análisis del corpus SLIP y 14 oportunidades experimentales (E1–E14) |
| [`analisisDatasets.md`](analisisDatasets.md) | **Compendio consolidado de datasets** (117 papers), WESAD primero, competidores por hipótesis, papel de PhysioNet/K-EmoCon y justificación de WESAD frente a alternativas |
| [`lecturas.md`](lecturas.md) | **Lecturas prioritarias** (10 papers): por qué importan y versión en español por secciones; PDF en [`lecturas.pdf`](lecturas.pdf) |
| [`SLIP/`](SLIP/) | Índices de literatura (`papers_zoned.json`, `papers_text.json`) |
| [`DimensionesAnalisis.md`](DimensionesAnalisis.md) | Dimensiones de análisis del proyecto (`.pdf` adjunto) |
| [`UsoJSON.md`](UsoJSON.md) | Guía de salidas estructuradas JSON (`.pdf` adjunto) |

### Manuscrito y estrategia

| Documento | Contenido |
|---|---|
| [`award_route.md`](award_route.md) | Ruta por fases para acercar `paper/manuscriptV3` a las prácticas de los papers premiados de ACL: diagnóstico, DREAMT primero, brief de ilustración y traducción al final |

### Memoria operativa

| Documento | Contenido |
|---|---|
| [`AGENTS.md`](../AGENTS.md) | Contexto y memoria del proyecto para agentes y nuevas sesiones |
| [`SESSION_STATE.md`](../SESSION_STATE.md) | Bitácora de la última sesión y punto de continuación |
| [`CHANGELOG.md`](../CHANGELOG.md) | Historial de cambios por versión |

---

## 3. Cómo interpretar los estados

- **Firme**: diseño congelado, sin fuga del conjunto de evaluación, con split
  dev/test declarado. Se puede citar como resultado.
- **Exploratorio**: se usó para decidir el diseño (o se detectó una fuga
  posteriormente). Sirve de contexto y de evidencia de desarrollo, **no** como
  resultado final.
- **Negativo documentado**: se intentó y no funcionó; se conserva porque acota
  el alcance de las conclusiones.

El detalle de qué quedó invalidado y por qué está en
[`split_dev_test.md`](split_dev_test.md) (fuga del few-shot, iteraciones y
desviaciones declaradas).

---

## 4. Dónde están los artefactos

| Artefacto | Ruta |
|---|---|
| Corpus WESAD (canónico, QC, ventanas, features, representaciones) | `results/output/WESAD/INGEST/` |
| Corpus degradado (C0–C5) | `results/output/WESAD/INGEST/degraded{,_features}/{condición}/` |
| Respuestas del LLM (degradación, numérico) | `results/output/WESAD/PHASE2/degradation/` |
| Respuestas del LLM (degradación, textual) | `results/output/WESAD/PHASE2/degradation_text/` |
| Reporte agregado de degradación | `results/output/WESAD/PHASE2/degradation_report.json` |
| Análisis de confusores (temperatura/ACC) | `results/output/WESAD/PHASE2/confounders_report.json` |
| Sensibilidad del *few-shot* (auditoría, E17 y E18) | `results/output/WESAD/PHASE2/fewshot_sensitivity/` y `results/output/WESAD/PHASE2/fewshot_h5_sensitivity/` |
| Corrupción realista (E19) | `results/output/WESAD/PHASE2/realistic_corruption/` |
| Corpus anterior (exploratorio) | `results/output/WESAD/PHASE2/llm_responses/` |
| Validación externa | `results/output/KEMOCON/P3/`, `results/output/PHYSIONET2017/P3/` |

---

## 5. Convenciones técnicas

1. Las rutas se resuelven siempre a través de `processControl.env` (poblado por
   `paramsManager.manageEnv()`). Está prohibido hardcodear `"results"` en
   módulos; los scripts de experimentación usan rutas relativas al repositorio.
2. Los logs se escriben con `writeLog(nivel, logger, mensaje)`.
3. La configuración se lee de `processControl.defaults` y `processControl.env`,
   con `processControl.config` para el documento fusionado global + subject.
4. Los procesos se registran en `PROCESS_REGISTRY` de `main.py` y se importan
   de forma diferida.
5. Las etiquetas (`groundtruth/`) nunca se mezclan con features,
   representaciones ni prompts: hay comprobaciones anti-fuga
   (`assert_no_leakage`) y tests que las verifican.
