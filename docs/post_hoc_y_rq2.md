# Post hoc, circularidad y familia confirmatoria en RQ2

Nota conceptual para no confundir tres problemas distintos al escribir el
manuscrito (y al respondérselos a un revisor): **la historia interna del
proyecto**, **el estatus epistémico del análisis** y **la circularidad del
criterio de coherencia**.

## 1. La historia interna (V1 → V2) no se cuenta

El lector del manuscrito no necesita saber que existió una versión previa del
patrón o del encuadre. Un paper presenta el estudio final como un diseño
coherente. No hay que narrar marchas atrás, análisis abandonados ni etiquetas
«V1/V2»: el patrón fisiológico anterior aparece como sensibilidad en el
apéndice, sin cronología.

Lo que **no** se puede hacer es presentar como prefijado o confirmatorio algo
que se decidió después de ver los datos. La transparencia necesaria no es
histórica, es **epistémica**: basta decir si un análisis es confirmatorio,
secundario, descriptivo o exploratorio.

## 2. Qué es (y qué no es) post hoc

- **Derivar el patrón de `C0` no es post hoc.** Es un procedimiento prefijable:
  se usan etiquetas y características de la condición limpia, sin decisiones
  del LLM, con un algoritmo explícito (efecto robusto por sujeto, Wilcoxon,
  BH-FDR, LOSO anidado, nulo de permutaciones). Puede planificarse antes de
  cualquier experimento.
- **Circularidad no es lo mismo que post hoc.** Usar el mismo corpus para
  derivar el patrón y evaluar la coherencia es reutilización/haces consistencia
  interna, no una decisión temporal posterior. Se mitiga con LOSO anidado, pero
  no convierte el patrón en validación fisiológica independiente. La métrica mide
  **consistencia con el corpus, no con la fisiología**.
- **Sí es post hoc** presentar como prefijado o confirmatorio lo que se eligió
  después de ver resultados (endpoint, subconjunto de características, jerarquía
  de métricas o encuadre de RQ2) sin justificación sustantiva. Las elecciones del
  diseño final se presentan con su justificación sustantiva; la calibración
  epistémica se mantiene declarando RQ2 como descriptiva y exploratoria, no
  confirmatoria.
- **Análisis sobre respuestas ya generadas** significa que el análisis de
  coherencia reutiliza las respuestas de los experimentos de degradación; el
  método lo declara sin narrar la cronología interna del proyecto.

## 3. Familia confirmatoria: qué es y por qué RQ2 no la tiene en la v2

Una **familia confirmatoria** es un conjunto de contrastes fijados de antemano
que decide el veredicto de una pregunta y se corrige por multiplicidad. En RQ1
es clara: los cuatro excesos Qwen (`7b/14b × C4/C5`) con permutación exacta y
Holm.

En RQ2 la v2 se evaluó de forma **descriptiva**, sin familia confirmatoria
adicional. La motivación declarada es que RQ2 no busca una dirección única
(«la coherencia baja con la degradación») sino describir trayectorias que
pueden subir o bajar según modelo y representación; imponer una jerarquía
binaria no estaría justificado y con `n=12` y muchas celdas habría riesgo de
selección y multiplicidad.

**Crítica válida:** la heterogeneidad sí se puede formalizar como contraste no
direccional (interacciones representación × condición, o modelo × condición;
p. ej. `(textual_C5 − textual_C0) − (numérico_C5 − numérico_C0)`). De hecho,
en el proyecto existió una familia confirmatoria de cuatro interacciones con
Holm (y después dos contrastes modelo × condición `14b−7b`). Retirarla tras ver
resultados sin declarar el cambio, o justificarla con «el hallazgo esperado es
heterogeneidad», es una racionalización post hoc. Si esos contrastes estaban
planificados, deben reportarse como secundarios (o confirmatorios si de verdad
lo eran); si no lo estaban, RQ2 debe presentarse explícitamente como
descriptiva/exploratoria y no llamarse «hallazgo» sin matiz.

**Decisión editorial:** el manuscrito describe RQ2 como descriptiva y
exploratoria, reporta la heterogeneidad como **propiedad descriptiva** (no como
hallazgo inferencial) y recupera los contrastes de interacción/modelo como
análisis secundario con patrón alternativo, aclarando que no cambian el
carácter descriptivo de la lectura principal con el patrón empírico. No se
narra V1/V2.

## 4. Métricas que corrigen la selección y la condición

La coherencia bruta puede subir porque el modelo se abstiene y se calcula solo
sobre las ventanas que decide, y puede bajar porque el modelo describe
correctamente un canal que la degradación dejó ausente o plano. Por eso se
reportan siempre:

La jerarquía aprobada es explícita y se lee como descriptiva y exploratoria:
distingue dos resultados —`J` (calidad de decisión) y `R` (constructo)—, y
ambos se leen con cobertura, acierto sobre decididas y pares evaluables;
ninguna métrica sustituye a la otra.

- **índice conjunto `J`** (tasa de decisiones coherentes; métrica de calidad de
  decisión): fracción de todas
  las ventanas cuya decisión válida está respaldada por una mayoría estricta de
  sus afirmaciones con firma en canales disponibles (`n_confirming > n_against`;
  empates o ventanas sin firmas no cuentan). Se lee junto con cobertura,
  acierto sobre decididas y `R` condicionada; nunca se presenta como coherencia
  pura;
- **coherencia condicionada a canales disponibles** (medida de constructo
  principal):
  solo entran las afirmaciones con firma cuyo canal, asignado por el prefijo
  canónico de la métrica (`ecg_`/`eda_`/`resp_`/`acc_`/`temp_`), no está
  intervenido en la condición. La máscara **estricta** excluye canales ausentes
  o aplanados y conserva la EDA parcial en `C2_partial_eda`; la
  **conservadora** excluye además cualquier canal parcial. En DREAMT `C4` y `NC`
  quedan sin canales evaluables en la práctica;
- **coherencia de patrón completo** (secundaria): la definición anterior sin
  condicionar por canal; se conserva en el suplemento como compatibilidad y
  lectura descriptiva;
- **coherencia emparejada**: sobre ventanas decididas en `C0` y en `Cx`;
- **cobertura** (ventanas con decisión válida sobre el total) y **acierto sobre
  decididas** (`balanced accuracy` restringida a decisiones válidas), con
  denominadores visibles ($n_J/n$, pares con firma, $n_{\mathrm{dec}}$, total);
- **delta emparejado por sujeto** con bootstrap percentil agrupado por sujeto
  (2.000 remuestreos, semilla 0), para separar la caída de la composición de
  ventanas decididas;
- **inferencia principal de cambio con la misma máscara**: se re-evalúa `C0`
  con la máscara de la condición destino y se emparejan las ventanas decididas,
  de modo que `ΔR = R_x - R_0(C0, máscara destino)` aísla el cambio de
  comportamiento de la composición de afirmaciones que introduce la máscara.
  El delta por condición con su propia máscara queda como comparación
  descriptiva.

En DREAMT, por el desbalance `wake`/sueño (120/360), se reportan además `J`
balanceado por clase (media macro) y `J` por clase; los IC completos por celda
están en el suplemento (S6 y S9). El caso del 14B textual en `C5` es el ejemplo
canónico de que la métrica bruta no basta: coherencia bruta 0,903, decide el
42,5 % de las ventanas, `J` condicionado 0,741→0,309 [0,247; 0,378], cobertura
0,998→0,425 (424→180 ventanas) y acierto 0,880→0,536. El índice 0,741→0,410
corresponde a la lectura secundaria de patrón completo, no al primario. En la
lectura descriptiva por condición (cada una con su máscara), la caída de `R` en
`C4` es significativa en los seis brazos y en `C5` es heterogénea: significativa
en 7B textual, 14B numérico y Gemma 2 numérico, mientras 7B numérico, 14B
textual y Gemma 2 textual tienen intervalos que incluyen cero. Al igualar la
máscara entre `C0` y la condición destino, solo el 14B numérico conserva una
caída concluyente (`C4` −0,138 [−0,237; −0,026]; `C5` −0,166 [−0,274; −0,045]);
los otros cinco brazos incluyen el cero.

## 5. Circularidad y construcción del patrón

- El patrón se deriva de `C0` del mismo corpus que audita: es relativo al
  endpoint y al corpus, no una firma fisiológica universal.
- En WESAD incluye `ecg_n_beats` (recuento) y tres variables de respiración, y
  excluye `resp_rate_bpm` por FDR; puede capturar artefactos del protocolo
  (habla, aritmética, respiración, recuento).
- En `C4`/`C5`, un modelo que describa fielmente la EDA plana y decida por el
  ECG ya no se penaliza con la coherencia condicionada a canales disponibles
  (las afirmaciones sobre la EDA ausente o aplanada salen del numerador y del
  denominador). La caída restante mezcla error de decisión y pérdida de
  cobertura, no la descripción de un canal intervenido; la lectura de patrón
  completo queda como secundaria.
- Decirlo explícitamente: **mide consistencia con el corpus, no con la
  fisiología**.

## 6. DREAMT: exploración secundaria y frágil, no co-primaria

DREAMT se presenta como exploración secundaria en otro corpus y otra tarea,
con otros sensores y otro endpoint; no es validación externa, no testa RQ1 (no
supera el cribado A3 y B) y se reporta como exploración frágil de coherencia.
Es frágil
como soporte: compuerta 0,718 apenas sobre 0,70; tres de siete signos son de
aceleración (vigilia frente a sueño es casi movimiento); MedGemma se mueve en
0,929–1,000 con denominadores dispares; varias celdas no son evaluables (`C1`
del 7B textual sin pares, 0 decisiones de 480; `C4`/`NC` sin pares). Las tasas
altas pueden convivir con cobertura o índice conjunto bajos: Llama textual en
`C3` cae de 0,706 a 0,194 de índice conjunto condicionado (0,200 en patrón
completo secundario) y MedGemma textual mantiene 0,933 de coherencia (15 pares)
pero baja el índice conjunto de 0,254 a 0,017 y el acierto sobre decididas de
0,576 a 0,506; su `J` balanceado por clase cae de 0,688 a 0,185 (Llama textual)
y de 0,281 a 0,022 (MedGemma textual). El cuarto brazo `qwen3:14b` añade
la caída más marcada en `C3` textual (coherencia condicionada 0,463→0,167, `J`
0,329→0,037, cobertura 0,292) mientras la veracidad sigue en 0,646, y en
numérico cae a `J` 0,046 en `C3`; no cambia la lectura de fragilidad. Los ocho
brazos comparten las respuestas del servidor con Ollama 0.40.6 (auditoría de
motor; para `llama3.1:8b` y `medgemma:4b` verificado en los logs de los jobs
16653 y 16692), de modo que la comparación entre brazos es homogénea en motor.
Debe presentarse como
exploración secundaria y frágil, sin sostener la conclusión principal ni
constituir evidencia de generalidad. No se intenta rescatar DREAMT con un
subanálisis ad hoc sin aceleración; cualquier análisis así sería exploratorio y,
si la compuerta cae, confirmaría que no puede sostener generalidad.

## 7. Auditoría sin etiqueta y alcance offline

- Aplicar la auditoría a una respuesta nueva **no requiere etiqueta**: la
  veracidad se calcula contra la entrada; la coherencia usa la dirección de las
  afirmaciones, la clase decidida y el patrón ya derivado. Las etiquetas solo
  se necesitan para derivar el patrón una vez y para validar la auditoría.
- Límite: el análisis post-data de AUROC muestra que la coherencia no es un
  detector general de errores y solo añade sobre la confianza en el 7B
  degradado. Por tanto es una **auditoría offline de cualificación**, no un
  monitor en línea ni un «criterio para confiar» ya validado.
- Se declara en limitaciones: la evaluación es sobre registros grabados, no en
  streaming, y el patrón no se probó con sujetos, dispositivos ni corpus nuevos.
- Prueba prospectiva pendiente: derivar el patrón en WESAD y aplicarlo sin
  recalibrar a un corpus nuevo (p. ej. StressID) con protocolo e hipótesis
  fijados antes de medir.

## 8. Lista de comprobación antes de enviar

1. ¿Hay alguna frase que llame «hallazgo» o «confirmatorio» a RQ2 sin
   contraste fijado de antemano?
2. ¿Se reportan `J` (tasa de decisiones coherentes; calidad de decisión) y `R`
   condicionada a canales disponibles (medida de constructo principal) como dos
   resultados distintos, leídos con cobertura, acierto sobre decididas y
   denominadores/IC completos, con el patrón completo como lectura secundaria?
3. ¿Se dice explícitamente que el patrón mide consistencia con el corpus y no
   con la fisiología?
4. ¿DREAMT se presenta como exploración secundaria en otro corpus y otra tarea,
   no validación externa, frágil y sin sostener la conclusión ni la generalidad,
   y se declaran la compuerta marginal, el confusor de movimiento y las celdas
   no evaluables?
5. ¿La conclusión formula la inferencia como «los datos apuntan a» y no como
   mecanismo demostrado?
6. ¿Se declara que la auditoría no necesita etiqueta al aplicarse, pero que no
   está validada como monitor en línea ni en corpus nuevos?
7. ¿Se evita narrar la cronología V1→V2? Basta con el estatus epistémico.
8. ¿El método incluye un registro visible de estatus (confirmatorio de RQ1,
   descriptivo principal de RQ2, secundario/exploratorio y DREAMT frágil), sin
   presentar RQ2 como confirmatoria, y el abstract evita el inventario de brazos
   y el lenguaje causal fuerte?
9. ¿Se declara la robustez estocástica parcial (una repetición en el corpus
   primario; varianza de `J`/`R` en 7B `C5` y en la réplica textual 7B/14B de
   `C0`/`C4`/`C5` con semillas 42–44, acuerdo 1,000 en 14B `C5` y abstención
   unánime en 14B `C4`/`C5`, sin paráfrasis completa del prompt), la
   justificación de modelos y cuantización, la disponibilidad diferida de
   código y datos (publicación anónima al aceptarse y solicitud para revisión) y
   la plantilla literal del prompt con su esquema JSON en el apéndice?
