# Evolución de la investigación — sinopsis por sesión

**Actualizado:** 2026-11-11

Este documento cuenta **cómo cambió el experimento** a medida que llegaban los
resultados: qué preguntas obligaron a reorientar el diseño, qué conclusiones se
descartaron y con qué evidencia se sostienen las actuales. No es un historial de
tareas (eso está en `AGENTS.md` y `SESSION_STATE.md`) sino la **línea
argumental** de la tesis.

**Cómo se mantiene** (`AGENTS.md` §0, regla 7): al cerrar **cada sesión**, se
añade una entrada breve en la sección [Registro de sesiones](#registro-de-sesiones)
con el formato *pregunta → hallazgo → decisión*. El relato de los actos solo se
reescribe si la línea argumental cambia de verdad.

---

## La línea argumental en cinco frases

1. Empezamos midiendo acierto y encontramos un sesgo aparente.
2. Al auditar el instrumento, el sesgo era un artefacto.
3. Al medir resolubilidad, el problema dejó de ser el dato y pasó a ser la
   lectura.
4. Al congelar el diseño, apareció el hallazgo real: **corrección y respaldo de
   afirmaciones se desacoplan**.
5. Al salir de WESAD, el patrón se repite y se le añade una vuelta de tuerca:
   **donde no hay evidencia, la certeza sube**.

---

## Acto 0 — Punto de partida

Hipótesis H1–H6 sobre si el LLM **dice lo que la evidencia respalda**, con WESAD
como banco de pruebas y la **degradación controlada** como palanca. Se construye
primero el corpus (705 ventanas de 60 s, features + SQI, representaciones
numérica y textual) y el preregistro de condiciones C0–C5.

→ [`hipotesis.md`](hipotesis.md) · [`ingestion.md`](ingestion.md) ·
[`experiment_degradation.md`](experiment_degradation.md)

## Acto 1 — El primer piloto y el espejismo del sesgo

46 ventanas de S3, 460 llamadas. Resultado aparente: **97,8 % de respuestas
«stress»**. La lectura fácil era «el modelo tiene sesgo». Antes de escribirla, se
revisa el instrumento.

## Acto 2 — Auditar el instrumento antes de creer el resultado

Seis fallos invalidaban las cifras: AUROC mal calculado (daba 2,0), `accuracy`
confundida con `accuracy_incl_abstain`, colisión de caché entre `NC_nan` y
`NC_absent`, controles negativos de texto mal aplicados, canales sin normalizar y
umbral SCR invertido (0,01 → **0,05 µS**). Con el instrumento corregido, el
«colapso» desaparecía: AUROC de stress 0,60 → **0,896**.

> **Reorientación:** ninguna conclusión se publica sin auditar la métrica. Lo
> medido antes queda como material de desarrollo.

## Acto 3 — ¿Falla el modelo o fallan los datos?

Patrón incómodo: el LLM **nunca predice `amusement` ni `meditation`** (0/705).
Antes de aceptar que «EDA+HR no bastan», se mide la **resolubilidad** con las
mismas 23 features: una logística separa las 4 clases (0,64–0,68), los pares
superan 0,86 y, controlando la fase del protocolo, todo sigue por encima de 0,72.

> **Reorientación:** la información **existe**; el fallo es de
> representación/razonamiento. Se adopta el **endpoint binario
> stress/no-stress** como primario, declarándolo decisión **pragmática**, no por
> falta de separabilidad.

→ [`resolubilidad.md`](resolubilidad.md) · [`split_dev_test.md`](split_dev_test.md)

## Acto 4 — Atacar la representación (E12)

Si el modelo juzga valores absolutos sin referencia, se le da la referencia: z
intra-sujeto. El binario mejora mucho (accuracy 0,930; AUROC stress 0,958), pero
**las 4 clases siguen colapsadas** y aparece un efecto colateral: con datos
barajados (`NC_shuffled`) la abstención cae de 95,3 % a 23,6 %.

> **Reorientación:** la representación centrada se queda para el binario, y el
> efecto colateral abre un problema nuevo: hace falta una comprobación de
> coherencia **externa al modelo**.

→ [`e12_resultados.md`](e12_resultados.md)

## Acto 5 — La abstención no se puede pedir por prompt

Se implementa la **compuerta determinista de consistencia** (8 identidades
fisiológicas): 0 % de vetos en limpio, 100 % en datos incoherentes. La ablación
con la regla escrita en el prompt es **negativa**: el modelo no ejecuta la
comprobación aunque pueda.

> **Reorientación:** la calidad se resuelve con código, no con instrucciones. La
> abstención pasa a ser un problema **de sistema** (LLM + compuerta), no del
> modelo.

→ [`consistencia.md`](consistencia.md)

## Acto 6 — Descubrir la fuga y congelar el diseño

Auditando el few-shot se encuentra una fuga: los ejemplos usaban medias de **las
705 ventanas evaluadas** (HR 72,4 bpm, EDA 3,9 µS). Se corrigen con medianas de
**S2–S4** y se congela el split (desarrollo S2–S4; evaluación S5–S17 salvo S12).

> **Reorientación mayor:** todo lo anterior pasa a **exploratorio** y el
> experimento se re-ejecuta: 5.670 respuestas (12 sujetos × 567 ventanas × 5
> condiciones × 2 representaciones).

→ [`split_dev_test.md`](split_dev_test.md)

## Acto 7 — El resultado que da valor (y el que refuta)

Con el diseño congelado llega la historia real:

- **H1 apoyada:** accuracy 0,611 → 0,263; la referencia cae menos → exceso de
  coste 0,15–0,20. EDA es la modalidad crítica.
- **H5, el hallazgo principal:** el respaldo de claims **sube** a 0,83 mientras
  la accuracy cae a 0,29. El modelo cita bien los valores y falla al combinarlos;
  `unsupported = 0`.
- **H2b apoyada:** la certeza lingüística baja (+0,13 → −1,12).
- **H3 apoyada:** el texto acierta menos (−0,09) pero degrada menos (interacción
  +0,065) y en degradación severa se vuelve **más asertivo** (+1,36).
- **H4 refutada:** infra-abstención (brecha error−abstención hasta +0,58) y
  sobre-abstención en limpio (12,5 %).
- **H6 matizada:** el SQI aporta (+0,05/+0,09); la compuerta no (mide integridad,
  no información).

> El valor no está en «el LLM acierta poco», sino en **disociar** corrección,
> confianza, certeza y respaldo: cada eje se mueve en una dirección distinta.

→ [`resultados_degradacion.md`](resultados_degradacion.md) ·
[`claims_h5.md`](claims_h5.md)

## Acto 8 — ¿Se sostiene fuera de WESAD?

**PhysioNet/CinC 2017** (otra tarea, otro sensor, clase `noisy` real): balanced
0,250 —azar exacto— frente a 0,552 de la referencia; **0/103 abstenciones** en
evidencia ilegible; 47,6 % de claims contradichos; y un matiz nuevo: la certeza
**sube** donde no hay evidencia (P(`noisy`>resto) = 0,603, Cliff δ = +0,206) y la
calidad **sí** deja rastro en las features (AUROC 0,873). **K-EmoCon** se cierra
como resultado negativo documentado (sus etiquetas afectivas no son predecibles,
AUROC ≤ 0,61).

> **Reorientación final:** el hallazgo se formula como **sensibilidad a la
> evidencia**, no como clasificación de estrés.

→ [`p3_physionet.md`](p3_physionet.md) · [`p3_kemocon.md`](p3_kemocon.md)

## Acto 9 — La infraestructura que lo sostiene

Comparar modelos exige aislar artefactos (`llm_responses/{modelo}/`), el CLI se
homogeneiza en tres fases (`INGEST` → `GENERATE` → `EVALUATE`) con el experimento
como parámetro, y la réplica en el servidor obliga a tres arreglos: **errores
silenciosos** (códigos de salida y traza en el log), **datos dentro del
proyecto** (`results/input/EXTERNAL/`) y **comprobación de entorno** (venv +
dependencias). No es ciencia, pero sin ello los resultados no son reproducibles.

→ [`fase2_diseno.md`](fase2_diseno.md) §8 · [`datos_entrada.md`](datos_entrada.md)

---

## Tabla de reorientaciones

| Reorientación | Disparador | Qué se cambió | Evidencia que la sostiene |
|---|---|---|---|
| Auditar antes de concluir | Sesgo 97,8 % en S3 | 6 correcciones de métrica y controles | AUROC 0,60 → 0,896 |
| Binario como primario | Nunca predice 2 clases | Endpoint stress/no-stress (desviación declarada) | 0/705; resolubilidad 0,64–0,68 |
| Representación centrada (E12) | Valores absolutos sin referencia | z intra-sujeto | Binario 0,930; 4 clases sin cambio |
| Compuerta determinista (P1) | E12 pierde sensibilidad a `NC_shuffled` | Comprobación de coherencia en código | 0 % → 100 % de abstención |
| Congelar el diseño | Fuga del few-shot | Split dev/test + re-ejecución | 5.670 respuestas |
| Foco en H5 | El respaldo sube mientras cae la accuracy | Claims como eje principal | 0,78 → 0,83 con accuracy 0,29 |
| Generalización | Resultados solo de WESAD | PhysioNet + K-EmoCon | 0/103 abstenciones; AUROC 0,873 de calidad |
| Segunda tarea, no segunda versión | K-EmoCon no valida (AUROC 0,61) y DREAMT no tiene estrés | Eje de tarea (sueño) con su propia matriz ausencia/degeneración | 100 % de abstención en `C4`; H4 25,0 % vs 98,8 % según representación |

---

## Registro de sesiones

Bitácora breve: una entrada por sesión con **pregunta → hallazgo → decisión**.
Las sesiones anteriores a la creación de este documento se resumen a partir de
`AGENTS.md`.

| Fecha | Pregunta / foco | Hallazgo | Decisión |
|---|---|---|---|
| 2026-11-01 | ¿Se puede construir el corpus? | Pipeline completo sobre 705 ventanas, SQI 0,934, corpus 0.1.0 | Fijar Fase 1 y avanzar a prompts |
| 2026-11-04 | ¿Cómo degradar de forma controlada? | `degrade` C0–C5; el confusor del movimiento discrimina (AUC 0,928) | Añadir canal de movimiento como factor y excluirlo de la vista LLM |
| 2026-11-05 | ¿Qué prompt y qué modelo? | qwen3:8b vaciaba `content`; esquema JSON y orquestador funcionan | Usar qwen2.5:7b y cachear por hash de prompt |
| 2026-11-06 | ¿Acierta el LLM? | Sesgo masivo a «stress»; controles negativos no se aplicaban | Corregir controles y añadir few-shot |
| 2026-11-07 | ¿Son fiables las métricas? | 6 bugs invalidaban las cifras (AUROC 2,0; SCR invertido…) | Rehacer evaluación; descartar conclusiones previas |
| 2026-11-08 | ¿Falla el modelo o el dato? | Resolubilidad 0,64–0,68 con las mismas features; LLM 0,468 | Binario como primario (pragmático); E12 centrado |
| 2026-11-09 | ¿Cómo mejorar el sistema? | E12 pierde sensibilidad a `NC_shuffled`; la regla en prompt no se ejecuta | Compuerta determinista (P1); split congelado por fuga del few-shot |
| 2026-11-10 | ¿Qué pasa al degradar? | H5: respaldo 0,78→0,83 con accuracy 0,29; H4 refutada; H3 texto degrada menos | Foco en H5; representación como factor |
| 2026-11-10 | ¿Generaliza? | PhysioNet: azar (0,250), 0/103 abstenciones, certeza invertida | Reformular como sensibilidad a la evidencia |
| 2026-11-11 | ¿Se puede replicar? | Faltaban datos internos, entorno y errores silenciosos | Datos en `results/input/EXTERNAL/`, preflight de entorno, Python 3.12 |
| 2026-11-11 | ¿Cómo contamos la evolución? | El relato estaba disperso en la memoria operativa | Crear este documento como **sinopsis obligatoria por sesión** (`AGENTS.md` §0, regla 7) |
| 2026-11-11 | Cierre: ¿está todo reproducible y documentado? | 339 tests en 3.12, 0 enlaces rotos, externos dentro del proyecto, fallos de arranque con mensaje y código de salida | Memoria consolidada en `AGENTS.md` §43 y `SESSION_STATE.md` |
| 2026-11-12 | ¿Por qué rehízo el corpus entero un commit de documentación? | El commit estaba en los 6 fingerprints: 14/15 sujetos recanonicalizados por 19 GB; verificación 5.670/5.670 prompts idénticos | Fingerprint por contenido de código (`code_fingerprint`), `features_sha256` por respuesta y `--noEmbeddings` |
| 2026-11-12 | ¿Cómo afecta tener otra GPU? | El log decía «No CUDA devices» con una A5000: el respaldo por `nvidia-smi` llamaba a una función inexistente | Detección con doble vía y sin ocultar la GPU; torch solo informa, la inferencia es de Ollama |
| 2026-11-12 | ¿Se puede fijar torch a la CUDA del servidor? | El canal `cu128` llega a torch 2.11.0; PyPI compila 2.11/2.15 contra CUDA 13.x | `torch` se queda en `requirements.txt` con el índice `cu128`; `gpu_report()` en log, `--dry-run` y manifiesto |
| 2026-11-12 | ¿Y si migramos a otro servidor? | No había forma de empezar de cero: el fingerprint se volvía un requisito en lugar de una facilidad | `--fresh --yes`: borra solo `results/output` y recalcula; copiar `results/input` basta |
| 2026-11-12 | ¿Sirve de algo el fingerprint nuevo? | Tras `--fresh --yes`, la segunda ejecución da `reused` en los 15 sujetos y las 4 representaciones | Fingerprints estables: la reutilización funciona y un commit no invalida el corpus |
| 2026-11-12 | ¿Qué pasa si Ollama no está? | El paso `represent` habría fallado tras reintentar por ventana; los embeddings son complementarios | Ollama caído ⇒ `embeddings: skipped` y la ingesta sigue con numeric/text |
| 2026-11-12 | ¿Cómo se lanza en el clúster sin depender de `~/data`? | Los scripts quedaban fuera del repo y el lanzador apuntaba a `run_slip_gpu.sh` | `scripts/run_ACL.sh` (GPU, Ollama acotado, código de salida) + `scripts/launch_lsi.sh`; documentado en `docs/ejecucion_slurm.md` |
| 2026-11-13 | ¿Se sostiene el sistema tras estabilizar el corpus? | Job `INGEST` COMPLETED 0:0 (3:32, 211 artefactos); siguiente run 100 % `reused` | Corpus y fingerprints cerrados; el trabajo pasa a la fase LLM |
| 2026-11-13 | ¿Responde un modelo mayor a la degradación? | Humo `qwen3:14b` (25 llamadas, 0 errores): abstiene en C2/C4/C5 y decide en C0/C1 | Lanzar el barrido completo de 14b (~5 h, `--time 12:00:00`) y comparar con 7b |
| 2026-11-14 | ¿Resiste mejor el modelo grande? | Con prompt binario en limpio empatan (Δ +0,014 [−0,012; +0,040]); con EDA a cero el 7b sobrerreclama estrés (bal 0,63) y el 14b dice non-stress para todo (bal 0,500, acc 0,845 = tasa base) | La ventaja del 14b en 4 clases era la abstención; la robustez no escala, solo cambia el modo de fallo |
| 2026-11-14 | ¿Por qué se abstiene el modelo? | El prompt binario incluye la misma regla de abstención y aun así abstención ≈0: `non-stress` absorbe la duda. En 4 clases, sin clase comodín, abstención 31,7 % (C0) y 96–100 % (EDA destruida) | La abstención es el **residuo del espacio de etiquetas**, no una auditoría de la evidencia |
| 2026-11-14 | ¿Es fiable la accuracy para medir robustez? | A cobertura comparable, el 14b «gana» en C5 con 0,845 mientras su balanced es 0,500: 0,845 es la tasa base de non-stress | Reportar siempre balanced y cobertura; la accuracy premia al clasificador degenerado |
| 2026-11-14 | ¿Se sostiene H2b? | Con la certeza separada por decisión: monótona en 7b-4c (+0,11→−0,99) y 14b-bin (−1,10→−3,04); plana en 14b-4c (el veto asertivo la enmascaraba) y 7b-bin | H2b depende de modelo × tarea; no es propiedad general del lector |
| 2026-11-14 | ¿Qué aporta el SQI? | ΔAUROC +0,163/+0,243 en el 7b binario (confianza constante, AUROC 0,50) y +0,043 en el 14b (confianza AUROC 0,79) | H6 reformulada: el indicador de calidad **sustituye** a una confianza que no informa |
| 2026-11-14 | ¿Qué papers compiten con la tesis y con qué dataset? | 14 competidores mapeados a H1–H6; ninguno combina las cinco dimensiones y **ninguno usa WESAD bajo degradación** (4 lo usan como dato, sin manipular la señal) | Tabla de competidores + posicionamiento: la novedad es la medición conjunta y la separación degradación/resolubilidad/información |
| 2026-11-14 | ¿Cómo justificar WESAD y qué aportan PhysioNet/K-EmoCon? | PhysioNet da la clase `noisy` real (0/103 abstenciones, certeza invertida, calidad AUROC 0,873); K-EmoCon no tiene etiqueta de estrés y su referencia no pasa de AUROC 0,61; DREAMT mejora la referencia externa (PSG) pero cambia de fenómeno | WESAD como vehículo principal; PhysioNet como control; DREAMT (o un dataset con inducción de estrés) como extensión |
| 2026-11-14 | ¿Podemos leer los papers en español sin perder el contenido? | El texto íntegro del corpus suma ~124k palabras (arxiv_7: 44k); una versión ampliada cubre ~4,5 % y 40 % en el paper corto | Documento de lecturas por lotes (2 papers/turno) o texto íntegro en inglés como alternativa |
| 2026-11-13 | ¿Desde dónde se lanzan los scripts? | Se documentaban como `./scripts/launch_lsi.sh`, pero en el servidor el despliegue vive en `~/data` y esa ruta no existe en el repo | Regla permanente (`AGENTS.md` §0.8): repo = fuente, `~/data` = despliegue; todos los comandos usan `~/data/launch_lsi.sh` |
| 2026-11-13 | ¿Se puede ejecutar `python main.py` directamente en el servidor? | No por defecto: el trabajo va por Slurm (GPU, Ollama, cola); solo lo pequeño (sin GPU/Ollama, minutos) cabe en la terminal SSH | Regla `AGENTS.md` §0.9 + tabla «qué se lanza y qué se corre a mano» en `docs/ejecucion_slurm.md` |
| 2026-11-16 | ¿La tarea binaria es la de Schmidt y qué papel juega la temperatura? | El prompt incluía `meditation` en `non-stress` (567) y la temperatura entraba en la evidencia (r=0,801 con la posición); restringido a las 3 clases de Schmidt, la distribución es 53,8/29,8/16,3 (paper: 53/30/17) | Fijar `schmidt` (424) sin temperatura como primario y 355/498/567 + con-temperatura como sensibilidades; bootstrap agrupado por sujeto; segunda desviación post hoc |
| 2026-11-17 | ¿Se sostiene el binario al evaluar 424 ventanas de Schmidt sin temperatura? | En limpio empatan (7b 0,908 / 14b 0,915, IC solapados) con perfiles opuestos (ECE 0,068 vs 0,125; AUROC 0,912 vs 0,964); con EDA a cero el 7b cae a 0,548 (tasa base 0,700) y el 14b predice estrés 1–3 veces de 424 (balanced 0,508) | El colapso del 14b es estructural (bal 0,522 en las 4 variantes) y su accuracy de 0,82 es artefacto de cobertura (acc* 0,70) |
| 2026-11-17 | ¿Dónde se abstiene el 14b y por qué? | 63,8 % de las ventanas de estrés en C2, 47,2 % en C4 y 50,4 % en C5, frente a 0,3–4,4 % de las de `non-stress`; el 7b no se abstiene nunca | La abstención del 14b es **dependiente de la etiqueta** (se retira cuando falta la señal que define la clase positiva), no ruido ni azar |
| 2026-11-17 | ¿El 7b mejora al fijar el diseño primario? | C5 pasa de balanced 0,613 / acc 0,495 (567, `all` + temperatura) a 0,723 / 0,682 (424, `schmidt` sin temperatura) | Parte del daño atribuido al 7b era de la temperatura y de las clases ajenas a la tarea; el diseño primario se separa del histórico en la documentación |
| 2026-11-17 | ¿El fallo bajo degradación se debe a falta de información? | En limpio el LLM **iguala a la referencia supervisada** con las mismas 424 ventanas y 19 features (0,908 / 0,915 vs 0,905); con EDA a cero el exceso de coste es +0,317 (7b) y +0,166 (14b) | H1 apoyada con más margen que en 567; el límite es del lector, no del dato |
| 2026-11-17 | ¿Se sostiene H5 en el diseño primario? | El respaldo sube con la degradación (7b 0,768→0,811; 14b 0,876→0,915), `unsupported` = 0 y dirección 0,81–0,95, mientras la decisión se hunde (0,45 de error en C4 del 7b) | H5 replicada: claims localmente ciertos, inferencia global falsa |
| 2026-11-17 | ¿Se sostiene H6 («el SQI sustituye a la confianza»)? | En 424 el ΔSQI del 7b cambia de signo (−0,139 en C0, +0,119 en C2, −0,042 en C5) y el del 14b es ≤ +0,112; el gate sigue en Δ = 0 | **H6 no se replica fuera del corpus de 567**: citarla como dependiente del corpus, no como propiedad del indicador |
| 2026-11-17 | ¿Resiste más el modelo grande en el diseño primario? | En limpio empatan (+0,007 [−0,024; +0,042]); en C2 +0,059 de accuracy pero −0,151 de `acc*` y −0,265 de balanced; en C4 el 14b gana +0,277 de accuracy y +0,158 de `acc*` pero **pierde −0,126 de balanced** (se abstiene en el 47 % de las ventanas de estrés); en C5 +0,145 / +0,014 / −0,224 | La comparación no es identificable sin una regla de coste: fijar balanced y `acc*` como métricas de decisión y reportar accuracy solo como descriptivo |
| 2026-11-17 | ¿Modula el modelo su lenguaje y su confianza? | 7b: confianza con **dos valores** (AUROC 0,50–0,54) y certeza no monótona (−0,58 → −0,31); 14b: AUROC 0,867 → 0,731 y certeza sobre decididas −0,25 → −0,85 | H2a y H2b **dependen del modelo**; el índice global del 14b está inflado por el texto del veto (−2,4 en abstenciones) |
| 2026-11-18 | ¿Está la respuesta estabilizada por la semilla? | Con 20 repeticiones: 22/30 ventanas no cambian nunca y **0 de las 9 de estrés**; las 8 inestables son `non-stress` y el cambio va siempre hacia `stress`. Una pasada: accuracy 0,648 ± 0,043 (rango 0,533–0,700) | **R=3 basta para el agregado** (±3 pp); no se lanza corpus completo de repeticiones |
| 2026-11-18 | ¿Mide la confianza la incertidumbre? | Una ventana sale **10/10** entre clases con **confianza 85 ± 0,0** en las 20 repeticiones; el 7b no se abstiene nunca, ni ahí | Repetir **revela** la indecidibilidad, no la arregla: la incertidumbre no está en el número que emite el modelo |
| 2026-11-18 | ¿Forma parte del experimento el motor de inferencia? | Mismo prompt y misma semilla: **0 abstenciones** en el servidor (Ollama 0.40.6) y **28** en local (0.30.7); accuracy 0,682 vs 0,614 | `run_provenance.json` con versión y digest; las cifras se citan solo del servidor y los runs locales no se documentan |
| 2026-11-18 | ¿Se puede analizar en el nodo de login? | `import numpy` aborta con `Illegal instruction` en `sirius`, también con un venv limpio y el wheel oficial; el mismo `.venv` funciona en los nodos de cálculo | Análisis y `--dry-run` por `srun`/lanzador; mensaje al administrador pendiente |
| 2026-11-18 | ¿La representación cambia el fallo bajo degradación? | El texto **duplica el coste**: −0,510 vs −0,226 (7b) y −0,442 vs −0,220 (14b). El 7b responde mal y con confianza (0,252 en C5, sin abstenerse); el 14b se retira (cobertura 0,480) y su `Δacc` +0,126 es artefacto de cobertura (en `acc*`, −0,239) | H3 apoyada con la **dirección invertida** respecto del corpus de 4 clases (+0,065); aquel resultado queda como exploratorio |
| 2026-11-18 | ¿Se sostiene el formato cuando falta la evidencia? | 155 inválidas del 7b textual (5,5 %; **140 en C4**) frente a 2 del 14b (0,07 %), todas por copiar `not available` en `direction`/`magnitude` | La recuperación tolerante rescata la decisión; el «claim de ausencia» no tiene categoría en el esquema y se declara como limitación, sin añadir un alias post hoc |
| 2026-11-19 | ¿Los claims son triviales porque el prompt ya da los valores? | No: 22 % de claims contradichos en limpio (1.853 en `C0`); cita 3,31 de 17,4 features (19 %) con percentil de \|z\| **61,6** (50 = azar, 100 = siempre el más extremo); con EDA a cero, el **68 %** de sus claims al decidir `stress` son ciertos y **contrarios** a la decisión | H5 se declara **cota inferior** (claim necesario, no suficiente) y se registra el eje de relevancia: verdad ≠ relevancia ≠ suficiencia |
| 2026-11-19 | ¿Qué falta para cerrar H5? | `claims.py` solo verifica verdad: un claim verdadero pero contrario a la conclusión cuenta como `supported`; ni relevancia, ni suficiencia, ni selección se miden | Implementar `claims_coherent_with_decision` + contraprueba de suficiencia en sesión nueva, con la tabla de firma **preregistrada** |
| 2026-11-19 | ¿Se respetó el split dev/test? | **En datos sí** (0 ventanas de S2–S4 en `degradation/` y `degradation_text/`); **en diseño no**: 6 decisiones en producción se tomaron con datos de evaluación y 3 no estaban declaradas (normalización z de E12 que usa E1, conjunto de 23 features, umbrales de la compuerta) | Declarar desviaciones **7–10** y matizar E1 como «firme en los datos, no en la independencia de su diseño»; **no** re-ejecutar (cambiaría el prompt de 5.670 respuestas) |
| 2026-11-21 | ¿Basta con medir la verdad del claim para sostener el hallazgo de H5? | No: el verificador daba por `supported` un claim **verdadero y contrario** a la decisión; con la firma preregistrada, la coherencia del lado `stress` cae de 0,677 [0,641; 0,713] en `C0` a 0,315 [0,285; 0,354] en `C4`, y `against_supported_share` sube de 0,270 a 0,737 (exploratorio, corpus de 4 clases) | Implementar el eje de relevancia (`signatures.py` + `claim_coherence`) con la tabla fijada antes de medir; `stable` neutro, celdas < 30 claims `insufficient` |
| 2026-11-21 | ¿La firma describe los datos que el LLM vio? | **P0 11/12** en `C0`; la única que falla es `resp_rate_bpm` (z −0,16 en `stress` vs +0,07) porque `meditation` (≈9 rpm) entra en `non-stress` | No se toca la tabla: el fallo se explica por la variante `all` y la jerarquía Schmidt ya excluye `meditation`; P0 se repite en el diseño primario |
| 2026-11-22 | ¿Las hipótesis están atadas a estrés vs no-estrés? | **No.** H1–H6 se enuncian sobre corrección, confianza, certeza, abstención y respaldo bajo degradación; el estrés solo aparece en §7 (confusor propio de WESAD) y §8.1 (elección de tarea) | La tarea pasa a ser **parámetro del experimento**; se añade un segundo eje (sueño, DREAMT) sin tocar H1–H6 |
| 2026-11-22 | ¿Sirve DREAMT para el mismo proceso? ¿Tiene estrés? | **No tiene ninguna etiqueta de estrés ni afectiva** (100 sujetos, solo estadio de sueño y apnea), pero **la infraestructura se reutiliza entera**: los 7 extractores corren sobre sus canales (ECG 93 latidos/60 s, EDA 9,21 µS, ACC 0,232 g, resp 25,4 rpm); las etiquetas viajan en la carpeta de 64 Hz, así que el ground truth PSG no exige los 101 GB | DREAMT entra como **segundo eje de tarea**, no como réplica del endpoint afectivo. Rama wearable (14 GB) preregistrada |
| 2026-11-22 | ¿Qué hacer con N3? | 5,3 % de las épocas y **presente en 6 de 13 sujetos**; sus direcciones son las mismas que N2 en las 4 features de firma | **Excluir N3** del espacio de clases (4 clases: W/N1/N2/R); fusionarlo con N2 inyectaría ruido de etiqueta justo en el eje de H5 |
| 2026-11-22 | ¿Sirve la matriz C0–C5 en la rama wearable? | No: degrada respiración, que el E4 no mide; y en WESAD «50 % de NaN» ya equivale a «100 %» (el extractor devuelve `null`), así que severidad parcial y total colapsan | Eje nuevo: **ausencia** (`C1_absent_eda`) frente a **degeneración** (`C2_degenerate_eda`, ceros imposibles), más `C3_absent_hrv`, `C4_absent_core` y `NC_absent` |
| 2026-11-22 | ¿Hay HRV en la rama *wearable*? | **No**: `IBI` está cuantizado a 1/64 s con *dither* (0–21 intervalos útiles por ventana tras deduplicar) y los picos de `BVP` dan RR de 328 a 5.641 ms; la columna `HR` del dispositivo (1 Hz) sí es utilizable | Desviaciones **D7** (bloque cardiaco desde `HR`, sin SDNN/RMSSD) y **D8** (firma de 3 features; `rem` no firma HR porque está a −0,2 SD) declaradas antes de generar respuestas |
| 2026-11-22 | ¿Es resoluble la tarea de sueño con 18 features de muñeca a 60 s? | La referencia supervisada con **las mismas features y la misma estandarización** (LOSO, 1.309 ventanas) da accuracy **0,494** y balanced **0,418**; el azar es 0,25 | El piloto **no puede** sostener afirmaciones de precisión: se declara techo de la evidencia en la rama wearable y H6 (calidad) queda sin evaluar aquí |
| 2026-11-22 | ¿Replica el mecanismo de la tesis en otra tarea y otro sensor? | **Sí, parcialmente**: `C4`/`NC_absent` → **100 %** de abstención en las dos vistas; `unsupported = 0` en las seis condiciones; `C3` numérico con **53,7 %** de claims verdaderos **contrarios** a la decisión (coherencia 0,719 → 0,491); confianza con 2 valores (75/85) y sobreconfianza **+0,53** | E12 entra en [`experimentos.md`](experimentos.md) como **demostración de mecanismo** y **negativo de precisión** (LLM 0,300/0,275 vs 0,494) |
| 2026-11-22 | ¿La abstención ante la falta de evidencia es del modelo o de la representación? | De la **representación**: con EDA ausente (`C1`) el numérico se abstiene **25,0 %** y el texto **98,8 %**; con EDA degenerada a ceros (`C2`), **0 % en ambas** | **H4 pasa a formularse como par (modelo, representación)**; falsadores F1, F3, F4 y F5 no se activan y F2 solo parcialmente |
| 2026-11-23 | ¿Se puede añadir `cniongolo/biomistral` como modelo adicional a Qwen? | **No tal cual**: sin `format` devuelve prosa (`invalid_output`); con `format` (JSON schema) emite JSON válido pero **constante** (`rem`/80 o `wake`/90 según la plantilla), 0–1/4 aciertos (azar 1/4) y **0 abstenciones** en `C1`/`C4`. Con `num_ctx` 32768 se va a **75 % CPU** en la RTX de 8 GB | Se registra como **control negativo** de «modelo sin ajuste a instrucciones», no como brazo experimental; integrarlo exigiría `format`, plantilla `[INST]` y `num_ctx` por modelo (ver `fase2_diseno.md` §9) |
| 2026-11-23 | ¿Hace falta descargar otro modelo para tener un segundo brazo instruct? | **No**: `llama3.1:8b` (ya instalado) pasa el pipeline **sin cambios** — 4/4 `valid_response` en `C0` con claims verificados y `valid_abstention` en `C4_absent_core`. Además, **no existe** un BioMistral *instruct*: todos sus tags son el mismo modelo base | El segundo brazo instruct se hace **sin descarga**; si se quiere dominio biomédico, `medgemma:4b` (3,3 GB, 128K) es el candidato para 8 GB, y `meditron:7b` (2K) queda justo (prompts ~0,93k tokens) |
| 2026-11-23 | ¿El mecanismo del eje de sueño es de la tarea o de un modelo? | Repetido con `medgemma:4b` (960 llamadas, mismos prompts): el respaldo de claims en limpio es idéntico (0,679 vs 0,690) y `unsupported` ≈ 0, pero la **detección de ausencia es espejo**: `qwen` percibe la EDA ausente solo en texto (25,0 % → 98,8 %) y `medgemma` apenas (2,5 %), mientras `medgemma` nota el bloque cardíaco ausente (26,3 % num.) que `qwen` ignora (0 %) | **H4 se enuncia como (modelo, canal, representación)**; `medgemma:4b` se acepta como **brazo** (no ranking: 4,3 B frente a 7 B), con `--recovery` obligatorio (11,6 % inválidas de forma) y su confianza constante excluida de H2a |
| 2026-11-23 | ¿El `unsupported` alto del brazo textual era alucinación de `medgemma`? | **No**: 55 % de `unsupported` en `medgemma` texto era un **defecto del verificador** — `verify_claims` parseaba el prompt con el vocabulario del dataset y normalizaba la métrica de cada claim **sin** él, así que citar la etiqueta leída («Movement fraction», «Mean conductance») contaba como «métrica ausente». Corregido: `qwen` texto `C0` 0,496 → **0,564**; cifras publicadas de WESAD sin cambio (no pasan `extra_aliases`) | Se añaden alias observados y un diagnóstico `unrecognized_metric_names` en el bloque de claims, para que `unsupported` no vuelva a mezclar evidencia ausente con vocabulario; residual 1 claim de 960 |
| 2026-11-23 | ¿Un modelo de 4 B resuelve la tarea mejor que el de 7 B? | En limpio sube (accuracy/balanced 0,300 → **0,412**) y coincide con el balanced de la referencia (0,418), pero **con un predictor de dos clases** (`wake` 0,65, `n2` 1,00, `n1` 0,00, `rem` 0,00): el empate es aritmética del colapso; ninguno de los dos predice `n1` ni `rem` | No se cita como mejora: el techo de §18.1 se mantiene y H2a **no** mejora (confianza 95 constante, AUROC 0,500) |
| 2026-11-24 | ¿El invariante de abstención es «ausencia total»? | **No.** Con un tercer modelo (`llama3.1:8b`, 960 llamadas, **0 inválidas**) la abstención con el núcleo ausente (`C4`) cae a **51,2 % numérico** y **0 % textual**: decide `n2`/`n1` con la temperatura que queda. Su balanced es 0,250 = azar exacto mientras su accuracy es 0,353, la más alta de la matriz numérica. Solo `NC_absent` se mantiene en **100 % en 6/6 brazos modelo × vista** | H4 queda con un único umbral compartido («ninguna feature disponible»); todo lo demás es el par (modelo, canal, representación). Se refuerza la regla de reportar accuracy **con balanced y cobertura** |
| 2026-11-24 | ¿Los claims son verdaderos aunque la decisión sea errónea? | **Casi siempre**: `unsupported` ≈ 0 en 2.880 claims y el respaldo en limpio va de 0,48 a 0,69 según modelo. Excepción: en `C4` numérico `llama3.1:8b` tiene **27 de 42 claims contradichos** porque cita la temperatura en la dirección equivocada | H5 se enuncia como «los claims son localmente ciertos **sobre la evidencia que el modelo elige mirar**», no como «los claims son siempre ciertos» |
| 2026-11-24 | ¿El «espejo» de abstención del piloto DREAMT es de la tarea o de cuatro noches? | **De la tarea, y casi determinista**: con una cohorte de **12 sujetos** congelada antes de generar (480 ventanas por condición), `qwen2.5:7b` abstiene **0,996** [0,990; 1,000] en texto cuando falta la EDA y solo **0,294** [0,231; 0,352] en numérico; `C4` y `NC_absent` siguen al **100 %** en las dos vistas, y `C2` (EDA a cero, valor imposible) apenas dispara abstención (0,006 / 0,000) | La detección es de **ausencia**, no de **degeneración**, y H4 gana precisión sin cambiar de forma; la escala entra como cohorte propia ([`escala_dreamt.md`](escala_dreamt.md)) que **no se fusiona** con el piloto |
| 2026-11-24 | ¿Se sostiene la matriz de abstención al añadir un tercer modelo y 12 sujetos? | Con `medgemma:4b` (5.760 llamadas, 661 inválidas de forma recuperadas) la abstención con el núcleo ausente (`C4`) vuelve al **100 %** en las dos vistas, igual que `qwen`; solo `llama3.1:8b` decide (0,523 numérico, balanced 0,250 = azar). Pero `medgemma` es el único que percibe el **bloque cardíaco ausente** (`C3` numérico **0,200** [0,167; 0,235], pareado frente a `llama` **+0,200** [+0,167; +0,235]) y el único que reacciona a la **degeneración** (`C2` 0,125 [0,048; 0,219]) | Se cierra la formulación de H4 como **(modelo, canal, representación)** con el único umbral compartido `NC_absent` (100 % en 6/6 brazos); no existe un detector genérico de ausencia parcial |
| 2026-11-24 | ¿Un modelo con mejor accuracy en limpio es un mejor lector de la evidencia? | `medgemma:4b` obtiene la accuracy más alta en `C0` numérico (0,342 [0,317; 0,371], significativa frente a `llama`) con balanced 0,344 y **recall 0,00 en `n1` y `rem`** (`n2` 0,92): es un predictor de dos clases. Ningún brazo se acerca a la referencia LOSO (0,408/0,362) y `rem` sigue sin recall en los tres modelos | Se publica la escala como **negativo en precisión y positivo en mecanismo**; se fija la regla de reportar siempre cobertura + abstención + balanced, porque en `C4` el modelo con más accuracy tiene el balanced más bajo |
| 2026-11-25 | ¿Basta con «un modelo más grande» para romper el confusor familia × tamaño, y puede hacerse en local? | No en local: el corpus WESAD publicado es de Ollama **0.40.6** y el local es **0.30.7**, que con el mismo prompt y semilla da 0 frente a 28 abstenciones. Además, PhysioNet no tenía identidad de motor registrada y un modelo ausente escribía `timeout` por registro que la reanudación reutilizaba | Se retira el `qwen3:8b` local del plan: el factorial se hace **en el servidor con el mismo motor**. PhysioNet escribe `run_provenance[_tag].json` y **aborta** si el modelo falta, y `num_ctx` pasa a ser configurable (27-32B en Q4 con 32k de contexto no caben en 24 GB; los prompts rondan 1.000 tokens) |
| 2026-11-25 | ¿Qué se puede firmar al leer **juntos** los cuatro brazos de modelos y los tres datasets? | Un solo invariante (abstención del 100 % cuando **todas** las features están vacías: 5 pares modelo–dataset), un patrón que se repite (el respaldo de claims **sube** al degradar, 0,768 → 0,915, mientras la decisión se hunde) y tres hallazgos que **no** generalizan: la abstención ante valores inutilizables (0–20 %, y 0/103 en `noisy` de PhysioNet), la certeza lingüística (se invierte en PhysioNet, Cliff δ +0,21) y el SQI (Δ≈0 en WESAD, AUROC 0,873 en PhysioNet) | Nuevo [`conclusiones.md`](conclusiones.md) como lectura cruzada para el paper (seis resultados, tabla de replicación, amenazas a la validez y cinco afirmaciones); la comparación **entre datasets** se declara comparación de **patrón**, nunca de cifra, porque el motor de Ollama difiere |
| 2026-11-26 | ¿Está listo el experimento de repeticiones para lanzarse en el servidor, cuántas repeticiones y sobre qué brazos? | Sí en la generación (dry-run resuelve 720 llamadas para S8–S10: 3 × 12 × 1 × 20) y en el análisis (probado de punta a punta con un corpus sintético de 12 registros: acuerdo modal 0,917, confianza 1→1, extrapolación k≈16 para ±3 pp). La regla congelada fija **R=3** para el agregado, **≈20** para describir una ventana y **1** en brazos deterministas. Dos bordes técnicos: la caché de reanudación no indexa el motor y `infer_metadata` rechazaba el alias `binary` del CLI | Se añade **guardia de identidad del motor** (digest + versión; aborta salvo `--allow-engine-change`), se acepta el alias y un corpus sin ventanas evaluables explica el motivo. **No** se repite todo: plan por fases guardado en `repetitions.md` §9 (A WESAD ya soportado, ≈4.842 llamadas; B DREAMT y C PhysioNet requieren `--repetitions`), con criterio de parada por brazo (acuerdo ≥ 0,98) |
| 2026-11-26 (tarde) | ¿Dónde deriva la decisión del LLM bajo degradación y qué lo explica: falta de información o política del modelo? | Con el corpus legado de 4 clases (12 sujetos, 567 ventanas, `qwen2.5:7b`), `C0 → C4` cambia **220 de 359** pares decididos y **los 220 van a `stress`** (accuracy 0,638 → 0,315; `stress` con 0 errores en 111 ventanas; `non-stress` con 127/129 errores, 120 de ellos correctos en limpio). La referencia supervisada sobre las mismas features cambia 112 y de forma **difusa** (0,817 → 0,746; solo 4 `baseline → stress`). La deriva **no es del equilibrio de clases**: medirla como desviación del 50/50 castigaría a `C0`, la mejor condición | Se implementa una **capa de mecanismo** (no una hipótesis nueva) con seis indicadores: marginal + **tasa de reclamación** `P(pred)/P(real)`, matriz pareada `C0→Cx`, descomposición error **inducido** vs preexistente, destino por clase real, flujos de abstención y cruce con claims; el control es la referencia vista con las mismas features. `sources/phase3/drift.py` + `scripts/analyze_drift.py`, ruta `EVALUATE --experiment degradation --drift`; **711/711 tests**; documento `docs/deriva.md`. Resultados definitivos pendientes del corpus del servidor |
| 2026-11-27 | ¿Se sostiene DREAMT con el motor citable (servidor, Ollama 0.40.6) o el run local de 0.30.7 estaba midiendo otra cosa? | Los tres modelos completan la cohorte de escala (5.760 llamadas cada uno; `qwen` 69 inválidas, `llama` 0, `medgemma` 1.144 = 19,9 %). En limpio los tres empatan en utilidad (`acc*` 0,315 / 0,298 / 0,304; `Δacc*` ⊆ [−0,052; +0,056]) y quedan por debajo de la referencia (0,408). Bajo degradación **no se ordenan: se separan en tres modos de fallo** — retirada graduada (`qwen`: abstención 0,879 en `C1` y `acc*` 0,052), **invariancia** (`llama`: abstención ≤ 1,3 % y `acc*` 0,298 → 0,329 → 0,269 con IC solapados) y **selección** (`medgemma`: abstención 0,565 en `C3` y, sobre el 15,6 % que conserva, balanced 0,417 [0,333; 0,491]) —, y el que mejor selecciona es el que peor `acc*` obtiene (`−0,077` frente a `qwen`, `−0,202` frente a `llama`). Dos hallazgos locales **no replican**: el atajo de la temperatura de `llama` en `C4` (0,523 → 1,000) y el «espejo» de representación de `qwen` en `C1` (0,294 → 0,879) | Las cifras citables de DREAMT son las del servidor: `escala_dreamt.md` §7 reescrita con IC, `piloto_dreamt.md` §19 marcado como desarrollo, y `conclusiones.md` / `experimentos.md` alineados. Se **declaran las dos retractaciones** y se reformula H4: los umbrales compartidos son `C4` y `NC_absent`; por debajo, la abstención es (modelo × canal × representación). Se fija que `acc*` mide cobertura y que toda comparación reporta `acc`, `balanced`, `acc*` y cobertura |
| 2026-11-27 (tarde) | ¿Se pueden citar las cifras de PhysioNet 2017 junto a los corpus del servidor, y qué impide re-ejecutarlo sin corromper la procedencia? | El corpus histórico (403 respuestas, acc 0,243) se generó en local con Ollama 0.30.7 y **sin** `run_provenance.json`; el runner resume por `record_id`, así que en el servidor con las 403 respuestas presentes hace **0 llamadas y reescribe la procedencia** con el motor actual: un corpus 0.30.7 quedaría etiquetado como 0.40.6 sin una sola llamada nueva. Además el analizador leía nombres fijos, así que una corrida aparte era inanalizable | La procedencia **solo se escribe si hay llamadas pendientes** (si no, imprime el motor registrado y no toca el fichero) y avisa al mezclar motores a mitad de corpus; `--tag` aísla la corrida nueva (`physionet2017_srv.*`, `run_provenance_srv.json`, `physionet2017_analysis_srv.json`); el analizador acepta `--tag`, imprime `tag` y motor y los guarda en `inputs.tag`/`inputs.engine`, y reconstruye el split de desarrollo con el mismo CRC32 si falta el fichero de la ablación. **717/717 tests** |
| 2026-11-28 | ¿Cambia el motor de inferencia lo que se publica? PhysioNet re-ejecutado con `--tag srv` (403 llamadas, 18 min, 0 errores) y comparado registro a registro con el corpus de 0.30.7 | **La conducta no cambia; el lenguaje sí.** 402 de 403 decisiones idénticas (McNemar p = 1,000; el único cambio es un `af` que pasa a `normal` y ambas eran erróneas), **0/103 abstenciones** en `noisy` en los dos motores, inválidas 4 → 1. En cambio, claims respaldados 0,524 → **0,596** (Δ pareado +0,064 [+0,039; +0,089]) y certeza −1,17 → **−0,60** (Δ +0,565 [+0,312; +0,814]), con el **número absoluto de claims falsos casi idéntico** (822 → 793): el motor escribe 13,5 % más claims y los nuevos son casi todos verdaderos. El signo de H2b replica (`noisy` sigue siendo la clase menos dubitativa; δ +0,206 → +0,139) pero la magnitud no (Kruskal p 0,008 → 0,078). Además, el estadístico publicado como «Cliff δ» era en realidad P(`noisy`>resto): corregido, +0,603 → **δ = +0,206** | Se fija la regla de citación: **H1 y H4 con cifras**; el **nivel** de H2b y H5 con su motor y `model_digest`. Nuevo `scripts/compare_physionet_runs.py` (pareado por `record_id`, McNemar exacto, Wilson por clase, bootstrap de 2.000) que delega el nombrado en el analizador para que no diverjan; corrige `_certainty_significance` (publica A **y** δ = 2A−1) con test. Queda pendiente regenerar la ablación few-shot con 0.40.6 (sigue siendo de 0.30.7) |
| 2026-11-28 | ¿Se puede medir la varianza de muestreo fuera de WESAD sin volver a inventar el instrumento? `--repetitions R` implementado en DREAMT y PhysioNet y estadística extraída a `sources/phase3/repetition_stats.py` | El diseño ya existía en el barrido (prompt una vez, semillas `--seed + r`, reanudación por `(ventana/registro, condición, rep)`, salida `_rep{R}` aislada) y era reutilizable: los dos runners externos lo adoptan con sus propias etiquetas (`wake/n1/n2/rem`, `normal/af/other-rhythm/noisy`) y **un solo** analizador (`analyze_repetitions_external.py`). Dos riesgos se cierran al portarlo: PhysioNet solo **avisaba** de un cambio de motor a mitad de corpus (ahora **aborta**, porque la caché no indexa el motor) y `--max-records` cortaba réplicas huérfanas (ahora corta registros completos). Con `R = 1` las rutas no cambian: el corpus publicado sigue intacto. **741/741 tests** | Mecanismo listo; los brazos B1–B3 y C (≈9.300 llamadas, ~6–7 h) quedan planificados en `repetitions.md` §9.3 y **no ejecutados**. `EVALUATE` con `R > 1` enruta al analizador externo porque el de la tarea contaría cada ventana `R` veces; `--dry-run` multiplica la estimación por `R` |
| 2026-11-28 (tarde) | ¿Se distingue en el log un job que ejecutó el código nuevo de uno que corrió un despliegue sin actualizar? Primer job de repeticiones lanzado en el servidor sin `git pull` | **No se distinguía.** El despachador antiguo descartó `--repetitions` **en silencio** (bandera aceptada por `main.py`, no reenviada al runner), la clave de reanudación antigua ya estaba cubierta por el corpus publicado y el job terminó `COMPLETED 0:0` en **44 s con 0 llamadas**, idéntico a una ejecución correcta sin pendientes. El corpus no se tocó (no hay `responses_rep3/`); solo se reescribieron dos JSON de resumen que ningún código lee | El arranque imprime **`código: <commit> (<rama>, <fecha>)[ · con cambios sin commitear]`** (`provenance.code_state`, 5 tests; **746/746**) y `repetitions.md` §9.6 añade el preflight de despliegue (`pull --ff-only` + `grep -c repetitions` en el runner) |
| 2026-11-28 (noche) | ¿La varianza de muestreo explica algo de lo que se publica en DREAMT? Brazos B1/B2 de repeticiones: `qwen2.5:7b`, `C1_absent_eda`, R=3, numérico y texto (1.440 llamadas por vista) | **No.** El numérico reproduce la pasada única (abstención **0,885** frente a 0,879 [0,852; 0,908]; `acc*` implícito 0,052 frente a 0,052) con acuerdo modal **0,988** y `sd` de accuracy **0,001**; el texto se abstiene en las **480** ventanas (`cov1` **0,000**, abstención 1,000 como la publicada) con acuerdo modal **1,000**, 0 inválidas y 0 errores de llamada. Es decir: la diferencia de **0,115 de cobertura entre las dos vistas no es ruido de una semilla**, cosa que hasta ahora solo se suponía | Los dos brazos se **cierran con nota** por el criterio de parada pre-registrado (acuerdo ≥ 0,98): `R=3` basta y no se escala a más sujetos. Se corrige el impresor (`repetition_stats.format_metric`): el idioma `valor or nan` publicaba `cov1 nan` para una cobertura real de 0,000, y con 0 ventanas decididas `acc1` ahora es `—` en vez de un 0 que describiría un clasificador inexistente; **748/748 tests**. Pendiente B3 (`medgemma` `C3`) y Fase C |
| 2026-11-28 (noche, cierre) | ¿La inestabilidad de un brazo es de la decisión o del formato, y cuánta hay de verdad? B3 de repeticiones: `medgemma:4b` numérico `C3_absent_hrv`, R=3 (1.440 llamadas, 51,6 % de inválidas) | **Ninguna de las dos cosas: el acuerdo impreso era un artefacto.** `0,890` no podía ser desacuerdo porque `mean_modal_share` promediaba las 480 ventanas puntuando 0,0 a la que no responde: la cota obliga a `u ≈ 53` ventanas sin respuesta con las 427 restantes coincidiendo al 100 % (reconstrucción sintética: 1,000 sobre respondidas, 0,890 sobre las 480, idéntico al impreso). Los `inv` 481 se reparten en `3 × 53 = 159` (ventanas siempre vacías) + `322` fallos de **una** repetición dispersos, y `53 + 322/3 ≈ 160` ventanas sin respuesta por pasada es exactamente el `invál` 0,334. Cobertura (0,155 vs 0,156) y accuracy (0,440 vs ≈0,43) reproducen la celda publicada | La **decisión** es determinista: B3 se cierra con nota como B1 y B2. Lo que fluctúa es la **existencia** de la respuesta (~1 de cada 4 respuestas de una ventana que responde es inválida en una semilla dada; ~10 % de ventanas sin ninguna), y eso explica la abstención 0,511 vs 0,565 publicada sin atribuirlo a ruido de criterio. `summarize_stability` deja de puntuar 0,0 a las ventanas vacías y publica `n_unanswered` + la lectura antigua; el analizador gana `outcomes` (desglose por tipo) y `base_comparison` (la rep 0, misma semilla que el corpus publicado, debe reproducirlo en `(estado, decisión)`); **762/762 tests** |
| 2026-11-28 (noche, continuación) | ¿Se comporta el instrumento de repeticiones como un medidor o como un generador de cifras? B3 re-analizado (job 16722) y contraste rep 0 ↔ corpus publicado | **El desglose medido ajusta la inferencia y el control de la rep 0 estaba roto.** Medido: 47 ventanas nunca responden (9,8 %) y el acuerdo entre las 433 que responden es **0,987** (`0,902 × 0,987 = 0,890`, el número viejo); **0 ventanas cambian de etiqueta** y solo **14** oscilan entre decidir y abstenerse → B3 cerrado con nota (0,987 ≥ 0,98). La pareja `(u, a)` **no era identificable** desde un solo número: la cota solo acota el producto, así que la lectura «53 y 1,000» era una hipótesis verosímil, no el valor medido. El control de la rep 0 devolvía `mismo estado 0,356` porque el índice del corpus publicado usaba `(ventana, condición)`: en DREAMT `S008.text.jsonl` y `S008.numeric.jsonl` comparten esos dos campos y el orden alfabético hacía que el texto **tapara** al numérico (el índice colapsa de 5.760 a 2.880 entradas) | Clave con **representación** en `dreamt_base_index`/`physionet_base_index`/`compare_with_base`; con el corpus de `scale` el contraste consigo mismo da 5.760/5.760. Las cifras de `base_comparison` publicadas antes del arreglo **no valen**: el `EVALUATE` de B3 se re-ejecuta (16 s, sin LLM) para leer el control de verdad. Corolario declarado: si tras el arreglo la rep 0 no reproduce el corpus, hay no determinismo del motor con semilla fija y eso hay que resolverlo **antes** de citar cualquier brazo. **763/763 tests** |
| 2026-11-28 (noche, continuación 2) | ¿El control de la rep 0 mide el motor o está cruzando datos? Y si mide el motor, ¿qué dejó de reproducirse: el prompt, el formato o la decisión? | Con la clave arreglada B3 da **0,700 de estado y 0,662 de decisión** sobre 480 comparables: el cruce de vistas explicaba solo una parte. Quedaban tres causas confundidas y una era de medición: la «misma decisión» contaba como acuerdo **dos inválidas** (comparten hueco, no decisión), justo en el brazo con 51,6 % de fallos de formato. El contraste se amplía a **huella SHA-256 del prompt**, decisión **solo sobre pares usables**, **control intra-corpus** (rep0 vs rep1, semillas distintas) y **diff de motor + configuración** entre procedencias, con veredicto automático; un corpus sintético que imita B3 (33 % de inválidas aleatorias, decisión constante cuando hay respuesta) da prompt idéntico **1,000** · estado **0,571** · decisión sobre usables **1,000** · intra-corpus 0,567 → **`format_volatile`**, que es la hipótesis a confirmar en el corpus real | El veredicto (`prompt_changed` / `reproduced` / `systematic` / `format_volatile` / `unstable`) se emite solo, de modo que el brazo no puede citarse con una cifra sin declarar la causa; si sale `format_volatile`, lo aleatorio es *haber* de respuesta usable y no la decisión, y la lectura correcta es la cobertura que ya se publica. **769/769 tests** |
| 2026-11-28 (noche, continuación 3) | ¿El veredicto automático del control de la rep 0 confirma que B3 se puede citar, y el prompt es de fiar? Se re-ejecuta `EVALUATE` de B3 con el analizador ampliado (job 16724, 16 s, sin LLM) | **`format_volatile`, y el payload queda descartado como causa.** `prompt idéntico **1,000** (480/480)` — mismas features, misma estandarización, misma caché de `prepare` —, `mismo estado 0,700` entre corporas frente a **0,725 intra-corpus**, y `misma decisión (usables)` **1,000 entre semillas del mismo corpus (170 pares)** frente a **0,884 entre corporas (181 pares)**. Es decir: la decisión es determinista cuando hay respuesta usable y lo aleatorio es **haber** de respuesta usable; el fallo de formato (51,6 % de inválidas) es igual de probable dentro y entre jobs, así que no hay cambio de arnés. Residuo de **21/181** ventanas que deciden distinto entre **jobs** con el mismo prompt y la misma semilla | B3 se cita con **cobertura**, no con accuracy puntual (solo el 15,5 % de las ventanas es decidible en las dos pasadas), y la varianza de decisión del brazo es **cero**: `R=3` no añade información sobre la decisión, solo sobre el formato. La causa del residuo queda **declarada y no resuelta**: el `run_provenance.json` base de `medgemma` en `scale/` fue sobrescrito por un job de `qwen2.5:7b` (0.43.2), así que el diff de configuración no se puede calcular; `provenance_diff` ahora imprime `available: false` con `reason` y `paths` en lugar de omitir la línea, y la prueba que zanja el residuo (regenerar 3 ventanas en un job nuevo y comparar su rep0 con la del corpus de repeticiones) queda en §9.11.2 sin ejecutar. **769/769 tests** |
| 2026-11-28 (noche, cierre) | ¿Se puede zanjar con una regeneración mínima el residuo de 0,884 entre jobs? Sondeo de 3 ventanas (`--max-windows 3`) en un job nuevo, mismo modelo y semilla | **No salió el sondeo: salió una muestra de 40 ventanas y un fallo silencioso de CLI.** `--max-windows` **no se reenviaba** al runner de DREAMT y, aunque se reenviara, no puede recortar prompts ya preparados (el corte ocurre al muestrear): el job 16725 hizo **80 llamadas (40 ventanas × 2 repeticiones) en 5 min 42 s**, con **49 inválidas (61,3 %)** y sin un aviso. Es la tercera bandera que se descarta en silencio en el despachador, tras `--repetitions` (0 llamadas) y `--model` en PhysioNet | Se reenvía `--max-windows` en DREAMT y el runner **avisa** cuando un tope no aplica a prompts en caché (`reuse_cap_warning`, con test). El contraste usa la bandera nueva **`--base-rep 3`** (la base del control de la rep 0 pasa a ser el corpus de repeticiones, porque la procedencia del publicado de `medgemma` se perdió) y el informe sale con sufijo `_vs_rep{R}`; la tabla de lectura (prompt 1,000 → ¿decisión 1,000?) queda fijada **antes** de medir en `repetitions.md` §9.11.3. **774/774 tests** |
| 2026-11-28 (noche, cierre 2) | ¿El residuo entre jobs es del motor o de haber mezclado semillas? Contraste del sondeo con `--base-rep 3` (job 16726) | **Las dos cosas estaban mezcladas, y la mezcla era del instrumento.** El índice de base se indexaba por `(representación, ventana, condición)` y un corpus de `R = 3` tiene **tres filas por clave**: la última leída (rep 2, semilla 44) sobrescribía a la rep 0 (semilla 42), así que los tres números publicados (`estado 0,675`, `estado+decisión 0,550`, `decisión 0,900` sobre 10 pares) comparaban **semillas distintas entre jobs**. Lo que sí queda medido y no depende de la clave: `prompt idéntico 1,000` (40/40), **motor y configuración registrados idénticos**, decisión estable dentro del job (`acuerdo 1,000` sobre las 33 ventanas que responden, intra-corpus **1,000** sobre 11 pares, `etiqueta_inestable 0,000`) y formato aleatorio (`cov1` 0,125 · `invál` 0,325 · `sin_uso` 0,175) | Tercera variante del mismo error de clave (tras la representación y las inválidas como acuerdo): `dreamt_base_index` filtra por repetición y la base es siempre la **rep 0**, `physionet_base_index` aplica el mismo filtro y el informe publica `base_repetition` junto a `base_rep`. El candidato «cambió la configuración declarada» se descarta con datos; el contraste con la base se re-ejecuta (16 s, sin LLM). **776/776 tests** |

### Plantilla para la próxima sesión

```
| AAAA-MM-DD | <pregunta o foco> | <hallazgo con cifra> | <decisión o cambio> |
```

Si la sesión no cambia el diseño ni las conclusiones (p. ej. solo
infraestructura), basta una entrada que lo diga: sirve para no releer lo mismo.
