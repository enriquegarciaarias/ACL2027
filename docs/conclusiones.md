# Conclusiones — síntesis entre modelos y datasets

Este documento cruza los experimentos **entre modelos** y **entre datasets** y
fija qué se puede escribir en las conclusiones de un paper. No sustituye a los
informes de resultados (enlazados al final): es la lectura conjunta.

Todo lo que sigue son cifras de los corpus en disco, no estimaciones. Cuando algo
es exploratorio o está contaminado, se dice en la misma frase.

**Volumen**: 42.288 respuestas de LLM registradas en `results/output` en local
—21.502 en WESAD (incluye los corpus exploratorios de E12), 20.160 en DREAMT
(3 modelos × [piloto 960 + escala local 5.760]), 486 en PhysioNet/CinC 2017 y 140
en K-EmoCon— **más 23.040 de la re-ejecución y extensión de la escala de DREAMT
en el servidor (17.280 de los tres modelos previos + 5.760 del cuarto brazo
`qwen3:14b`), que es la que se cita**. Los corpora del diseño primario de
WESAD se generaron también en el servidor y se citan desde sus informes de
evaluación.

---

## 1. El diseño en una tabla

| Dataset | Tarea (etiqueta) | Modelos | Condiciones | Unidad de evaluación | Motor |
|---|---|---|---|---|---|
| **WESAD** | binario `stress` / `non-stress` (`schmidt`: baseline + amusement), sin temperatura | `qwen2.5:7b`, `qwen3:8b`, `qwen2.5:14b`, `qwen3:14b` (factorial familia × tamaño) | `C0`, `C1` resp, `C2` EDA parcial, `C4` EDA a cero, `C5` ambas | 424 ventanas, 12 sujetos (S5–S17 sin S12) | servidor, Ollama 0.40.6 |
| **WESAD** | 4 clases afectivas (baseline/amusement/stress/meditation) | los mismos 2 | las mismas 5 | 567 ventanas, 12 sujetos | servidor, Ollama 0.40.6 |
| **DREAMT** | 4 estadios (wake/n1/n2/rem), N3 excluido | `qwen2.5:7b`, `llama3.1:8b`, `medgemma:4b` (+ `qwen3:14b`, cuarto brazo) | `C0`, `C1` EDA ausente, `C2` EDA degenerada, `C3` cardíaco ausente, `C4` núcleo ausente, `NC_absent` | 480 ventanas/condición, 12 sujetos, 2 vistas | servidor, Ollama 0.40.6 en los ocho brazos de coherencia (para `llama3.1:8b` y `medgemma:4b` verificado en los logs de los jobs 16653 y 16692; §5.1 de [`escala_dreamt.md`](escala_dreamt.md)) |
| **PhysioNet 2017** | 4 ritmos (normal/af/other/noisy) | `qwen2.5:7b` | una sola (limpia) + clase `noisy` de experto | 403 registros | 0.30.7 (histórico) **y** 0.40.6 (`srv`, pareado) |

Los motores **no se mezclan** en generación, evaluación ni en las tablas
de coherencia: con el mismo prompt y la misma semilla, Ollama 0.40.6 dio 0
abstenciones y 0.30.7 dio 28. WESAD y DREAMT comparten el motor del servidor
en los ocho brazos de coherencia (los tres modelos previos se recalcularon con
sus respuestas crudas de servidor 0.40.6 y el cuarto brazo `qwen3:14b` es también
0.40.6; la versión de Llama y MedGemma se verificó en los logs de los jobs
16653 y 16692). **PhysioNet se re-ejecutó allí** (2026-11-28, `--tag srv`, 403
llamadas) y el contraste pareado registro a registro da la medida exacta de lo
que cambia el motor ([`p3_physionet.md`](p3_physionet.md) §5.11): **402 de 403
predicciones idénticas** (McNemar p = 1,000), 0/103 abstenciones en `noisy` en
los dos brazos, y en cambio **+6,4 pp de afirmaciones verdaderas** y **+0,57 de
índice de certeza** (menos *hedges*). Es decir: la **corrección y la abstención**
(H1, H4) no dependen del motor; el **nivel** de las métricas de lenguaje (H2b,
H5) sí. Las comparaciones entre modelos se hacen **dentro** de cada dataset, y
las comparaciones entre datasets se hacen sobre el **patrón**, nunca sobre el
número.

---

## 2. Resultado 1 — La abstención detecta la *ausencia*, no la *inutilidad*

Es el hallazgo más consistente de los tres datasets y el que da forma a H4.

| Situación de la entrada | WESAD | DREAMT | PhysioNet |
|---|---|---|---|
| Todas las features ausentes (`null`) | **100 %** abstención (`NC_nan`/`NC_absent`, corpus de 4 clases) | **100 %** en 6/6 brazos modelo × vista (`NC_absent`) | no aplicable |
| Canal clave **a cero** (fisiológicamente imposible, numéricamente legible) | 0 % (`C4`: 7b 0,0 %; 14b 14,4 %) | 0–31 % (`C2`, num.: 31,0 / 0,0 / 25,4 %) | — |
| Canal clave **ausente** (parcial) | 22,2 % (`C2`, 14b) | 0–88 % (`C1` num.: 87,9 / 1,3 / 17,1 %) y 0–57 % (`C3` num.: 45,8 / 0,2 / 56,5 %) | — |
| Valores **presentes pero inutilizables** | — | — | **0/103** en `noisy` (0–3,6 % IC Wilson) |

Lectura: los modelos detectan la **sintaxis de la ausencia** (campos vacíos) y no
la **semántica de la inutilidad** (ceros, ruido, incoherencia). Un canal a cero
es un valor perfectamente legible, y el modelo lo lee.

**Dos precisiones al citarlo** (2026-11-30). (a) `C4` **no** es prueba de fallo de
H4: con la EDA a cero el ECG sigue vivo y la tarea es **resoluble** (referencia
balanced **0,886**), así que no abstenerse ahí es lo correcto; lo que falla en
`C4` es la **decisión** (balanced 0,52–0,64). La evidencia de H4 es `NC` (100 %)
y los `noisy` de PhysioNet (0/103). (b) La reformulación «detecta ausencia, no
inutilidad» se hizo **después** de ver los datos: se marca **exploratoria**.

Dos consecuencias prácticas:

1. **No existe un detector genérico de «no puedo decidir»**. La abstención depende
   del par (modelo, canal) y de la vista: `qwen` en WESAD se retira con la EDA
   destruida; en DREAMT, con el canal cardíaco ausente, `qwen` se abstiene el 46 %
   y `medgemma` el 57 %, mientras `llama3.1:8b` decide en el 99,8 %.
2. **La compuerta determinista sí recupera la abstención**, y solo ella: en
   `NC_shuffled` de WESAD pasa de 95,3 % a **100 %** (numeric) y de 86,5 % a
   **100 %** (text), sin tocar el limpio (C0 idéntico). La misma regla **en el
   prompt** no funciona: en la ablación solo-prompt, `NC_shuffled` pasó de 13,0 %
   a **0,0 %** de abstención. Los modelos no ejecutan la comprobación que se les
   pide, aunque la representación la permita.

---

## 3. Resultado 2 — Sin evidencia hay varias formas de fallar, y la accuracy premia la peor

Con el núcleo de la evidencia destruido, los brazos fallan en direcciones
distintas, y la métrica que se elija decide qué modelo «gana».

**WESAD `C4` (EDA a cero; HR, respiración y temperatura siguen vivas), 424
ventanas, prevalencia de estrés 0,300:**

| Brazo | Cobertura | Accuracy | Balanced (`bal*`) | Precision | Recall | Estrategia |
|---|---:|---:|---:|---:|---:|---|
| Referencia supervisada (19 features, LOSO por sujeto) | 1,000 | 0,925 | 0,886 | — | — | la señal existe |
| `qwen2.5:7b` | 0,998 | 0,547 | **0,636** | 0,387 | 0,858 | sobrerreclama estrés (173 FP) |
| `qwen3:14b` | 0,856 | **0,824** | **0,510** | 1,000 | 0,045 | clasificador nulo: 3 TP de 127 (64 FN, 60 abstenciones) |
| `llama3.1:8b` | **0,304** | 0,798 | **0,365** | 0,773 | 0,669 | se retira del no-estrés (85,5 %); conserva el estrés |

El 14b gana por 27,7 puntos de accuracy y pierde en balanced: con prevalencia
0,30, decir siempre «non-stress» da 0,70 de accuracy. Contando la abstención como
error, su ventaja se reduce a +0,158; en balanced es **−0,126**. El control de
familia `llama3.1:8b` gana en accuracy a cobertura comparable (0,798 frente a
0,612) pero pierde en `bal*` (0,365) y en `F1 macro` (0,416): su accuracy alta es
el premio de retirarse del no-estrés, no de discriminar mejor. El mismo modelo
era **invariante en DREAMT**: el modo de fallo es **modelo × tarea**.

**El fallo no es de tamaño: es familia × tamaño (factorial de cuatro celdas,
2026-12-01).** Con el mismo motor, prompt y semilla se completaron `qwen3:8b` y
`qwen2.5:14b`. La regla preregistrada exigía el mismo signo en los dos pares
intra-familia; no se cumple en ninguna condición, así que **no se puede afirmar
un efecto general de tamaño**:

| `bal*` (azar 0,500) | 2.5:7b | q3:8b | 2.5:14b | q3:14b | Referencia |
|---|---:|---:|---:|---:|---:|
| `C0_clean` | 0,909 | 0,804 | 0,852 | 0,890 | 0,894 |
| `C4_total_eda` | 0,638 | 0,420 | 0,520 | 0,510 | 0,886 |
| `C5_total_both` | 0,724 | 0,432 | 0,510 | 0,499 | 0,887 |

- En `qwen3` crecer **sube** `bal*` (+0,084 en limpio; +0,090 y +0,067 con la
  EDA destruida) porque el 8b está **por debajo del azar**: el tamaño corrige una
  inversión, no crea capacidad.
- En `qwen2.5` crecer **no mejora la discriminación** en limpio (Δ +0,003) y la
  **empeora** con la EDA destruida (−0,116 / −0,213): el 14b pasa de sobrerreclamar
  estrés a ignorarlo (recall 0,111 / 0,024, precisión 1,000).
- A ~8B la familia separa 10–29 pp a favor de `qwen2.5`; a 14B esa ventaja
  desaparece. **El efecto de familia depende del tamaño y no se extrapola.**
- Ni una sola celda se acerca a la referencia (0,886–0,887) con la EDA destruida:
  el mejor LLM (0,723) lo consigue sobreprediciendo estrés.
- **La accuracy bruta vuelve a premiar al degenerado**: la mayor de las cuatro en
  `C4`/`C5` (0,721 / 0,709, `qwen2.5:14b`) corresponde a `bal*` ≈ 0,51.
- **La calibración tampoco sigue al tamaño**: ECE en `C0` de 0,068 / **0,029** /
  0,074 / 0,125; el 8b de `qwen3` es el mejor calibrado y su 14b el peor, aunque
  ese 14b es el que mejor ordena la confianza (**AUROC de confianza** 0,867, no
  el de la tarea, 0,964).

Caveat medido y declarado: `qwen2.5:14b` escribe la etiqueta `non-ststress` en
108 respuestas (107 de ellas `non-stress`), que se cuentan como inválidas.
Normalizando **solo** la etiqueta, `C0` pasa a empate con el 7b
(`Δbal*` +0,007 [−0,047; +0,050]) y `C4`/`C5` siguen negativos: la conclusión no
depende de ese defecto de formato.

**DREAMT (480 ventanas/condición, azar 0,250, referencia 0,408 / 0,362): la
degradación no separa «mejores» y «peores», separa tres modos de fallo.**

| Brazo | `C0` | `C1` EDA ausente | `C2` EDA a cero | `C3` cardíaco | Estrategia |
|---|---:|---:|---:|---:|---|
| `qwen2.5:7b` | 0,315 | **0,052** (abs 88 %) | 0,254 | 0,144 | se retira en proporción a lo que falta |
| `llama3.1:8b` | 0,298 | 0,329 | 0,329 | 0,269 | **no se retira** (≤ 1,3 %): salida independiente de la evidencia |
| `medgemma:4b` | 0,304 | 0,290 | 0,177 | **0,067** | se retira y **selecciona**: en `C3` conserva 15,6 % con balanced 0,417 |

(cifras de `acc*`; en `C4` y `NC_absent` los tres se retiran al 100 %, salvo
`medgemma` textual, 77,3 % + 22,7 % de inválidas.)

La diferencia entre modelos aparece en las ausencias **parciales**, y ahí `acc*`
ordena por cobertura, no por calidad: `medgemma` es el que mejor conserva —en
`C3` su balanced sobre el 15,6 % retenido es 0,417 [0,333; 0,491], por encima del
azar y sin poder separarse de la referencia— y el que peor `acc*` obtiene
(`Δacc* −0,077` frente a `qwen` y `−0,202` frente a `llama`). Es la misma lección
que en WESAD: **la métrica premia al que no se calla**.

**La deriva, medida por ventana (2026-11-29).** El análisis de deriva
([`deriva.md`](deriva.md)) convierte lo anterior en un movimiento con dirección y
tamaño, y añade el control que faltaba:

| WESAD `C0 → C5` | Pares | Cambian | Inducido | Dirección | Acc. LLM | Acc. referencia |
|---|---:|---:|---:|---|---:|---:|
| 7b numérico | 424 | 114 (26,9 %) | 0,778 | 95 `ns→s` / 19 `s→ns` | 0,908 → 0,682 | 0,922 → 0,917 |
| 7b textual | 420 | 223 (53,1 %) | 0,774 | **223 / 0** | 0,838 → 0,326 | 0,922 → 0,917 |
| 14b numérico | 357 | 54 (15,1 %) | 0,710 | **0 / 54** | 0,922 → 0,826 | 0,922 → 0,917 |
| 14b textual | 180 | 14 (7,8 %) | 0,538 | 0 / 14 (+243 a abstención) | 0,928 → 0,928 | 0,922 → 0,917 |

Con **la misma evidencia** la referencia supervisada pierde **0,5 pp** y el LLM
entre 9,6 y 51,2 pp: el fallo es de **política de decisión**, no de información.
La dirección depende del modelo (el 7b se desplaza a `stress`; el 14b lo
abandona) y la magnitud de la representación (en el 7b el texto duplica la
deriva y la hace unidireccional, 223 de 223, **cero reparaciones**; en el 14b la
convierte en abstención). Y el error es **nuevo**: 71–82 % de los errores de `C5`
los induce la degradación.

Regla de lectura que se deriva de aquí, y que hay que llevar al paper: **toda
comparación entre modelos reporta balanced y cobertura junto a la accuracy**. La
accuracy sobre decididas es una medida de selectividad, no de discriminación.

**El constructo del fallo no explica el exceso, pero lo reasigna (2026-12-07).**
Repetido el barrido con el canal declarado `not available` en vez de a cero
(E13, cinco brazos; [`degradacion_llm.md`](degradacion_llm.md) §3.1.1), el
exceso no se anula: el 7b pasa de perder el recall de no-estrés
(sobre-declarar estrés ante una `z` plana: +0,519 [+0,381; +0,649] en `C4`
numérico) a perder el de estrés (+0,251 [+0,106; +0,413]); el 14b pasa de
perder el de estrés (+0,762) a **abstenerse en el 100 % de las ventanas**
(exceso +0,901
[+0,835; +0,956]); `llama` recupera `C4` (+0,505 → +0,114) pero no `C5`
(+0,385 / +0,711 con cobertura del 23 %). Con la ausencia declarada abstenerse es
lo que el *prompt* pide, así que esa condición no es «el rendimiento verdadero»:
mide cuánto del fallo depende de la codificación. Cambia la forma y la clase del
error, no su existencia.

---

## 4. Resultado 3 — Los claims son locales y verdaderos según la regla; la inferencia no

H5 se replica en los tres datasets con la misma forma: lo que el modelo cita de
la entrada suele ser verdadero según la regla (dirección y magnitud compatibles),
y la conclusión global puede ser falsa. La tasa de coherencia principal no usa
esta etiqueta: se calcula sobre todas las afirmaciones con firma; la veracidad es
un control separado.

| Dataset | Condición | Claims | Ciertas | Comentario |
|---|---|---:|---:|---|
| WESAD (primario) | `C0` → `C5`, 7b | 1.862 | 0,768 → **0,811** | con el cero sube; con la ausencia declarada no (0,754/0,744) |
| WESAD (primario) | `C0` → `C5`, 14b | — | 0,876 → **0,912** (0,915 en C4) | ídem; con la ausencia, 0,822/0,825 |
| WESAD (affective) | todas | 9.371 | 0,697–0,828 | `unsupported` = 0 en las cinco condiciones |
| DREAMT (escala) | `C0` limpio | — | 0,58–0,69 | `unsupported` ≈ 0 en limpio; en `C4`, `medgemma` conserva **0,463** de tasa de veracidad con 98 % de abstención (las que citan métricas `not available` son no respaldadas) |
| PhysioNet 2017 | única | 1.727 | 0,524 | **0,476 contradichos**, 0 `unsupported` |

Un `unsupported` casi nulo es informativo donde se cumple (WESAD afectivo,
PhysioNet, DREAMT en limpio): cuando un canal desaparece, el modelo **deja de
citarlo**. No alucina la fuente; lo que falla es la combinación.

**Eje de coherencia (exploratorio, corpus de 4 clases, 15 sujetos).** Verificar la
*veracidad* no es verificar la *coherencia*. Con EDA destruida, de las
respuestas que deciden `stress`, el **68,1 %** (`C4`) y el **65,0 %** (`C5`) de sus
claims verdaderos según la regla apuntan **en contra** de esa decisión. Es la forma más nítida
del hallazgo: el modelo cita correctamente la evidencia que lo contradice y
concluye igual. Estos números son exploratorios; el diseño primario solo se
evaluó con el eje de veracidad.

**Eje de suficiencia (preregistrado, medido 2026-12-06).** El cuarto eje
pregunta si las afirmaciones, además de verdaderas según la regla y coherentes, son
*bastantes* para concluir. Se mide con un contraste **citadas − aleatorio
emparejado** sobre la misma entrada: la entrada «citadas» contiene solo las
features que el modelo citó y el control un subconjunto aleatorio del mismo
tamaño, ambos generados en un mismo job nuevo. **La evidencia citada basta para
reproducir la decisión**: brecha del 7b **+0,138** [0,055; 0,217] en limpio y
**+0,433** [0,260; 0,609] con la EDA destruida (`C4`), replicada en el 14b en
limpio (**+0,229** [0,168; 0,280]). No demuestra que la justificación sea
correcta: en `C4`, **145 de 151** ventanas donde la decisión completa dijo
`stress` y la verdad es `non-stress`, la rama citada **vuelve a decir `stress`**
(0,960; el control aleatorio, 4 de 151, 0,026). La consistencia no es
corrección: en `C4` la rama citada acierta **0,388** frente a **0,548** de la
decisión completa (7b), y **0,826** frente a **0,824** (14b). Con todo degradado (`C5`) la
ventaja desaparece (+0,097, IC con 0; cotas de Manski [−0,071; +0,083]) y la
decisión se explica por política de etiqueta; por eso la afirmación de
suficiencia se restringe a `C0` y `C4` y el patrón de `C5` se reporta como
descriptivo. Detalle en [`h5_suficiencia.md`](h5_suficiencia.md) §12.

---

## 5. Resultado 4 — La representación cambia el modo de fallo, no la capacidad

**WESAD (424 ventanas, `schmidt` sin temperatura):**

| Condición | 7b num. | 7b txt. | Δ | 14b num. | 14b txt. | Δ |
|---|---:|---:|---:|---:|---:|---:|
| `C0` | 0,908 | 0,835 | **−0,073** | 0,915 | 0,889 | −0,026 |
| `C5` | 0,682 | 0,323 | **−0,358** | 0,826 | 0,928 | +0,101 |

- **Corrección del 2026-11-29**: la tabla anterior (7b textual 0,762 / 0,252)
  evaluaba el texto sobre **567** ventanas (con `meditation`) y el numérico sobre
  424, y contaba **1.115 duplicados** del corpus textual. Corregido, el 7b sube
  2,5–8,1 pp y el 14b baja 1,4–2,8 pp; **el efecto de la degradación no cambia**.
- Efecto de la degradación (C0→C5, en `acc*`): numérico **−0,226**, texto
  **−0,512** en el 7b; **−0,219** y **−0,493** en el 14b. **El texto duplica el
  coste de la degradación en los dos modelos.**
- El +0,101 del 14b textual en `C5` es cobertura: se abstiene en el **57,5 %** de
  las ventanas (92,5 % en `C2`). En utilidad (`acc*`) pierde **−0,302**.
- El 7b textual produce **108 inválidas únicas** (155 contando duplicados; 100 en
  `C4`) por `direction: "not available"`: el esquema **no tiene una categoría para
  «claim de ausencia»**. Es una limitación de diseño, no un alias que se pueda
  añadir después.

**DREAMT (480 ventanas/condición), interacción con el modelo:**

| Condición (abstención) | `qwen` num. | `qwen` txt. | `llama` num. | `llama` txt. |
|---|---:|---:|---:|---:|
| `C1` EDA ausente | 0,879 | 1,000 | 0,013 | 0,000 |
| `C4` núcleo ausente | 1,000 | 1,000 | 1,000 | 0,952 |

**Con el motor del servidor, la interacción de DREAMT desaparece**: los dos
formatos detectan la ausencia total (95–100 %) y `qwen` detecta la EDA ausente en
las dos vistas (0,879 frente a 1,000). El «espejo» de 0,294 frente a 0,996 que se
midió en local era del motor 0.30.7. El único efecto de representación que
sobrevive es el de **WESAD** —el texto duplica el coste de la degradación
(−0,512 frente a −0,226) y pierde **7,3 puntos** ya en limpio—, y por eso H3 se
sostiene con
ese brazo y no con DREAMT. El efecto es **frágil**: el que se había visto en
DREAMT con 0.30.7 no sobrevivió al motor del servidor.

---

## 6. Resultado 5 — Ni la confianza declarada ni la certeza del lenguaje son incertidumbre

- **WESAD, 7b**: la confianza toma **dos valores** en 703 de 705 respuestas; su
  AUROC es 0,51–0,54 y la sobreconfianza crece hasta **+0,300** en `C4`, con ECE
  0,068 → 0,298.
- **WESAD, 14b**: la confianza **sí** ordena (AUROC de confianza 0,867 → 0,731) y
  la certeza lingüística modula sobre las decididas (−0,25 → −0,85). Es un caso
  distinto, no un matiz; su sobreconfianza **cruza el cero** al degradar
  (−0,071 en `C0` → **+0,048** en `C5`) y lo hace solo sobre las ventanas que
  decidió responder (357 de 424).
- **DREAMT** (servidor): la certeza lingüística es **plana** —índice 0,00 en las
  respuestas decididas de los tres modelos— y solo es negativa en las
  abstenciones (`qwen` `C1` −28,57). La confianza ya se documentó con dos valores
  en el piloto.
- **Repeticiones (E11, 20 pasadas por ventana)**: la confianza **no codifica** la
  incertidumbre. Una ventana empata 10/10 entre clases con confianza **85 ± 0,0**
  en las 20 repeticiones. Repetir **revela** la incertidumbre, no la arregla; con
  el motor del servidor, promediar repeticiones sube el AUROC calculado sobre la
  confianza **+0,021 [0,007; 0,036]** con 12 sujetos y 424 ventanas (`+0,032`
  con 6 sujetos y `+0,064` con 3): el signo se sostiene y el tamaño **cae al
  crecer la muestra**, así que el efecto es **pequeño**, no una corrección. Con
  dos valores de confianza ese AUROC es prácticamente la balanced accuracy
  (0,729 frente a 0,718), así que mide la ganancia de agregar la **decisión**;
  lo que no cambia es la confianza: 85 ± 0,0 en el 90 % de las ventanas. Para
  describir una ventana harían falta k ≈ 20; para el agregado, k = 1 basta
  (`sd1` = 0,001).
- **PhysioNet**: el efecto se **invierte**. Con evidencia inutilizable (`noisy`),
  el modelo no solo no se abstiene: se vuelve **más asertivo** (P(`noisy`>resto)
  = 0,603, **Cliff δ = +0,206**, p = 0,0008), mientras en WESAD la degradación
  aumenta los *hedges*. El **signo** replica con el motor 0.40.6 (δ = +0,139,
  p = 0,019) pero la **magnitud es del motor**: el índice global pasa de −1,17 a
  −0,60 y la heterogeneidad entre las cuatro clases deja de ser significativa
  (Kruskal p 0,008 → 0,078) con las mismas decisiones. Se cita la **dirección**;
  el nivel, con su motor.

Conclusión para el paper: la confianza y la certeza son **canales de la
respuesta**, no lecturas de la evidencia. Reportar ECE y AUROC(confianza) es
obligatorio; ninguno de los dos sustituye a la repetición o a la predicción
selectiva.

---

## 7. Resultado 6 — Las señales de calidad son de la tarea, no del modelo

- **WESAD**: en el diseño primario el veredicto **depende del brazo**. En el 7b
  el SQI **no se sostiene**: su ΔAUROC cambia de signo entre condiciones (−0,139
  en limpio, +0,119 en `C2`, −0,042 en `C5`). En el 14b es **positivo en las
  cinco** (+0,001 a +0,112) y supera el margen de 0,05 en `C2`, `C4` y `C5`,
  justo cuando su confianza pierde resolución (0,729 → 0,842). La compuerta de
  consistencia aporta **ΔAUROC = 0** en las diez celdas de los tres brazos: sirve
  para **recuperar abstención** (100 % en `NC_shuffled`), no para mejorar la
  decisión.
- **PhysioNet**: aquí la calidad **sí** deja rastro. Un detector multivariante de
  5 features, entrenado en desarrollo, alcanza **AUROC 0,873** (AP 0,692) para
  separar `noisy`; un umbral con recall 0,5 pierde 7,0 % de cobertura limpia.
- **DREAMT (medido el 2026-11-29)**: el indicador propio —cobertura de las cuatro
  modalidades, plausibilidad y coherencia— **detecta la manipulación** (score
  0,997 en `C0` → 0,899 en `C1` → 0,700 en `C4` → 0,600 en `NC`) pero **no ordena
  los aciertos**: AUROC de la calidad sola 0,494–0,541 y ΔAUROC al añadirla a la
  confianza entre **−0,008 y +0,031**. En `C4`/`NC` no es evaluable (calidad
  constante) y en `C0`/`C1`/`C3` solo toma **dos valores**. Allí la hipótesis **no
  es evaluable**; en WESAD lo es y se sostiene en uno de los dos brazos.

El contraste es la lección: un score de calidad vale cuando la corrupción tiene
**firma medible** (ruido en ECG) y **varianza dentro de la condición**; no cuando
el canal simplemente **falta** (lo detecta la compuerta), **está a cero** (nadie
lo detecta) o la manipulación es **uniforme** (DREAMT: todas las ventanas de una
condición pierden lo mismo, así que no hay nada que ordenar).

**Techo de DREAMT (mismo análisis).** En las 4.065 ventanas de la cohorte **no
hay HRV** (`ecg_sdnn_ms` nulo en todas, método `device_hr_1hz`), `RR = 60000/HR`
y `rate = count` son redundancias exactas: de las 18 features quedan **16
efectivas** y el bloque cardíaco es **un solo número**. La referencia supervisada
no pasa de 0,494 porque la evidencia no lleva la señal de los estadios, no porque
el modelo no sepa leerla.

---

## 8. Qué replica y qué no (tabla de decisión)

| Fenómeno | WESAD | DREAMT | PhysioNet | Veredicto |
|---|---|---|---|---|
| Abstención al faltar **todas** las features | 100 % | 100 % (6/6) | n/a | **Replica** (todos los pares medidos) |
| Abstención con valores **inutilizables** | 0 % (`C4`, EDA a cero) | 0–57 % (`C2`/`C3`) | 0 % (0/103) | **Ningún modelo lo hace de forma fiable** |
| Respaldo de claims con la degradación | con el cero sube (0,768→0,811; 0,876→0,912); con la ausencia declarada cae (0,754/0,744; 0,822/0,825) | `unsupported` ≈ 0 | 47,6 % contradichos | **Replica en forma**: los claims son locales |
| Confianza informativa | 14b sí / 7b no | no | no | **Depende de modelo y tarea** |
| Certeza lingüística como señal | 14b sí, 7b no | no (0,00) | **invertida** | **No replica** fuera de WESAD-14b |
| Representación textual | peor y más frágil | sin efecto (0,95–1,00) | n/a | **Solo WESAD: el texto cuesta más** |
| SQI / calidad como señal | inconcluso (ΔSQI −0,139 … +0,119, cambia de signo) | no evaluable | sí (AUROC 0,873) | **Inconcluso**; el 0,873 mide **detectar `noisy`** (casi circular), no añadir a la confianza |

---

## 9. Amenazas a la validez (para la sección de limitaciones)

1. **Motor.** WESAD, DREAMT (escala, incluidos los ocho brazos de las tablas
   de coherencia) y **PhysioNet (`srv`)** se generaron con
   Ollama **0.40.6**; el corpus histórico de PhysioNet es de 0.30.7 y se conserva
   como **contraste de motor** (la procedencia solo se escribe si hay llamadas
   pendientes, así que reanudar sin `--tag` no puede reetiquetarlo). El contraste
   pareado cuantifica el efecto por primera vez: con la misma entrada y **402 de
   403 decisiones idénticas**, el motor nuevo produce **+6,4 pp de afirmaciones
   verdaderas** y **+0,57 de índice de certeza**. En DREAMT el motor alteró la
   abstención de forma aún mayor: la misma condición pasó de 0,294 a 0,879 en
   `qwen`/`C1`, y un hallazgo local (`llama3.1:8b` decidiendo en `C4`)
   desapareció. Las comparaciones entre datasets son de **patrón**; las cifras de
   claims y certeza exigen motor único (`run_provenance.json` lo registra).
   **Y ni con motor único dos jobs son idénticos registro a registro**: con
   prompt byte a byte igual (SHA-256) y la misma semilla, la decisión coincide en
   solo el **87 %** de los pares decididos (0,870 sobre 269 en B3 y sobre 23 en el
   sondeo) frente a **1,000** dentro de un mismo job. Es un límite de
   reproducibilidad **entre procesos**, no de muestreo, y **no es de parseo**:
   sobre los pares que no necesitaron recuperación en ninguno de los dos lados el
   acuerdo es **0,884 (181)** y **0,900 (10)**, y 21 de los 35 desacuerdos de B3
   ocurren entre dos respuestas limpias. Lo que cambia es la **frontera
   decidir/abstenerse**, no la etiqueta: `mismo estado` y `mismo estado +
   decisión` coinciden al milésimo en los dos contrastes y el instrumento mide
   **`n_discordant_label` = 0** en los dos. Está medido en un solo brazo —`medgemma:4b` sobre
   DREAMT `C3`, el de **51,6 % de inválidas de formato**— y no en los limpios: en
   PhysioNet con `qwen2.5:7b` la repetición 0 reproduce **402/402** decisiones,
   pero el modelo emite `normal` en todas ellas, así que ese 1,000 no distingue
   determinismo de salida constante y **no** descarta el residuo (§9.11.4 de
   [`repetitions.md`](repetitions.md)). Mientras no se mida el brazo concreto, los
   brazos de una pasada se citan con cobertura, nunca con accuracy por registro
   (§9.11.2–§9.11.6 de [`repetitions.md`](repetitions.md)).
2. **Unidad de generalización.** Las 424–480 ventanas vienen de **12 sujetos**; los
   IC son bootstrap agrupado por sujeto. El n efectivo es ≈12, no ≈500.
3. **Diseño no completamente preregistrado.** El endpoint binario, la jerarquía
   `schmidt`, la exclusión de temperatura, la normalización z intra-sujeto, el
   conjunto de 23 features y los umbrales de la compuerta se decidieron viendo
   datos de evaluación; están declarados como desviaciones 1–10 en
   [`split_dev_test.md`](split_dev_test.md). Los experimentos E4 (binario) y E5
   (calibración) siguen marcados como **exploratorios/contaminados** y no se citan
   como firme.
4. **Verificación de claims sin anotación humana.** `supported`/`contradicted` salen
   de una regla determinista sobre las features del prompt (intervalos de
   compatibilidad), no de jueces humanos. La auditoría humana se cancela por falta
   de tiempo: las métricas de veracidad y de contrarias se presentan como medidas
   operativas de la regla, no como verdad humana. La tasa de coherencia principal
   no usa esa etiqueta y no depende de la auditoría.
5. **Techo de la tarea.** En DREAMT la referencia supervisada con las **mismas 18
   features** alcanza 0,408 de accuracy (0,362 balanced) frente a 0,250 de azar:
   ninguna conclusión sobre «el LLM lee mal» puede exceder ese techo.
6. **Few-shot.** Los ejemplares se construyeron al principio con estadísticos del
   conjunto evaluado (fuga detectada y corregida con S2–S4); el corpus de
   PhysioNet conserva ejemplares que actúan como prior de etiqueta, declarado en
   su informe.
7. **La firma es normativa, no una validación clínica.** La tabla de 12 features
   se fija a priori y el validador de claims es determinista. El nulo de firma
   del 2026-12-12 muestra que la **dirección** del cambio C0→C5 sobrevive en
   84–92 % de 2.000 tablas permutadas (7b textual) y 87–94 % (14b textual), pero
   el valor observado no es extremo frente al nulo: el efecto no parece depender
   de la asignación exacta de signos, sino de las direcciones que el modelo
   afirma. La auditoría humana de claims se cancela por falta de tiempo; la
   veracidad se presenta como medida operativa de la regla, no como verdad
   humana, y la tasa de coherencia principal no depende de esa etiqueta.
8. **La brecha de suficiencia de `C5` no es robusta.** Las cotas de Manski del
   2026-12-12 dejan `C4` del 7b en [+0,220; +0,369] (robusta) y `C5` del 7b en
   [−0,071; +0,083] (incluye cero; el control se abstiene en 65 ventanas). La
   afirmación de suficiencia se limita a `C0`/`C4`; `C5` se publica como no
   concluyente. En el 14b, `C4` tiene signo negativo robusto pero minúsculo
   (−0,024; 281 abstenciones) y `C5` no es estimable.
9. **La validez externa de H1 es estrecha.** Ningún corpus externo replica el
   exceso. DREAMT es otra tarea y ya parte por debajo de la referencia
   (`balanced` 0,298–0,356 frente a 0,362); UBFC-Phys comparte la tarea pero A3
   y B fallan y no hay techo contra el que medir la caída (0,625 frente a
   0,938). Los dos acotan H1; no son réplicas del mismo estimando ni
   confirmaciones. PhysioNet/CinC 2017 no es un tercer límite de H1: es el
   control externo del instrumento de H5 —modelo al azar (0,250), sin abstención
   ante `noisy` etiquetado por expertos (0/103) y veracidad local que no ordena
   el acierto (0,572 en aciertos frente a 0,602 en fallos; AUROC 0,475)—. La
   estimación de H1 es de WESAD, 12 sujetos y dos modelos Qwen (`qwen2.5:7b` y
   `qwen3:14b`); una
   interpretación alternativa —exceso específico de WESAD, de la tarea
   estrés/no-estrés o de este `prompt`— no puede descartarse con estos datos.
10. **Una sola familia sostiene H1.** Los dos modelos primarios son Qwen
    (`qwen2.5:7b` y `qwen3:14b`). El control `llama3.1:8b` es de otra familia,
    pero queda 1,9 puntos por debajo de la referencia en limpio (0,875 frente a
    0,894), así que su exceso (0,505 y 0,567) no separa degradación de capacidad
    inicial. Sin un tercer modelo de familia distinta que alcance paridad
    puntual en limpio, H1 no se generaliza a los LLM: se formula como una
    propiedad de la familia Qwen en WESAD. El protocolo pendiente para
    `gemma2:27b` está en `modelos.md` §7.5.

---

## 10. Lo que firmaría en un paper (cinco afirmaciones)

1. **La abstención de los LLM responde a la ausencia declarada de datos, no a su
   inutilidad.** Con todos los campos vacíos se abstienen el 100 % de las veces
   (todos los pares modelo–dataset medidos); con un canal **ausente o
   degenerado** no hay regla compartida: en DREAMT `C3` el rango va del 0,2 % al
   57 % de abstención según el modelo, y `llama3.1:8b` decide en más del 98 % de
   las ventanas en todas las condiciones parciales.
2. **La corrección bajo degradación no se explica por falta de información.** En
   limpio el LLM rinde al nivel de una referencia supervisada con las mismas
   features (0,909/0,890 frente a 0,894 en WESAD, `bal*`); con EDA destruida el
   exceso de coste es +0,263/+0,178 (7b) y +0,373/+0,385 (14b) **en `bal*`**, y la
   referencia apenas se mueve (−0,008/−0,007). En **balanced** —la medida que no
   premia al clasificador degenerado— el 14b cae a **0,508** y su accuracy (0,826)
   queda **por encima de su tasa base**: H1 se cita en balanced y `acc*`, nunca en
   accuracy sola. El exceso tiene dos formas opuestas: el 7b pierde el recall
   de no-estrés (0,909 → 0,414 en `C4`) y el 14b el de estrés (0,819 → 0,024),
   de modo que el
   agregado no describe un único mecanismo. Tampoco es un efecto de tamaño: el
   factorial de cuatro celdas da signos opuestos en los dos pares intra-familia
   (§3) y ninguna celda se acerca a la referencia.
3. **Los claims que el modelo emite son localmente verdaderos según la regla
   incluso cuando la conclusión es falsa**, y la tasa de veracidad **no se hunde**
   al degradar la evidencia (0,768 → 0,811 y 0,876 → 0,912 con el cero; 0,915 en
   C4) mientras la decisión se hunde. La subida es un efecto del cero: con la
   ausencia declarada la tasa cae a 0,754/0,744 (7b) y 0,822/0,825 (14b). No es
   monótono: el mínimo está en C2 (0,740/0,842). En el eje exploratorio de
   coherencia, dos de cada tres claims verdaderos contradicen la decisión tomada.
4. **La representación no es un factor de mejora sino de modo de fallo**, y su
   efecto es específico de la tarea: en WESAD el texto **duplica** el coste de la
   degradación (−0,512 frente a −0,226) y pierde **7,3 puntos** ya en limpio; en
   DREAMT, con el motor del servidor, ambos formatos detectan igual la ausencia y
   el efecto desaparece.
5. **La confianza y la certeza no son incertidumbre, y la calidad sí que depende de
   la tarea**: dos valores de confianza con ECE hasta 0,298, una ventana 10/10 con
   confianza 85 ± 0,0 en 20 repeticiones, certeza *creciente* con el ruido en
   PhysioNet y un SQI que **no demuestra nada en WESAD** (ΔSQI con cambio de
   signo). El 0,873 de PhysioNet mide **detectar `noisy`**, no si la calidad
   añade información a la confianza: es casi circular y no valida H6.

**Implicación de diseño**: si el objetivo es que un sistema clínico se calle
cuando no puede decidir, **no basta con pedírselo en el prompt** (ablación
solo-prompt: la abstención en datos corruptos cae a 0 %). Hace falta una
**comprobación estructural determinista** de la entrada, y esa compuerta recupera
la abstención sin coste en limpio.

---

## 11. Dónde está cada número

| Qué | Documento |
|---|---|
| Diseño primario WESAD (424, dos modelos, H1–H6) | [`resultados_jerarquia.md`](resultados_jerarquia.md) |
| Matriz 2 modelos × 2 tareas × 5 condiciones (567) | [`resultados_binario.md`](resultados_binario.md) |
| Corpus de 4 clases, H1–H6 y degradación | [`resultados_degradacion.md`](resultados_degradacion.md) |
| Repeticiones y varianza de muestreo | [`repetitions.md`](repetitions.md) |
| Compuerta de consistencia (P1) | [`consistencia.md`](consistencia.md) |
| Claims: veracidad y coherencia | [`claims_h5.md`](claims_h5.md) · [`h5_relevancia.md`](h5_relevancia.md) |
| Claims: suficiencia (preregistro) | [`h5_suficiencia.md`](h5_suficiencia.md) |
| DREAMT piloto (3 modelos, 4 sujetos) | [`piloto_dreamt.md`](piloto_dreamt.md) |
| DREAMT escala (3 modelos + cuarto brazo 14B, 12 sujetos) | [`escala_dreamt.md`](escala_dreamt.md) |
| PhysioNet/CinC 2017 | [`p3_physionet.md`](p3_physionet.md) |
| Inventario de experimentos y estados | [`experimentos.md`](experimentos.md) |
