# Revisión ZAI — reflexiones externas y respuestas

Documento de trabajo para la serie de reflexiones externas sobre `paper/ACL2027`.
Cada entrada conserva el texto recibido, la respuesta del asistente y la acción
realizada. No sustituye a `docs/evolucion.md` ni a `SESSION_STATE.md`.

---

## Reflexión 1 — Tamaño muestral, bootstrap, LOSO, potencia y multiplicidad

### Texto recibido

```text
3.1  El tamaño muestral y los intervalos bootstrap
La unidad de generalización es el sujeto; n = 12 sujetos en WESAD. Sobre esos 12 sujetos se calculan todos los intervalos por bootstrap agrupado (2.000 remuestreos en H1, 1.000–10.000 en H5). Los IC son estrechos: el exceso 7b en C4 se reporta como 0,263 [0,197; 0,331] (Tabla 3.2), el 14b en C5 como 0,385 [0,314; 0,451]. Para un revisor ACL exigente esto es estadísticamente delicado por tres razones simultáneas:
•  (a)  el bootstrap agrupado por sujeto con n = 12 no es robusto a la heterogeneidad intersujeto. El propio paper reconoce (§2.3.1) que “con 12 sujetos, una media alta puede depender de dos o tres sujetos”; el IQR por sujeto en WESAD es 0,137 con IC [0,015; 0,345], lo que confirma que la distribución es gruesa y asimétrica. Un IC bootstrap en ese régimen no es falso, pero es optimista: refleja la variabilidad dentro de la muestra, no la incertidumbre sobre nuevos sujetos.
•  (b)  no se reporta análisis de influencia leave-one-subject-out para H1 (sí se hace para H5 en §3.2, donde retirar un sujeto altera la tasa de coherencia de C0 como máximo en 0,038). La pregunta “¿se sostiene el exceso si se deja fuera al sujeto más favorable?” queda sin respuesta para la hipótesis principal.
•  (c)  ningún cálculo de potencia a priori. El margen fijo de 0,05 como “tamaño mínimo de efecto” se justifica por convención (§1.1.1) y el propio §2.3.1 admite que con δ = 0,05 tres de cuatro brazos fallan TOST y que “0,05 es demasiado estricto para 12 sujetos”. Si el margen se mueve a 0,10 para salvar la paridad, también debería justificarse la potencia para detectar un exceso de 0,178 (el menor de los reportados) con n = 12.
3.2  Multiplicidad no corregida
El paper realiza un número grande de contrastes sin corregir el error familia. Solo en el cuerpo principal se reportan:
•  2 modelos × 2 condiciones extremas × 2 métricas (bal*, F1*) = 8 IC del exceso en H1 (Tabla 3.2, 3.4).
•  4 brazos × 5 condiciones × 2 métricas (coherencia, contrarias verdaderas) = 40 celdas en H5 (Tabla 3.10). •  4 brazos × 5 condiciones × 2 lados (stress, non-stress) = 40 celdas por lado (Tabla 3.11).
•  4 conjuntos de firma × 4 brazos × 4 condiciones = 64 celdas de sensibilidad (Tabla 3.20).
•  4 contrastes auxiliares P1–P4 + H5′ exploratorio (Tabla 3.18) + interacción representación×condición (Tabla 3.13) + exceso de omisión (Tabla 3.15, 11 celdas con IC excluyendo el cero).
•  3 corpus externos (DREAMT, UBFC-Phys, PhysioNet/CinC 2017), cada uno con varios sub-brazos.
Bajo la hipótesis nula global y sin corrección, la probabilidad de que al menos un IC excluya el cero por azar es sustancial. El paper declara exploratorios H5′ y la auditoría por AUROC, lo cual es correcto, pero sigue citándolos en el veredicto de H5 (§4.2) como apoyo, y no aplica ninguna corrección (Holm-Bonferroni, Benjamini-Hochberg, o jerárquica) sobre los contrastes confirmatorios.
Revisor.  Acción obligatoria. Reportar la familia de contrastes confirmatorios definida a priori, aplicar Holm o BH sobre los IC que excluyen el cero dentro de esa familia, y eliminar H5′ del cuerpo de evidencia del veredicto (moverlo a un apéndice claramente etiquetado como “post-data, no confirmatory”). Sin esta corrección, las conclusiones están sobre el riesgo de error tipo I familiewise.
```

### Respuesta del asistente

**Opinión: el fondo es correcto, pero la forma mezcla cosas distintas.** La
observación acierta en tres puntos —falta una familia confirmatoria explícita,
falta influencia LOSO en H1 y H5′ no debería estar dentro del veredicto—, pero
trata celdas descriptivas como si fueran contrastes confirmatorios y propone una
corrección técnicamente imprecisa: Holm y BH se aplican a **p-valores**, no a
intervalos de confianza.

No se tocó el paper en ese momento; fue solo la lectura.

#### 1. n = 12 y bootstrap

La preocupación es legítima, con matices.

- **Cierto:** con 12 conglomerados, el bootstrap percentil puede ser optimista
  en las colas. Los IC describen la incertidumbre sobre la media de **esta
  cohorte**, no son intervalos de predicción para sujetos nuevos. WESAD son 12
  sujetos de conveniencia, no una muestra aleatoria de la población.
- **Matiz:** el bootstrap por sujeto **sí** modela la heterogeneidad entre
  sujetos; el problema es que la estima con 12 puntos, no que la ignore. Además,
  el exceso de H1 es una **diferencia emparejada**: la heterogeneidad que afecta
  igual al modelo y a la referencia se cancela. El IQR 0,137 [0,015; 0,345] es
  de A2 —dispersión de la referencia entre sujetos—, no el IC del exceso; sirve
  para decir que la cohorte es gruesa, pero no demuestra por sí solo que el IC
  del exceso sea optimista.
- **Qué haría:** añadir como sensibilidad un bootstrap BCa o *wild cluster
  bootstrap*, un rango LOSO/jackknife del exceso y una prueba de signos o
  permutación pareada. Y una frase explícita: «los IC son within-sample; no son
  intervalos de predicción para sujetos nuevos». Con el exceso menor en 0,178
  [0,125; 0,231], es probable que la conclusión no cambie, pero hay que mostrarlo.

#### 2. LOSO en H1

**Correcto: es un hueco.** Ya se hace para H5 y es barato hacerlo para H1, sin
LLM. Añadiría el rango de los cuatro excesos al retirar cada sujeto, si algún
sujeto cambia el signo y cuánto se mueve el mínimo. También lo haría para los
recalls por clase, que son la descomposición del exceso. Si ningún sujeto lo
sostiene solo, el argumento gana mucho; si uno lo sostiene, hay que decirlo.

#### 3. Potencia

**Parcialmente correcto.** El paper ya justifica el margen TOST de B por
potencia, pero no reporta una **MDE** (mínimo efecto detectable) para H1.

- Añadiría una MDE a 80 % de potencia para el diseño pareado con n = 12 y la
  desviación observada, o una simulación pequeña. Evitaría la potencia *post
  hoc*, que no informa.
- El revisor mezcla dos cosas: el 0,05 de H1 como tamaño mínimo de efecto y el
  0,05/0,10 de TOST de B como margen de equivalencia para el cribado de corpus.
  Son decisiones distintas. El 0,10 es una sensibilidad del cribado, no el test
  de H1.
- Con SD pareadas de 0,08–0,11, la MDE probablemente está muy por debajo de
  0,178, lo que apoyaría la potencia; pero hay que calcularlo, no afirmarlo.

#### 4. Multiplicidad

Aquí es donde discrepo de la forma.

La lista del revisor mezcla capas que no son la misma familia:

- **Confirmatorio H1:** los cuatro excesos de `bal*` (2 modelos × 2 condiciones).
  Si F1 macro se usa como confirmación, ocho; si es robustez, no entra.
- **Confirmatorio H5:** el contraste preespecificado de
  heterogeneidad/dependencia —la interacción o el patrón de ΔR—, no las 40
  celdas de la tabla.
- **Secundario/robustez:** F1, recalls por clase, control `llama`, sensibilidad
  de firma.
- **Descriptivo:** las 40 celdas de H5 y las 40 por lado. No son 40 tests
  independientes de una hipótesis global; son un mapa.
- **Exploratorio/post-data:** H5′, auditoría AUROC, exceso de omisión.
- **Validaciones externas:** DREAMT, UBFC-Phys y PhysioNet tienen roles propios y
  no se agrupan en la misma familia.

Aplicar Holm o BH a las 40/64 celdas sería un error de diseño: testearía otra
hipótesis y castigaría celdas que no sostienen el veredicto. Lo correcto es:

1. Definir la familia confirmatoria **antes** de mirar los resultados.
2. Calcular p-valores dentro de esa familia.
3. Aplicar **Holm** si la familia es pequeña (H1: 4 u 8; H5: 1 o 4). BH solo si
   se quiere controlar FDR en un conjunto exploratorio, y entonces ya no es
   confirmatorio.
4. Reportar p crudos y ajustados; mantener los IC como descriptivos o usar
   intervalos simultáneos.
5. Etiquetar las tablas de 40/64 celdas como descriptivas y no usar sus
   estrellas sueltas como evidencia.

Con los IC actuales, Holm sobre los cuatro excesos de H1 probablemente no
cambiaría ninguna decisión: el más cercano a cero es 0,178 [0,125; 0,231]. Pero
hay que demostrarlo, no suponerlo. En H5, el veredicto ya se apoya en la
interacción con p y LOSO; las 40 celdas no deben corregirse como si fueran 40
tests.

#### 5. H5′ y el veredicto

**Correcto, y además hay un problema más amplio.** H5′ está dentro del bloque de
veredicto y se lee como apoyo aunque diga «exploratorio». Debe salir a una
subsección o apéndice claramente etiquetado como post-data, no confirmatorio.

Pero no es el único: la auditoría AUROC y el desglose por acierto también están
dentro del veredicto. Si el criterio es «nada exploratorio en el veredicto», hay
que sacar o reclasificar los tres. El veredicto debe descansar solo en el
contraste preespecificado de H5; lo demás son acotaciones y lecturas.

#### 6. Qué haría, como mínimo

1. Una subsección breve de **«Familia confirmatoria, multiplicidad e
   influencia»** en métodos: familia H1/H5, Holm, p crudos y ajustados, LOSO de
   H1, MDE y alcance de los IC.
2. **Mover H5′** —y, por coherencia, la auditoría AUROC y el desglose por
   acierto— fuera del cuadro de veredicto, como exploratorio post-data.
3. Etiquetar las tablas de 40/64 celdas como **descriptivas**, no confirmatorias.
4. No cambiar cifras, H5 ni el veredicto.

#### 7. Qué no haría

- No aplicar Holm/BH a las 40/64 celdas.
- No convertir H5′ en confirmatorio.
- No usar potencia *post hoc*.
- No cambiar los excesos de H1 ni el veredicto de H5.

**Coste:** una o dos páginas, sin llamadas al LLM. La conclusión probablemente no
cambia; el paper gana defensa. La versión mínima —familia + Holm 4/8 + LOSO H1 +
MDE + mover H5′— es suficiente para responder a la observación.

### Acción realizada

Se implementó la **versión mínima** acordada, sin cambiar H1/H5, las cifras, el
prompt, la firma, las condiciones ni `config.json`.

- **Familia confirmatoria de H1:** los cuatro excesos de `bal*` (7b/14b × `C4`/
  `C5`). F1, los recalls por clase, el control de familia y los corpus externos
  quedan fuera como robustez, descomposición o validación. Si se incluyeran en
  una familia de ocho, el ajuste sería más conservador, pero no son el estimando
  de H1.
- **Familia confirmatoria de H5:** las cuatro interacciones (2 modelos × 2
  métricas). Las 40 + 40 celdas por condición y las 64 de sensibilidad se
  etiquetan como descriptivas.
- **LOSO, permutación, Holm y MDE:** `class_excess` guarda `per_subject` y el
  nuevo `scripts/analyze_h1_inference.py` calcula LOSO, permutación exacta de
  signos, Holm, MDE e IC bootstrap. Nuevo `docs/h1_inferencia.md` y 5 tests.
- **Paper:** nueva §2.3.2 «Inferencia, multiplicidad e influencia»; párrafo de
  influencia/multiplicidad/potencia en H1; frase de Holm en H5; H5′ movido fuera
  del bloque de conclusión y marcado como post-data; auditoría AUROC marcada como
  exploratoria.
- **Resultados:** LOSO positivo en los cuatro brazos y cambio máximo **0,030**;
  `p ≤ 0,001` y `p_Holm ≤ 0,002`; MDE 80 % = **0,084–0,133**, por debajo del
  menor exceso (0,178). En H5, los tres contrastes significativos quedan en
  `p_Holm ≤ 0,004` y la coherencia del 14b en 0,83.
- **Estado en ese momento:** paper **40 páginas**, 0 *Overfull*/0 *Underfull*, 0
  referencias sin resolver; suite **1.004/1.004**. Tras la aclaración de H5′ de
  la reflexión 2, el paper pasó a **41 páginas**.
- **No se añadió** BCa/*wild cluster bootstrap* ni intervalos simultáneos; quedan
  como extensión opcional. Tampoco se cambió el veredicto de H5 ni el de H1.

---

## Reflexión 2 — H5′: criterio fijado después de ver los datos

### Texto recibido

```text
H5′: el criterio se fija después de ver los datos
El §1.2 declara explícitamente que H5′ es “una reformulación exploratoria posterior a los datos”. Sin embargo, la Tabla 3.18 se integra en el veredicto de H5: “El contraste H5′ muestra que, en el 7b degradado, la coherencia añade información sobre la corrección más allá de la veracidad; en el 14b no, de modo que el incremento es específico del régimen que ya separaba H5. Es un análisis exploratorio y no altera el veredicto”. Esa última frase es una salvaguarda nominal, pero la anterior usa H5′ para interpretar el mecanismo. En términos de práctica ACL/ARR, esto es un uso ambiguo: o es exploratorio y no se cita como evidencia, o es confirmatorio y se preregistra.
```

### Respuesta del asistente

La cita literal corresponde a la versión **anterior** a la corrección del bloque
anterior. En el PDF actual H5′ ya no está dentro del bloque de veredicto: se
movió a un párrafo posterior y se declara que no forma parte de él. El problema
literal, por tanto, ya estaba corregido.

Pero la objeción de fondo seguía siendo válida en parte. Aunque H5′ estuviera
fuera del cuadro de veredicto, el resumen decía que «confirma» y los párrafos de
resultados y discusión usaban «se apoya», «refuerza» y «muestra». Eso es seguir
usando H5′ como evidencia interpretativa del mecanismo, aunque se etiquete como
exploratorio. La etiqueta no basta si el lenguaje de al lado afirma.

La decisión correcta es la primera rama de la disyuntiva: **H5′ es exploratorio y
no se cita como evidencia**. No se convierte en confirmatorio ni se presenta como
preregistrado, porque el criterio se fijó después de ver los datos; hacerlo pasar
a confirmatorio sería un cambio *post hoc*. Tampoco se mueve a un apéndice: ya
está fuera del veredicto y, tras quitar el lenguaje de confirmación, su lugar en
resultados es una lectura exploratoria legítima. Moverlo sería una decisión de
maquetación, no de estatus inferencial.

### Acción realizada

- **Resumen:** se sustituyó «solo confirma ese incremento en el 7b» por «un
  análisis exploratorio posterior (...) solo observa ese incremento en el 7b,
  sin valor confirmatorio».
- **§3.2:** «H5′ se apoya» pasó a «el patrón exploratorio de H5′ coincide»;
  «refuerza» pasó a «es compatible con»; se añadió que no se usa como evidencia
  del veredicto ni para reclasificar H5 como confirmatoria.
- **§4.2:** «muestra» pasó a «se observa»; «de modo que el incremento es
  específico» pasó a «el patrón es compatible con que el incremento sea
  específico»; se mantiene que no forma parte del veredicto y no altera su
  lectura confirmatoria.
- **Sin cambios:** H5′, sus cifras, la tabla 3.18, el veredicto de H5, H1, el
  prompt, la firma, las condiciones y `config.json`. No se hicieron llamadas al
  LLM.
- **Paper:** recompilado; **41 páginas**, 0 *Overfull*/0 *Underfull*, 0
  referencias sin resolver. El aumento de 40 a 41 viene del texto añadido en la
  aclaración; no se recortó el cuerpo para forzar el número anterior.

---

## Reflexión 3 — Las cotas de Manski en C5 incluyen el cero

### Texto recibido

```text
Las cotas de Manski en C5 incluyen el cero
La Tabla 3.16 reporta la suficiencia con cotas de Manski: la brecha de C4 del 7b queda en [+0,220; +0,369] (robusta), pero la de C5 queda en [−0,071; +0,083], que incluye el cero. El texto lo admite: “la brecha de C5 no es concluyente”. Sin embargo, el abstract y el veredicto de H5 siguen usando “277 de 286 ventanas” como evidencia central. El número 277/286 incluye C4 y C5; si la brecha en C5 no es concluyente bajo Manski, la afirmación de suficiencia debe restringirse a C4 en todos los sitios donde se cita como hallazgo.
```

### Respuesta del asistente

La objeción es correcta en lo esencial. El **277/286** es un recuento
descriptivo de consistencia, no la brecha de Manski; pero se estaba usando como
si resumiera la suficiencia de las dos condiciones. Al mezclar **C4** (brecha
robusta) con **C5** (brecha que incluye el cero), el agregado transmite una
conclusión que solo sostiene una de sus partes. La etiqueta «descriptivo» no
arregla el problema si el número aparece en el resumen y en el veredicto como
evidencia central.

La decisión correcta es restringir la afirmación de suficiencia a **C0 y C4**.
En C4 el resultado es fuerte: **145/151 = 0,960** en el estrato de estrés falso
frente a **4/151 = 0,026** del control aleatorio, y la brecha global de C4 es
**+0,433** [0,260; 0,609], con cotas de Manski **[+0,220; +0,369]**. En C5 se
mantiene el patrón descriptivo (95/97 = 0,979), pero no se usa como evidencia:
la brecha global es +0,097, con Manski **[−0,071; +0,083]**, y la abstención
asimétrica del control puede explicarla.

No se cambia el veredicto de H5 ni sus cifras: la suficiencia es una
contraprueba y el veredicto descansa en la interacción y en la coherencia. Lo
que cambia es el **alcance** de la contraprueba: C4 sí, C5 no.

### Acción realizada

- **Resumen:** las dos menciones de 277/286 se sustituyeron por **C4: 145/151
  (0,960)**, control aleatorio **4/151 (0,026)**, con la frase explícita «en C5
  la ventaja no es concluyente».
- **Veredicto de H5:** se añadió la brecha de C4 **+0,433 [0,260; 0,609]** y sus
  cotas de Manski **[+0,220; +0,369]**; el estrato de estrés falso se restringió
  a **C4 145/151 (0,960)** frente a **4/151 (0,026)**, y se declara C5 no
  concluyente.
- **§3.2:** el agregado 277/286 se sustituyó por **C4 145/151 (0,960)**; se
  mantiene la explicación de por qué C5 no sostiene la suficiencia y se añade
  que la afirmación se restringe a **C0 y C4**.
- **Tabla 3.16:** la nota indica que la brecha de C5 no es concluyente (Manski
  [−0,071; +0,083]) y que la suficiencia se restringe a C0 y C4.
- **Docs actualizados:** `conclusiones.md`, `experimentos.md`,
  `resultados_jerarquia.md`, `h5_suficiencia.md`, `h5_auditoria.md` y
  `README.md`. En `h5_suficiencia.md` la P3 conserva el agregado **277/286 =
  0,969** (C4 145/151 = 0,960; C5 95/97 = 0,979) y se añade que la **afirmación
  de suficiencia** se restringe a C4; en `h5_auditoria.md` el agregado se marca
  como descriptivo y se explica por qué no es el hallazgo de suficiencia.
- **Sin cambios:** H5, su veredicto, H1, las cifras de coherencia, el prompt, la
  firma, las condiciones y `config.json`. No se hicieron llamadas al LLM.
- **Paper:** recompilado; **42 páginas**, 0 *Overfull*/0 *Underfull*, 0
  referencias sin resolver. El aumento desde 41 viene de la restricción
  explícita a C4 y de la nota de la tabla; no se recortó contenido para forzar
  el número anterior.

---

## Reflexión 4 — El orden decisión → afirmaciones no está contrastado

### Texto recibido

```text
El orden decisión → afirmaciones no está contrastado
El esquema de salida (§2.2.3) emite primero la decisión y después las afirmaciones. La discusión (§4.2) interpreta esto como una relación normativa de apoyo, no causal: una afirmación verdadera que contradice la decisión se llama “racialización posterior fallida”. Esta interpretación es plausible, pero el propio paper reconoce en la página 30: “Invertir el orden — pedir primero las afirmaciones y después la decisión — es un contraste barato que no se ejecutó aquí y queda como extensión”.
El problema es que sin ese contraste el veredicto de H5 depende de la interpretación del orden. Si las afirmaciones se emiten primero y la decisión se reconstruye a partir de ellas, la “coherencia” podría caer, subir, o no cambiar; las tres respuestas tendrían implicaciones distintas para la interpretación. El piloto claims-only (§4.2) — que sí se ejecutó — muestra que reconstruir la decisión desde las afirmaciones recupera la clase en limpio (0,737 en 7b y 0,811 en 14b) y la pierde bajo degradación (0,579 y 0,490). Ese resultado es informativo pero no equivalente al contraste de orden, porque el piloto reconstruye con la misma firma externa, no deja que el modelo decida.
Revisor. Acción obligatoria. Ejecutar el contraste afirmaciones → decisión en al menos C0 y C4 para los dos modelos primarios. Sin ese dato, la frase “racionalización posterior fallida” es una conjetura, no una conclusión, y no debería aparecer en el abstract ni en el veredicto.
```

### Respuesta del asistente

La objeción es correcta y no se puede resolver con una nota. El paper tenía dos
cosas distintas mezcladas: (i) una descripción observable —el esquema emite
`decision` antes que `claims` y la coherencia se mide como apoyo normativo— y
(ii) una interpretación causal —la contradicción como «racionalización posterior
fallida»—. La primera se sostiene con el diseño actual; la segunda exige
manipular el orden y observar si el comportamiento cambia. El piloto
claims-only no basta: elimina el token de decisión y reconstruye la clase con
una regla fija, así que no mide qué hace el modelo cuando decide **después** de
sus afirmaciones.

Por eso se hacen dos cosas. Primero, se retira el lenguaje de conclusión del
abstract y de la discusión: la «racionalización posterior» queda explícitamente
como hipótesis sobre el orden causal interno, no como resultado. Segundo, se
implementa el contraste de orden como experimento E15
([`h5_order.md`](h5_order.md)), con P0 mecánico y de manipulación, y se deja
listo para ejecutar en el servidor.

**No se ha ejecutado todavía.** El entorno del agente no tiene acceso SSH al
clúster: la clave local no está autorizada en `horacio.lsi.uned.es` ni en
`sirius.lsi.uned.es`, y el job debe lanzarse desde la sesión del usuario con
`~/data/launch_lsi.sh`. No se
simula el resultado ni se presentan cifras nuevas. Lo que sí se ha hecho es
verificar el P0 sin LLM en local: el prompt publicado se reconstruye byte a byte
y el prompt claims-first coloca `claims` antes de `decision` en `C0` y `C4`
para los dos modelos (`prompt=1.000`, `order=1.000`). También se hizo un smoke
de una llamada local con `qwen2.5:7b` en un directorio aislado
(`/tmp/opencode/order_smoke`), sin usar esos datos como resultado.

### Acción realizada

- **Paper, resumen:** se eliminó «una contradicción como una racionalización
  posterior fallida». Ahora dice que la coherencia se interpreta como apoyo
  normativo y **no** como evidencia de una relación causal; una contradicción se
  registra como inconsistencia entre afirmaciones y decisión.
- **Paper, §4.2:** se eliminó «no es una cadena de razonamiento, sino una
  justificación posterior» y la definición de «racionalización posterior
  fallida». El texto afirma que el orden de la salida no identifica el orden del
  cómputo interno, que la contradicción no permite concluir precedencia causal y
  que, sin el contraste de orden, la lectura de racionalización sería una
  hipótesis. Se añade que el piloto claims-only no la sustituye porque
  reconstruye con la firma externa y no deja decidir al modelo.
- **Nuevo experimento E15:** `sources/phase2/prompt_builder.py` incorpora
  `build_claims_first_prompt`; `scripts/run_h5_order.py` implementa
  `export`/`generate`/`evaluate`; `sources/pipelines.py` y `paramsManager.py`
  registran `--experiment order`; `tests/test_order.py` cubre prompt, validador,
  métricas y CLI. Diseño: 7b y 14b, `C0`/`C4`, 12 sujetos de evaluación,
  representación numérica, **1.634 llamadas** (847 + 787).
- **Preregistro:** [`h5_order.md`](h5_order.md) fija antes de generar las
  métricas (acuerdo, `bal`, coherencia propia y cruzada, cambios de lado,
  reconstrucción, bootstrap por sujeto), las tres lecturas posibles, los
  falsadores y los límites. El contraste es exploratorio y **no altera el
  veredicto de H5**.
- **P0 ejecutado sin LLM:** export local correcto para los dos modelos y las dos
  condiciones; el prompt reconstruido coincide y el orden es
  `claims` → `decision`.
- **Smoke local aislado:** una llamada con `qwen2.5:7b` en
  `/tmp/opencode/order_smoke`; respuesta válida y `claims_before_decision=True`.
  No se usa como dato del paper.
- **Pendiente de ejecución en servidor:** los cuatro jobs (generar/evaluar 7b y
  14b) con los comandos de `h5_order.md` §7. Hasta que existan, el paper no
  presenta la racionalización posterior como conclusión.
- **Sin cambios:** H5, su veredicto, H1, las cifras de coherencia y suficiencia,
  el prompt publicado, la firma, las condiciones y `config.json`. No se hizo
  ninguna llamada al LLM para el corpus del paper.
