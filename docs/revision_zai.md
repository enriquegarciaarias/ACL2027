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
- **Familia confirmatoria de H5:** en la corrección inicial eran las cuatro
  interacciones (2 modelos × 2 métricas). **Actualización (decisión de diseño,
  2026-12-25):** la familia confirmatoria vigente de RQ2 son los dos contrastes
  modelo × condición en coherencia (14b−7b, Holm sobre dos); las interacciones
  representación × condición (2 modelos × 2 métricas), las 40 + 40 celdas por
  condición y las 64 de sensibilidad se etiquetan como descriptivas. Detalle en
  [`h5_robustez.md`](h5_robustez.md).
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

**En el momento de esta reflexión, no se había ejecutado.** El entorno del
agente no tenía acceso SSH al clúster: la clave local no estaba autorizada en
`horacio.lsi.uned.es` ni en `sirius.lsi.uned.es`, y el job debía lanzarse desde
la sesión del usuario con `~/data/launch_lsi.sh`. No se simuló el resultado ni
se presentaron cifras nuevas. Lo que sí se hizo fue verificar el P0 sin LLM en
local: el prompt publicado se reconstruye byte a byte y el prompt claims-first
coloca `claims` antes de `decision` en `C0` y `C4` para los dos modelos
(`prompt=1.000`, `order=1.000`). También se hizo un smoke de una llamada local
con `qwen2.5:7b` en un directorio aislado (`/tmp/opencode/order_smoke`), sin usar
esos datos como resultado.

**Actualización (2026-12-12).** E15 se ejecutó en el servidor (1.634/1.634
llamadas) y se integró en el paper §4.2 y la Tabla 4.1; los resultados están en
[`h5_order.md`](h5_order.md) §9. No identifican el orden interno ni cambian el
veredicto de H5.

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

---

## Reflexión 5 — Few-shot de tres sujetos y exclusión post-hoc de temperatura/movimiento

### Texto recibido

> Tres ejemplos es poco para estabilizar la política de un LLM, y no se reporta
> sensibilidad a la elección de S2–S4 (qué pasaría con S5–S7, o con tres sujetos
> aleatorios). Para un revisor ACL esto es relevante porque los ejemplos pueden
> inducir un sesgo de decisión (los tres ejemplos son uno por clase, pero la
> política de abstención y la forma de las afirmaciones se aprende de ellos).
>
> La declaración [sobre temperatura y movimiento] es razonable fisiológicamente,
> pero sin evidencia cuantitativa (correlación con la etiqueta, correlación con
> el orden del protocolo) queda como una poda post-hoc del espacio de
> características.

### Respuesta del asistente

Son dos problemas distintos y conviene no mezclarlos.

**Temperatura y movimiento.** La exclusión no fue una poda silenciosa: el
proyecto ya tenía las medidas, pero el paper no las reportaba. La temperatura
de pecho sigue el orden del protocolo (media por sujeto $r=0{,}80$; 14/15
sujetos con $|r|>0{,}5$) y además separa estrés de no-estrés (AUC 0,82). El
movimiento de pecho separa estrés de *baseline* (AUC 0,92 de media; 0,928 en
S2), pero **no** sigue la fase (media $r=0{,}05$; 0/15 con $|r|>0{,}5$). Son dos
confusores de naturaleza distinta: temperatura = orden; movimiento = actividad
física asociada a la tarea. La frase del paper se puede sostener, pero solo si
se acompaña de la medida y del script que la reproduce.

**Few-shot.** Tres ejemplos no estabilizan una política, y la elección S2–S4
puede sesgar tanto la decisión como la forma de las afirmaciones. Hay que
separar dos sensibilidades:

1. **Sensibilidad de los estadísticos del prompt.** Se puede auditar sin LLM:
   recalcular los ejemplos con todos los triples de sujetos y ver cuánto cambia
   el vector que ve el modelo.
2. **Sensibilidad de las decisiones.** Requiere volver a llamar al modelo con
   otros ejemplos y comparar, ventana a ventana, con el prompt publicado.

La primera es barata y debe entrar en el paper. La segunda es un piloto
exploratorio: cambiar los ejemplos del corpus primario invalidaría las 5.670
respuestas y rompería la comparabilidad de H1–H5. Un piloto con 7b, una muestra
estratificada y cuatro conjuntos de ejemplos acota la dependencia sin
reabrir el diseño primario. Los brazos con sujetos de evaluación (S5–S7 y
triples aleatorios) son **diagnósticos**, no un split válido: introducen
estadísticos de test en el prompt y solo miden cuánto se mueve la política.

### Acción realizada

- **Análisis de confusores:** nuevo `scripts/analyze_confounders.py`, que
  calcula la correlación intra-sujeto con la fase, la AUC univariante frente a
  la etiqueta y el `balanced accuracy` de la fase sola; informe en
  `results/output/WESAD/PHASE2/confounders_report.json` y tests en
  `tests/test_confounders.py`.
- **Paper §2.1.1:** párrafo con las cifras —fase sola 0,857 [0,820; 0,890];
  temperatura $r=0{,}80$ (14/15) y AUC 0,82; movimiento AUC 0,92 (0,928 en S2)
  pero $r=0{,}05$ con la fase— y referencia al script. «No es una poda
  post hoc».
- **Auditoría del few-shot:** nuevo `scripts/run_fewshot_sensitivity.py` y
  [`fewshot_sensitivity.md`](fewshot_sensitivity.md). Sobre los 455 triples, el
  ejemplo de estrés mueve HR de 0,41 a 3,00, EDA de 0,26 a 2,54 y SCR de 0 a 3;
  en 3/455 la EDA del estrés no supera a no-estrés y en 74/455 el SCR es cero.
- **Paper §2.2.2:** párrafo con la auditoría y la decisión de congelar el
  prompt; el piloto de decisiones se reporta aparte y no se usa para reestimar
  H1/H5.
- **Piloto exploratorio ejecutado:** 7b, `C0` numérico, 120 ventanas pareadas y
  cuatro conjuntos (S2–S4, S5–S7 y dos triples aleatorios fijados con semilla
  `20261212`). El control S2–S4 reproduce 119/120 decisiones publicadas. S5–S7
  da acuerdo 0,975 y Δ`balanced` −0,003 [−0,028; +0,024]; el aleatorio B 0,983
  y 0,000 [−0,021; +0,021]; el aleatorio A, con ejemplar de estrés SCR 0 y HR
  z=0,72, baja a 0,825 y Δ`balanced` −0,111 [−0,174; −0,052], con 21/120
  no-estrés reclasificados como estrés. La cobertura no cambia; las
  afirmaciones bajan 0,13–0,32. Resultados en `fewshot_report.json` y en
  [`fewshot_sensitivity.md`](fewshot_sensitivity.md).
- **Lo que no se hizo:** no se aumentó el número de ejemplos. El piloto varía
  **qué** tres ejemplos se usan, no **cuántos**; probar cinco o varios por
  clase sería otro experimento, no una corrección del corpus, porque no hay más
  sujetos de desarrollo y cambiar el prompt invalidaría las 5.670 respuestas.
- **Sin cambios:** H1, H5, sus cifras, el prompt publicado, la firma, las
  condiciones y `config.json`. El corpus primario no se regenera.

---

## Reflexión 6 — La firma fisiológica: 8 de 12 firmas son EDA

### Texto recibido

```text
La firma fisiológica: 8 de 12 firmas son EDA
La Tabla 2.1 firma 12 características: 8 de EDA, 3 de ECG (HR, SDNN, RMSSD) y 1 de respiración. Esto significa que 2/3 de la firma está en una sola modalidad, y esa modalidad es justo la que destruyen C4 y C5. La caída de la coherencia en el brazo 7b textual (ΔR = −0,306) es casi mecánica: si todas las firmas de EDA apuntan a “bajo estrés” (porque el cero se convierte en z ≈ −2,4) y el modelo decide estrés, la coherencia cae por construcción.
El paper introduce el conjunto compact (5 características) y el nulo de permutación de firma (2.000 tablas) para acotar esta objeción (Tabla 3.20). El compact mantiene la lectura (ΔR del 7b textual −0,236 frente a −0,306) y el nulo preserva el signo en el 84–92 % de las tablas. Eso es necesario, pero no suficiente: el compact sigue teniendo 2 de 5 firmas en EDA, y el nulo de permutación preserva la estructura 10+/2−, de modo que el solapamiento con la firma original es alto. Un nulo más estricto — permutar el número de firmas EDA vs ECG vs respiración — no se ejecuta.
Revisor.  Acción obligatoria. (i) Añadir al menos un conjunto de firma sin EDA (solo ECG + respiración) para separar el efecto mecánico del constructivo. (ii) Reportar la sensibilidad al número y composición de la firma, no solo a la permutación de signos. (iii) Validar la firma P0 (11/12 signos) en un fold separado del que se usa para medir la coherencia: la validación actual es circular.
```

### Respuesta del asistente

**La objeción es correcta y el `compact` no bastaba.** `compact` conserva dos
características de EDA, y el nulo de permutación de signos conserva la
estructura 10+/2−; ninguna de las dos cosas separa “la tabla tiene 12 firmas”
de “la EDA aporta 8 de ellas”. El análisis posterior se hizo exactamente para
cubrir las tres acciones.

1. **Conjunto sin EDA.** `no_eda` son las 4 características no
   electrodérmicas (HR, SDNN, RMSSD y `resp_rate_bpm`); `ecg_only` son las 3 de
   ECG. El primero es el conjunto que pedía el revisor (ECG + respiración); el
   segundo es un mínimo más estricto, sin respiración.
2. **Número y composición, no solo signos.** Se añadieron `compact` (5),
   `no_eda` (4), `ecg_only` (3), `no_resp` (11) y `sensitivity` (13), y un
   **nulo de composición** que enumera **todos** los subconjuntos del primario
   del mismo tamaño (220 de 3, 495 de 4, 792 de 5 y 12 de 11). Ese nulo varía
   el número de firmas EDA/ECG/respiración, no solo los signos; es más
   exhaustivo que permutar los conteos. Se reporta como percentil descriptivo,
   no como prueba de significación.
3. **P0 fuera del fold de coherencia.** P0 se calcula en el fold de desarrollo
   S2–S4 (**11/12**), separado de los 12 sujetos de evaluación (S5–S17) con los
   que se mide la coherencia. Se añaden además P0 en evaluación (11/12) y LOSO
   (evaluación 11/11; desarrollo 9–11 al retirar S3). El P0 de evaluación se
   reporta como comprobación de estabilidad, no como validación independiente.

**Lectura.** La caída del 7b textual es, efectivamente, electrodérmica: con el
primario cae −0,306 y con `no_eda` sube +0,032; en el 14b numérico, +0,120 se
convierte en −0,066. La EDA del 7b textual pasa de 0,892 a 0,036 mientras el ECG
apenas baja (0,693 a 0,618); en el 14b textual la EDA sube a 0,997 y el ECG baja
(0,624 a 0,572). El nulo sitúa `no_eda` en el percentil 93,3 del 7b textual y
`ecg_only` en 11,0/12,9 del 14b textual/numérico. La objeción acierta en el
mecanismo, pero no anula H5: la heterogeneidad entre modelos y representaciones
se mantiene; lo que se corrige es la lectura de que la trayectoria fuera una
propiedad estable de la tabla completa.

**Matiz de independencia.** S2–S4 es el fold de desarrollo y no coincide con
los sujetos de evaluación, pero también es la fuente de los ejemplos *few-shot*.
P0 no usa el LLM ni el prompt —solo medianas fisiológicas—, así que la
circularidad con la medición de la coherencia queda rota; no hay un tercer fold
disponible para separar además el prompt.

### Acción realizada

- **Código:** `NO_EDA_FEATURES` y `ECG_ONLY_FEATURES` en
  `sources/phase3/signatures.py`; `by_channel`/`channel_macro` en
  `sources/phase3/claims.py`.
- **Scripts:** `scripts/analyze_signature_p0.py` (P0 de desarrollo, evaluación
  y LOSO), `scripts/analyze_composition_null.py` (subconjuntos exhaustivos) y
  los nuevos conjuntos en `scripts/analyze_coherence_sets.py` y
  `scripts/analyze_degradation.py`.
- **Resultados:** 7b textual −0,306 → **+0,032** con `no_eda`; 14b numérico
  +0,120 → **−0,066**; 14b textual +0,139 → +0,037; 7b numérico +0,002 →
  +0,177. Por modalidad: EDA 0,892→0,036 y 0,868→0,997; ECG 0,693→0,618 y
  0,624→0,572. Nulo: `no_eda` 93,3 (7b textual), 11,4/23,7 (14b
  numérico/textual); `ecg_only` 79,5/12,9/11,0; `compact` 54–71. P0: S2–S4
  11/12, evaluación 11/12, LOSO evaluación 11/11, desarrollo 9–11 (S3).
- **Documentación:** [`h5_signature_sensitivity.md`](h5_signature_sensitivity.md),
  `h5_relevancia.md` §12.1.1, `experimentos.md` §3.17,
  `resultados_jerarquia.md` §5.9.1 y `split_dev_test.md` §3.2.
- **Paper:** §2.3 (P0 en S2–S4/LOSO), §3.2 (Tablas 3.21–3.22 y párrafos de
  composición, modalidad, nulo y P0), §4.2 y apéndice de la firma. **45
  páginas**, 0 *Overfull*/0 *Underfull*, 0 referencias sin resolver.
- **Sin cambios:** H1, H5, sus cifras, el prompt, la firma primaria, las
  condiciones y `config.json`; sin llamadas nuevas al LLM.
- **Tests:** `test_signature_p0.py`, `test_composition_null.py`,
  `test_signatures.py` y `test_claims.py`; suite **1.029/1.029**.

---

## Reflexión 7 — La suficiencia reproduce la decisión, no la corrección

### Texto recibido

```text
La suficiencia reproduce la decisión, no la corrección
La Tabla 3.16 mide si reinyectar solo las características citadas reproduce la decisión publicada. La respuesta es sí (brecha +0,138 y +0,229 en C0, +0,433 en C4 del 7b), y el abstract lo usa como hallazgo central: “en 277 de los 286 casos en los que se produjo una decisión errónea sobre el estrés bajo condiciones de degradación severa, al proporcionar únicamente las características citadas por el modelo, este reproduce su decisión original”.
Esta redacción es engañosa. La métrica mide consistencia con la decisión, no corrección: si el modelo decide mal y reproduce su decisión con lo citado, la métrica sube. El propio paper lo declara en §3.2 (“lo citado basta para decidir, no para decidir bien”), pero el abstract y el veredicto de H5 lo citan como evidencia de auditoría. La auditoría real sería: reinyectar lo citado y medir *accuracy frente a la etiqueta*, no *acuerdo con la decisión previa*. Ese número se reporta solo en §4.2 (0,553 y 0,488 frente a 0,639 y 0,522 de la decisión publicada), y muestra que la rama citada tampoco acierta. En otras palabras, lo citado reproduce la decisión porque el sesgo del modelo está en la citación, no porque la citación contenga la respuesta correcta.
```

### Respuesta del asistente

**La objeción es correcta en el fondo.** La tabla mide acuerdo con la decisión
publicada —una medida de consistencia— y no acierto frente a la etiqueta. Si el
modelo decide mal y la rama citada repite esa decisión, el acuerdo sube; eso no
es una auditoría de corrección. El paper ya lo declaraba en §3.2, pero el
resumen y el veredicto de H5 podían leerse como si la suficiencia aportara
evidencia de acierto. La redacción se corrige.

Dos precisiones factibles:

- El **277/286** ya se había retirado del resumen en la reflexión 5; ahora el
  resumen usa **C4 145/151**. La objeción de fondo sigue en pie: 145/151 es
  repetición de una decisión errónea, no corrección.
- El **0,553/0,488 frente a 0,639/0,522** que cita el revisor es del piloto
  *claims-only* (reconstruir la decisión desde las afirmaciones), no de la rama
  citada de suficiencia. La rama citada tiene su propio acierto en el informe:
  **C4 7b 0,388 frente a 0,548** de la decisión completa; **14b 0,826 frente a
  0,824**; **C5 7b 0,370 frente a 0,682**. Es todavía más claro: en el 7b la
  rama citada no corrige y empeora el acierto; en el 14b no lo mejora de forma
  material. El número estaba en `docs/h5_suficiencia.md` §12.8, pero no en el
  cuerpo del paper. Se incorpora.

**Lectura.** La suficiencia no es una auditoría de corrección y no se usa como
evidencia del veredicto. H5 se apoya en la coherencia entre afirmaciones y
decisión; la suficiencia muestra dónde está el sesgo: en la citación y en la
política que la convierte en decisión, no en una lista de afirmaciones que
pudiera corregirse por separado. El veredicto de H5 no cambia.

### Acción realizada

- **Resumen:** se añade que el acuerdo es consistencia, no corrección, con los
  aciertos de C4: **0,388 frente a 0,548** en el 7b y **0,826 frente a 0,824**
  en el 14b; la mención de H5 se reformula como «reproduce la decisión errónea,
  no la corrige».
- **§3.2:** se reporta el acierto de la rama citada en C4 y C5; la tabla 3.16
  pasa a decir en el título y en la nota que mide acuerdo, **no acierto frente
  a la etiqueta**.
- **Veredicto de H5:** «cierra el argumento» pasa a «acota el mecanismo»; se
  añade que la reproducción no es corrección (0,388 frente a 0,548 en el 7b;
  0,826 frente a 0,824 en el 14b).
- **§4.2:** se distingue el piloto *claims-only* de la rama citada y se añade
  el acierto de esta última.
- **Docs:** `h5_suficiencia.md` §12.8 incorpora la tabla de acierto
  completa/citada y la lectura de que el acuerdo no es acierto;
  `conclusiones.md`, `resultados_jerarquia.md`, `experimentos.md` y
  `h5_relevancia.md` incorporan las mismas cifras.
- **Sin cambios:** H1, H5, su veredicto, las cifras de coherencia, el prompt,
  la firma, las condiciones y `config.json`. No hay llamadas nuevas al LLM ni
  cambios de código.
- **Paper:** recompilado; **44 páginas**, 0 *Overfull*/0 *Underfull*, 0
  referencias sin resolver.

---

## Reflexión 8 — UBFC-Phys como «validación externa» sin poder testar H1

### Texto recibido

```text
UBFC-Phys como “validación externa” sin poder testar H1
El abstract afirma: “Una validación externa en UBFC-Phys (108 ventanas, 6+6 sujetos) deja al LLM en 0,625 de balanced frente a 0,938 de la referencia y no recupera la separación supervisada, lo que acota la validez externa de H1”. El cuerpo (§3.1.1, Tabla 3.8) es más honesto: A1 pasa, A2 es descriptivo, A3 falla (ninguna condición degradada conserva la referencia) y B falla (brecha basal −0,313). La consecuencia lógica — explicitada en §2.3.1 — es que UBFC no puede contrastar H1.
Llamar a esto “validación externa del endpoint de estrés de H1” es una sobrerreclamación. UBFC valida que el LLM queda por debajo de la referencia en limpio, pero no testea el exceso de pérdida, porque no hay techo contra el que medir la caída. La dirección es consistente con H1 (el modelo no aprovecha el BVP), pero la magnitud del exceso no se estima. El abstract debería decir “UBFC-Phys no permite testar H1 y se reporta como límite de validez externa”, como hace el cuerpo.
```

### Respuesta del asistente

**La objeción es correcta.** El cuerpo ya era explícito —A1 pasa, A2 es
descriptivo, A3 falla y B falla con una brecha basal de 0,313—, pero el resumen
y algunos rótulos conservaban la fórmula «validación externa del endpoint» sin
la consecuencia: **UBFC-Phys no puede contrastar H1**. En limpio el LLM ya está
por debajo de la referencia (0,625 frente a 0,938), así que no hay techo contra
el que medir el exceso de pérdida; A3 falla porque ninguna condición degradada
conserva la referencia y B falla porque la brecha basal es negativa. La
dirección del fallo —el modelo no aprovecha el BVP— sí es consistente con H1,
pero la magnitud no se estima.

El brazo se mantiene porque aporta dos cosas acotadas: una evaluación externa
de la **dirección** del fallo y un **límite de validez externa**. No es una
confirmación de H1 ni una réplica completa.

### Acción realizada

- **Resumen:** la frase de UBFC-Phys pasa a «UBFC-Phys no permite testar H1: se
  reporta como límite de validez externa»; se mantienen 0,625 frente a 0,938 y
  se añade que la dirección es consistente pero la magnitud del exceso no se
  estima.
- **§2.1.3:** el título pasa a «brazo externo del mismo endpoint (límite de
  H1)» y el cierre a «evaluación externa de la dirección del fallo, no un test
  de H1».
- **§3.1.1:** el título pasa a «Evaluación externa en UBFC-Phys (límite de H1)»
  y la tabla 3.7 de UBFC declara en el título «evaluación externa del endpoint
  de estrés; no test de H1». La tabla 3.8 de cribado ya marcaba A3 y B como
  fallos.
- **§4.1:** la conclusión dice «El brazo externo de UBFC-Phys acota el alcance
  y no testa H1».
- **Docs:** `piloto_ubfc.md` cambia el título y la naturaleza a evaluación
  externa de dirección; `analisisDatasets.md` distingue la evaluación externa
  del test de H1. `cribado_referencia.md` ya lo declaraba.
- **Sin cambios:** H1, sus cifras, el prompt, la firma, las condiciones y
  `config.json`. No hay llamadas nuevas al LLM ni cambios de código.
- **Paper:** recompilado; **44 páginas**, 0 *Overfull*/0 *Underfull*, 0
  referencias sin resolver.

---

## Reflexión 9 — DREAMT, UBFC-Phys y PhysioNet: tres corpus externos, ningún test de H1

### Texto recibido

```text
DREAMT y PhysioNet: tres corpus externos, tres fallos
DREAMT (Tabla 3.5) muestra los tres modelos por debajo de la referencia ya en limpio (balanced 0,298–0,356 frente a 0,362 de la referencia, azar 0,250). PhysioNet/CinC 2017 (§3.2, fuera de WESAD) deja al modelo al azar (balanced 0,250). UBFC-Phys no testa H1. Tres corpus externos, tres fallos de replicación. El paper trata cada uno como un caso aparte con su propia explicación (tarea difícil, etiqueta confundida con tiempo, brecha basal), pero no discute si la convergencia de tres fallos amenaza la generalidad del fenómeno que H1 captura en WESAD.
Una interpretación alternativa — que el exceso de pérdida es específico de WESAD, de la tarea estrés / no-estrés, y de la configuración particular del prompt — no se considera. Sin esa discusión, la validez externa de H1 se queda en un único corpus de 12 sujetos, lo cual es estrecho para una reclamación ACL.
```

### Respuesta del asistente

**La preocupación es correcta, con una precisión importante.** Los tres corpus
externos no replican H1, pero **tampoco son tres réplicas fallidas del mismo
estimando**: DREAMT es otra tarea (estadio de sueño) y ya parte por debajo de la
referencia; UBFC-Phys comparte la tarea de estrés, pero A3 y B fallan y no hay
techo contra el que medir la caída; PhysioNet/CinC 2017 es un control de H5, no
de H1, y el modelo está al azar. Lo que hay es **ausencia de replicación
externa**, no una réplica negativa del mismo experimento. Aun así, la
consecuencia que señala el revisor se mantiene: la estimación de H1 es de
**WESAD, 12 sujetos**, con una tarea y un *prompt* concretos, y la
generalidad a otras tareas, corpus o configuraciones no está establecida.

La interpretación alternativa —que el exceso sea específico de WESAD, de la
tarea estrés/no-estrés o de esta configuración de *prompt*— **no puede
descartarse con estos datos**. El paper debe decirlo así, no como una suma de
explicaciones caso a caso. La contribución es un mecanismo medido en un corpus,
no una ley general de los LLM.

### Acción realizada

- **§4.1:** nuevo párrafo «La generalidad externa queda abierta» que reúne los
  tres corpus, distingue ausencia de replicación de réplica fallida y declara
  que H1 se estima en WESAD con 12 sujetos. Incluye la interpretación
  alternativa y qué haría falta para cerrarla: misma tarea, referencia que
  sobreviva a la degradación y el mismo presupuesto de *prompt*.
- **Resumen:** se añade que la estimación es de WESAD y que ningún corpus
  externo replica el exceso, de modo que la generalidad de H1 queda abierta.
- **§4.2:** el límite de H5 explicita que el control de PhysioNet no replica H5
  —modelo al azar (0,250) y veracidad que no ordena el acierto (AUROC 0,475)—.
- **Docs:** `conclusiones.md` §9 incorpora la amenaza a la validez externa de
  H1 con las cifras de DREAMT, UBFC-Phys y PhysioNet.
- **Sin cambios:** H1, sus cifras, el prompt, la firma, las condiciones y
  `config.json`. No hay llamadas nuevas al LLM ni cambios de código.
- **Paper:** recompilado; **45 páginas**, 0 *Overfull*/0 *Underfull*, 0
  referencias sin resolver.

---

## Reflexión 10 — Una sola familia (Qwen 2.5) sostiene H1

### Texto recibido

```text
Un único familia de modelos (Qwen) sostiene H1
Los dos modelos primarios son qwen2.5:7b y qwen2.5:14b. El control de familia llama3.1:8b queda por debajo de la referencia desde limpio (0,875 vs 0,894), y su exceso bajo degradación se reporta (0,505 y 0,567), pero su punto de partida bajo impide separar el efecto de degradación del efecto de capacidad inicial. El paper declareta que H1 “se sostiene en los qwen y se matiza con el control”, pero para un revisor ACL esto significa que la evidencia de H1 descansa en dos modelos de la misma familia (Qwen 2.5). Generalizar a “los LLM” — como hace el abstract — requiere al menos un tercer modelo de familia distinta que sí discrimine en limpio al nivel de la referencia.
Revisor.  Acción obligatoria. (i) Reformular el abstract y §3.1.1 sin llamar “validación externa” a UBFC; declarar DREAMT y PhysioNet como tres límites convergentes, no como casos aislados. (ii) Añadir al menos un modelo de familia distinta (p. ej. Llama 3 70B, Mistral Large, Gemma 2 27B) que en limpio alcance paridad con la referencia, antes de generalizar a “los LLM”.
```

### Respuesta del asistente

**La objeción es correcta en lo esencial: con dos modelos Qwen 2.5 no se puede
afirmar una propiedad de «los LLM».** El control `llama3.1:8b` no resuelve el
problema porque ya parte 1,9 puntos por debajo de la referencia en limpio; su
exceso de 0,505/0,567 mezcla degradación con capacidad inicial y no es un test
limpio de H1. La formulación correcta es la que ya usaba el veredicto
—«apoyada en los dos modelos qwen»—, pero el abstract y la lectura de §3.1.1
podían leerse como una generalización. Se corrigen para decir explícitamente
que H1 es una propiedad de **Qwen 2.5 en WESAD**, no de los LLM en general.

**(i) Hecho.** El abstract ya no llama «validación externa» a UBFC: dice que no
testa H1 y que se reporta como límite de alcance. §3.1.1 cambia el título a
«Comprobación externa de dirección», la tabla a «no test de H1» y el texto a
«no es una validación externa». DREAMT, UBFC-Phys y PhysioNet se presentan como
**tres límites convergentes**, no como casos aislados, tanto en el abstract como
en §3.1.1 y en la conclusión de H1.

**(ii) No ejecutado, y no se puede simular.** Añadir un modelo de familia
distinta con paridad puntual en limpio es un **experimento nuevo**, no una corrección de
redacción. En esta máquina solo hay modelos de hasta 8B (`llama3.1:8b`,
`qwen3:8b`, `medgemma:4b`) y no hay acceso al servidor; `gemma2:27b` no cabe en
la GPU local de 8 GB. No he inventado una fila ni he reutilizado el piloto de
`medgemma:27b` (0,661 en limpio, por debajo de la tasa mayoritaria). He dejado
el protocolo preregistrado en `docs/modelos.md` §7.5, con `gemma2:27b` como
candidato, criterio de paridad y comandos de servidor. Hasta que se ejecute, el
paper no generaliza y declara el límite.

### Acción realizada

- **Abstract:** «dos modelos Qwen 2.5»; la evidencia se limita a esa familia y
  H1 no se generaliza a los LLM; UBFC no es validación externa; los tres corpus
  externos son límites convergentes.
- **§3.1.1:** el control de familia pasa a «no alcanza paridad»; se explica que
  su exceso no separa degradación de capacidad inicial; se añade «Alcance de
  familia» y un párrafo de «Tres límites convergentes». El título y la tabla de
  UBFC dejan de llamarla evaluación/validación externa.
- **§4.1:** veredicto «Apoyada en los dos modelos Qwen 2.5»; H1 se sostiene en
  Qwen 2.5 y no se extiende a otra familia; UBFC se reporta como límite de
  alcance; el párrafo de los corpus externos se titula «Tres límites
  convergentes, no tres réplicas».
- **Docs:** `conclusiones.md` §9 añade la amenaza «Una sola familia sostiene
  H1»; `modelos.md` §7.5 preregistra `gemma2:27b`; `README.md` enlaza el estado
  pendiente.
- **Sin cambios:** H1, sus cifras, el prompt, la firma, las condiciones y
  `config.json`. Sin llamadas nuevas al LLM.
- **Corrección (2026-12-13):** el 14b primario es `qwen3:14b`, no
  `qwen2.5:14b`. El argumento de familia se mantiene —dos modelos Qwen, uno de
  cada generación—, pero la formulación correcta es «Qwen 2.5 7b y Qwen 3 14b»,
  no «dos Qwen 2.5». Se corrige el abstract, la conclusión, §4.1 y la
  metodología del paper, y las conclusiones vigentes de `conclusiones.md` y
  `modelos.md` §7.5.
- **Paper:** recompilado; **46 páginas** tras integrar `meta`, 0
  *Overfull*/0 *Underfull*, 0 referencias sin resolver.
- **Corrección (2026-12-13, encuadre de PhysioNet):** PhysioNet no es un tercer
  límite de H1; es el control externo del instrumento de H5. Se separa de
  DREAMT/UBFC en el abstract, §3.1 y §4.1 («Dos límites de H1 y un control
  externo del instrumento») y se explicita su aporte: 0/103 abstenciones en
  `noisy` y veracidad local que no ordena el acierto (0,572 en aciertos frente
  a 0,602 en fallos; AUROC 0,475). «El modelo describe los números» significa
  que sus afirmaciones locales son verdaderas contra el valor recibido, pero
  esa corrección local no garantiza la decisión global. Paper **47 páginas**,
  0 *Overfull*/0 *Underfull*, 0 referencias sin resolver.
