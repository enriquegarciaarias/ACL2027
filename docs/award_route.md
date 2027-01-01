# Ruta hacia un paper de nivel premio ACL — `paper/manuscriptV3`

- **Fecha de creación:** 2027-01-01
- **Estado:** planificación por fases. Fase 1 (DREAMT) en curso: 1.2 aprobada y pendiente de servidor; 1.1 pendiente.
- **Base del análisis:** los 23 PDF premiados de `paper/awards/` y el manuscrito `paper/manuscriptV3/`.

---

## 0. Decisiones de trabajo

- Se trabaja **por partes**; cada fase se cierra con compilación, tests si toca
  código y actualización de la memoria (`AGENTS.md`, `SESSION_STATE.md`,
  `docs/evolucion.md`).
- **La traducción al inglés es la última fase.** Hasta entonces el cuerpo, las
  leyendas y la documentación de trabajo se mantienen en castellano para poder
  validar cómodamente el contenido.
- El manuscrito activo es `paper/manuscriptV3/` (`main.pdf` 18 páginas, cuerpo
  ≤8, 0 *Overfull*/0 referencias sin resolver). `paper/` está gitignorado.
- No se toca `config.json`. Los commits y push los hace el usuario desde
  PyCharm.
- Los comandos de servidor se ejecutan con `~/data/launch_lsi.sh --proc
  run_ACL.sh -- ...` y los trabajos largos con `sbatch`; los scripts de Python
  del proyecto no se ejecutan en el nodo de login.

### 0.1 Jerarquía de métricas para las fases nuevas (fijada el 2027-01-01)

La crítica interna del manuscrito es correcta: añadir brazos o repeticiones no
puede convertirse en otra capa de métricas sin jerarquía. Desde esta fecha la
regla es explícita y se aplica a toda la Fase 1 y siguientes:

1. **Lectura principal (cuerpo del manuscrito):** `R` condicionada a canales
   disponibles (máscara primaria) leída siempre con cobertura, acierto sobre
   decididas y pares evaluables; complementada por el contraste emparejado ΔR
   con la misma máscara. `J` (decisiones coherentes sobre el total) es la
   medida de calidad de decisión. `V` (veracidad) y `K` (contradicción entre
   afirmaciones veraces) son descriptivas y no se promueven a resultado
   principal.
2. **Brazos nuevos (`gemma2:27b`, numérico y textual):** son robustez del
   mismo protocolo. El cuerpo solo declara si la dirección cualitativa se
   mantiene (y, si aporta, una cifra resumen); las tablas completas de las 10
   filas × 6 condiciones van al apéndice/suplemento. No se define ninguna
   métrica nueva para justificar un brazo ni se añade una columna por brazo a
   la tabla principal.
3. **Repeticiones frontera (R=3):** miden estabilidad de lo ya reportado
   (acuerdo modal, dispersión de una pasada). Cierran con una nota en el
   suplemento si el acuerdo es alto; si no, añaden una banda de varianza a las
   cifras existentes. No crean hipótesis ni métricas nuevas.
4. **Diagnóstico de movimiento (Fase 1.1):** las variantes sin aceleración o
   emparejadas por movimiento son análisis de sensibilidad con criterio fijado
   antes de medir. El resultado decide si DREAMT se promueve a validación
   externa o queda como exploración secundaria; no se añade una métrica al
   cuerpo.
5. **Presentación:** como máximo una tabla principal nueva por fase; todo
   sensibilidad/robustez va a apéndice o suplemento. Si algo nuevo no responde
   a la pregunta única de V3, no entra.

---

## 1. Qué hacen los papers premiados (resumen del análisis)

Medido sobre los 23 PDF de `paper/awards/`:

| Práctica | Evidencia en los premiados | Lectura para V3 |
|---|---|---|
| Pregunta/tesis única y contraintuitiva | Todos abren con un gap claro y una contribución reconocible; el abstract cuantifica el hallazgo (mediana ≈359 palabras) | **Fortaleza de V3** |
| Contribuciones explícitas y tempranas | 17/23 formulan contribuciones en las primeras páginas; muchas con lista numerada | **Cerca**, pero conviene numerarlas y nombrar el protocolo |
| Figura 1 como gancho visual | 19/23 tienen Figura 1 en las dos primeras páginas (esquema, ejemplo, benchmark o resultado principal) | **Debilidad actual de V3** |
| Evidencia amplia y contrastada | 10/23 benchmark/recurso, 9/23 método/framework, 4/23 teoría/análisis; casi todos con varios corpus/tareas, baselines, ablaciones y análisis de errores | **Debilidad de V3** (WESAD principal + DREAMT exploratorio) |
| Reproducibilidad y artefacto | 16/23 enlazan GitHub/Hugging Face/repositorio anónimo; apéndices extensos con prompts, hiperparámetros y detalles | **Debilidad actual de V3** (disponibilidad diferida) |
| Limitaciones explícitas y enfocadas | Todos discuten limitaciones; normalmente alcance + trabajo futuro en pocos párrafos | V3 las tiene, pero **demasiado extensas y defensivas** |
| Escritura y presentación | Inglés, prosa ágil, notación contenida, tablas/figuras legibles, contribución entendible en la primera página | **Bloqueante por idioma**; mejorable en densidad |

Rasgo diferencial de los trabajos de análisis/empíricos que ganan (p. ej.
*Your Students Don’t Use LLMs Like You Wish They Did*, *Mind the (DH) Gap!*,
*Memory efficiency and resource-rational encoding in sentence processing*):
aportan un **marco/métrica/teoría reutilizable** o una **observación
contraintuitiva muy bien delimitada**, no solo un caso de estudio.

---

## 2. Diagnóstico de `manuscriptV3`

| Dimensión | Estado frente a la práctica premiada | Distancia |
|---|---|---|
| Tesis/pregunta | “La veracidad de las afirmaciones no garantiza que respalden la decisión” es una tesis fuerte y contraintuitiva | **Cerca** |
| Contribución | Tres contribuciones claras; protocolo de auditoría y métricas propias (`R`, `J`, `V`, `K`, cobertura) | **Media-cerca**; falta empaquetarlo como protocolo general con nombre |
| Rigor interno | 6 brazos × condiciones, referencia supervisada, máscara primaria, contraprueba de suficiencia, cero/ausencia, TOST, semillas, PhysioNet | **Cerca** |
| Alcance empírico | WESAD (12 sujetos, 424 ventanas) + DREAMT exploratorio (12 sujetos) | **Lejos** para nivel premio |
| Reproducibilidad | Apéndice muy detallado, pero código/datos “al aceptarse”, sin enlace | **Lejos**, aunque fácil de arreglar |
| Presentación | 1 figura y 1 tabla en el cuerpo; figura en Resultados (parrilla 2×3 densa); sin ejemplo trabajado | **Media-lejos**, arreglable |
| Idioma/estilo | Título y abstract en inglés, **cuerpo en español**; abstract y método densos en notación | **Lejos** (bloqueante) |
| Limitaciones | 10 viñetas, ~87 líneas; repiten cautelas ya dichas en Resultados | **Cerca**, pero sobre-hedging |
| Posicionamiento | Tema fisiológico específico; implicación general para verificación de afirmaciones poco desarrollada | **Media** |

**Conclusión operativa:** V3 está conceptualmente cerca de la mejor práctica y
formalmente a distancia media-lejos. Lo que más lo separa es idioma, artefacto,
ejemplo visual, alcance empírico y posicionamiento. El plan siguiente ataca
primero lo que más puede reforzar la evidencia (DREAMT), después la ilustración
y el artefacto, y deja la traducción para el final.

---

## 3. Plan por fases

| Fase | Qué se hace | Objetivo | Estado |
|---|---|---|---|
| **1** | DREAMT como validación sólida | Resolver confusor de movimiento y completar brazos/celdas | **EN CURSO** (1.2 aprobada; 1.1 pendiente) |
| **2** | Ilustración principal (Figura 1) | Explicar tesis y método de un vistazo + ejemplo real | Pendiente |
| **3** | Artefacto anónimo | Reproducibilidad verificable | Pendiente |
| **4** | Reescritura y posicionamiento (en castellano) | Abstract, contribuciones, related work, limitaciones, notación | Pendiente |
| **5** | Traducción al inglés y pulido ACL | Entrega final | **ÚLTIMA** |
| **6** | Ampliación opcional de evidencia | Si se busca competir por premio con más margen | Opcional |

---

### Fase 1 — DREAMT como validación sólida (PRIORIDAD ACTUAL)

**Objetivo:** que DREAMT deje de ser una “exploración secundaria frágil” y pase
a ser una validación externa defendible. Ahora pesa en contra:

- La compuerta de referencia en `C0` es **0,718** con 14 features sin
  temperatura, apenas 0,018 por encima de 0,70.
- El patrón selecciona **7 features**, de las cuales **3 son de aceleración**
  (`acc_motion_fraction`, `acc_p95_g`, `acc_std_g`), y el endpoint `wake` frente
  a sueño está parcialmente confundido con movimiento.
- La coherencia en `C4_absent_core` y `NC_absent` no es evaluable bajo la
  máscara primaria; además `C1_absent_eda` tiene celdas sin pares en textual
  (7B y 14B: 0 decisiones) y `C1` numérico del 14B solo tiene 1 decisión. En
  `C4` solo Llama textual tiene 23 decisiones y 8 pares, marcados como
  insuficientes.
- El corpus tiene 12 sujetos y 480 ventanas por condición; los 8 brazos
  existentes son 4 modelos × 2 representaciones (`qwen2.5:7b`, `qwen3:14b`,
  `llama3.1:8b`, `medgemma:4b`). El 2027-01-01 el usuario aprobó añadir
  `gemma2:27b` (2 brazos, hasta 10) y ejecutar las repeticiones frontera de
  1.2; la jerarquía de métricas está fijada en §0.1.

#### 1.1 Resolver el confusor de movimiento

Varias análisis **sin llamadas LLM** (solo features/etiquetas y respuestas ya
existentes). Antes de ejecutar se fija por escrito el criterio de lectura para
no decidirlo después de ver los resultados.

1. **Diagnóstico de movimiento (sin LLM).**
   - Distribución de las 5 features de aceleración por clase (`wake`/sueño) y
     condición; solapamiento y AUC univariante de cada feature de aceleración
     para separar `wake` de sueño; coeficientes de un modelo solo-ACC.
   - Correlación entre features de aceleración y las demás; cuánto aporta la
     aceleración a la compuerta de 0,718 frente a las 9 features sin ACC
     (ECG 2 + EDA 7) y frente a las 13 con temperatura sin ACC.
2. **Sensibilidad del protocolo v2 sin aceleración (sin LLM).**
   - Recalcular compuerta LOSO, selección de features (con nulo de
     permutaciones), signos y estabilidad por sujeto con:
     (a) 14 features sin temperatura (actual);
     (b) 9 features sin temperatura ni aceleración;
     (c) 13 features con temperatura sin aceleración (sensibilidad).
   - Reportar qué selecciona cada variante y si la compuerta sigue ≥0,70.
3. **Control de movimiento por estratificación/emparejamiento.**
   - Definir estratos por cuantiles de movimiento (p. ej.
     `acc_motion_fraction`/`acc_std_g`) dentro de cada sujeto y condición.
   - Emparejar ventanas `wake` y sueño con perfil de movimiento comparable
     (caliper explícito) o restringir a un estrato de bajo movimiento; reportar
     `n` retenido, balance de clases y potencia.
   - Recalcular compuerta, patrón, cobertura y coherencia sobre esa muestra.
4. **Criterio de salida (fijado antes de medir).**
   DREAMT podrá promoverse a validación externa solo si, en la variante
   controlada por movimiento que se elija como primaria (sin ACC y/o
   emparejada), se cumple:
   - la compuerta de referencia sigue ≥0,70;
   - el patrón no queda dominado por features de aceleración;
   - la dirección cualitativa de coherencia/retirada bajo degradación se
     mantiene en los brazos textuales (no explicada solo por movimiento).
   Si no se cumple, se reporta con honestidad: DREAMT sigue como exploración
   secundaria y el límite se deja explícito; **no se retocan criterios después
   de ver los datos**.
5. **Entregables:** script de análisis con tests, informe JSON en
   `results/output/DREAMT/PHASE2/scale/`, tabla/lectura en
   `docs/escala_dreamt.md` y actualización de `docs/h5_firma_empirica.md`.

#### 1.2 Completar brazos y celdas

**Decisión del 2027-01-01 (aprobada por el usuario):** se ejecutan los dos
brazos de **Gemma 2 27B** y las **repeticiones frontera**. El diagnóstico de
movimiento (1.1) sigue pendiente y es el paso necesario antes de promover
DREAMT a validación externa; este bloque completa el panel mientras tanto.

- **Brazos `gemma2:27b` (ejecución pendiente en servidor):**
  - 2 brazos × 6 condiciones × 12 sujetos × 40 ventanas = **5.760 llamadas**
    (~6 h), salida en `responses/gemma2_27b/` (corpus base, no repeticiones).
  - Configuración del servidor ya usada en WESAD: `num_ctx=8192`,
    `llm_timeout=600`, `llm_keep_alive=30m`; **no se toca `config.json`** y el
    valor efectivo queda en `run_provenance_gemma2_27b.json`.
  - `scripts/analyze_empirical_dreamt.py` ya declara los dos brazos en
    `ARM_SPECS`; los informes de coherencia y comparación se regenerarán con
    los 10 brazos cuando la copia del servidor esté en local. El cuerpo solo
    usa Gemma 2 como robustez (§0.1); la tabla completa va al suplemento.
- **Repeticiones frontera (ejecución pendiente en servidor):**
  - `R=3` (semillas 42–44) en `qwen2.5:7b` `C2_degenerate_eda` y
    `C3_absent_hrv` numérico (2.880 llamadas ≈ 1 h) y `llama3.1:8b`
    `C1_absent_eda` numérico (1.440 ≈ 34 min). La cuarta celda opcional
    (`llama3.1:8b` `C4_absent_core` textual, 1.440) queda a decisión del
    usuario; con ella el total es 5.760 ≈ 2 h 08.
  - La rep 0 (semilla 42) del job de `qwen2.5:7b` sirve además como contraste
    entre jobs frente al corpus publicado (mismo prompt, motor y semilla).
  - Los resultados se leen como sensibilidad (§0.1): acuerdo modal, dispersión
    de una pasada y veredicto; no modifican el corpus publicado.
- **Celdas del grid de coherencia por condición (inventario pendiente):**
  - Hoy `C4_absent_core` y `NC_absent` no son evaluables en casi todos los
    brazos (0 decisiones; excepción insuficiente en Llama textual `C4`).
  - `C1_absent_eda` en textual de 7B y 14B no tiene pares (0 decisiones); en
    14B numérico hay 1 decisión.
  - Cerrar el inventario con `n`, denominador y motivo explícito en cada celda
    (`no ejecutado` ≠ `no evaluable`). Las celdas estructuralmente no
    evaluables se documentan como límite del diseño (`C4`/`NC`); no se fuerza
    el grid con rediseños de prompt.
- **Opcionales que no bloquean:** referencia LOSO por condición (~30 s) y
  validación humana (200 respuestas, 2 jueces ciegos, κ, ≈3 h 20 por juez; no
  la ejecuta el agente).

#### 1.3 Criterios de cierre de Fase 1

- [ ] Informe de movimiento con compuerta, selección y coherencia bajo
      variantes sin ACC / emparejada / estratificada.
- [ ] Decisión escrita: DREAMT se mantiene como validación externa o se queda
      como exploración secundaria por confusor no resuelto.
- [ ] Inventario completo de las 8 (o 10) × 6 celdas con motivo de cada
      `—`/no evaluable.
- [ ] Brazos/repeticiones decididos y, si se autorizan, ejecutados en servidor
      y analizados.
- [ ] `docs/escala_dreamt.md`, `docs/h5_firma_empirica.md`, informes JSON y
      tests actualizados; `paper/manuscriptV3` §4.3 y Limitaciones reescritos
      según la decisión.
- [ ] `main.pdf` sigue en 18 páginas, 0 *Overfull*/0 referencias sin resolver.

---

### Fase 2 — Ilustración principal (brief para el usuario)

**Idea:** una **Figura 1 temprana** (conceptual + ejemplo real) que muestre en
un golpe de vista la tesis *“afirmaciones verdaderas pueden no respaldar la
decisión”*. Sustituye el papel de gancho visual que hoy no existe; la figura de
trayectorias actual pasa a ser Figura 2. Debe ser vectorial (PDF/SVG) y con
texto editable para poder traducirla al final.

#### Formato

- Doble columna (`figure*`), ancho `\textwidth` (~17,8 cm), alto ≤ 5,5–6 cm.
- Dos paneles: **A (izquierda, ~35–40%)** esquema del problema/protocolo;
  **B (derecha, ~60–65%)** ejemplo real trabajado.
- Fuente mínimo 7–8 pt al tamaño final; sin cajas de texto apretadas.
- Paleta segura para daltonismo (p. ej. Okabe–Ito); el significado no debe
  depender solo del color: usar también iconos/forma/borde (✓/✗, +/−, flechas).
- Términos exactos del manuscrito: *afirmación*, *firma*, *canal disponible*,
  *decisión*, *veracidad $V$*, *coherencia $R$*, *tasa de decisiones coherentes
  $J$*, *cobertura*, *acierto*. No usar «fidelidad» para esta métrica.
- Etiquetas en castellano ahora; dejar los textos en una capa/archivo editable
  para sustituirlos por inglés en la Fase 5.

#### Panel A — esquema del protocolo

Debe contener, de izquierda a derecha:

1. **Entrada:** una ventana fisiológica (ECG/EDA/respiración; indicar qué
   canales están disponibles y cuáles no, atenuando los ausentes).
2. **LLM:** salida en dos ramas:
   - **afirmaciones** sobre la entrada (con su firma/ signo);
   - **decisión** (p. ej. estrés / no estrés).
3. **Tres lecturas separadas** (es la clave conceptual):
   - **Veracidad $V$:** afirmaciones frente a la entrada (comparación
     afirmación↔input);
   - **Coherencia $R$/$J$:** afirmaciones frente a la decisión (apoyo /
     contradicción / neutra, solo afirmaciones con firma en canales
     disponibles);
   - **Corrección y cobertura:** decisión frente a etiqueta/referencia y
     decididas frente al total.
4. **Titular visual:** una llamada que contraste “$V$ alta” con “$R$/$J$
   bajas” y resuma: *describir bien la entrada no garantiza respaldar la
   decisión*.

#### Panel B — ejemplo real trabajado

Elegir **una ventana real** de los datos del proyecto (no inventar cifras) que
cumpla: al menos una afirmación verdadera **contradice** la decisión, con
cobertura alta y al menos 3 afirmaciones con firma en canales disponibles.
Indicar en el pie de figura o en el panel el modelo, representación y condición
(p. ej. `qwen2.5:7b`, textual, `C5`; o el caso que mejor ilustre el fenómeno).

Contenido mínimo:

1. **Cabecera:** modelo, representación, condición, ventana/sujeto (id
   anonimizado).
2. **Entrada resumida:** valores o fragmento textual de los canales
   disponibles; marcar claramente los canales ausentes.
3. **Decisión del LLM:** caja destacada con la etiqueta decidida y, si
   aplica, confianza/abstención.
4. **3–4 tarjetas de afirmaciones** (máximo 4 para legibilidad), cada una con:
   - texto breve de la afirmación;
   - canal y signo (`+`/`−`);
   - veracidad: ✓ verdadera / ✗ falsa;
   - relación con la decisión: respalda / contradice / neutra.
   Debe verse al menos una tarjeta **verdadera + contradice**.
5. **Tira de métricas del brazo/condición** (no confundir con la ventana):
   $V$, $R$, $J$, cobertura, acierto, con los valores reales de la Tabla 1 y
   una etiqueta que diga “brazo × condición”. Si se muestran recuentos de la
   ventana, etiquetarlos aparte como “ejemplo”.
6. **Pie de figura** (propuesta):
   > *Figura 1: Auditoría de coherencia entre afirmaciones y decisión. (A)
   > Esquema de las tres lecturas: veracidad de las afirmaciones respecto a la
   > entrada, coherencia respecto a la decisión y corrección/cobertura. (B)
   > Ejemplo real de una ventana (modelo, representación, condición); las
   > tarjetas indican veracidad y relación con la decisión y la tira inferior
   > resume las métricas del brazo en esa condición. Cifras y ventana
   > disponibles en el artefacto.*

#### Checklist antes de dar la ilustración por buena

- [ ] Se entiende la tesis sin leer el texto.
- [ ] Queda claro que $V$ se mide contra la entrada y $R$/$J$ contra la
      decisión; no se solapan.
- [ ] Se ve al menos un claim verdadero que no respalda la decisión.
- [ ] Las cifras son reales y están etiquetadas por brazo/condición; nada
      inventado.
- [ ] Canales ausentes atenuados; no se usan afirmaciones de canales no
      disponibles para $R$.
- [ ] Legible en blanco y negro y a tamaño de impresión; sin texto <8 pt.
- [ ] Texto en capa editable para la traducción final.
- [ ] Leyenda y referencias internas coherentes con el manuscrito.

**Si solo se puede hacer un panel:** hacer el Panel A con una llamada de
ejemplo mínima (una afirmación verdadera que contradice la decisión) y dejar el
ejemplo desarrollado para el apéndice.

---

### Fase 3 — Artefacto anónimo y reproducibilidad

- Preparar repositorio/ZIP anónimo con: código de análisis, prompts, esquema
  JSON, configuración de decodificación, respuestas derivadas y scripts de
  reproducción de tablas/figuras.
- No redistribuir datos crudos si las licencias de WESAD/DREAMT no lo permiten;
  documentar cómo obtenerlos y los hashes/fingerprints.
- README con comandos mínimos y estructura; tests existentes; sin datos
  personales ni nombres.
- Cambiar la declaración de disponibilidad de “al aceptarse” a un enlace
  anónimo verificable durante la revisión (o justificar claramente lo que no se
  pueda publicar).
- Verificar que las tablas del apéndice/suplemento se regeneran desde el
  artefacto.

### Fase 4 — Reescritura y posicionamiento (en castellano)

- **Abstract:** conservar la tesis y reducir densidad; 2–3 cifras principales,
  menos notación, una frase explícita de “qué proponemos” y una de implicación.
- **Introducción:** contribuciones numeradas explícitas; nombrar el protocolo
  de auditoría como marco reutilizable; añadir el ejemplo conceptual de la
  Figura 1.
- **Related work:** ampliar y ordenar verificación de afirmaciones, fidelidad,
  abstención/calibración e implicaciones generales fuera de fisiología.
- **Método/Resultados:** jerarquía de métricas clara (`R` principal leída con
  cobertura/acierto; `J` tasa de decisiones coherentes; `V` y `K` como
  descriptores); reducir notación en el cuerpo; mover detalles secundarios al
  apéndice.
- **Limitaciones:** agrupar en 4 bloques (alcance del corpus, validez del
  patrón/métrica, diseño y robustez, trabajo futuro); eliminar repeticiones y
  tono excesivamente defensivo; mantener honestidad.
- **DREAMT:** redactar según el resultado de la Fase 1 (validación externa o
  exploración secundaria declarada).
- Cuidar el presupuesto de páginas: cuerpo ≤8, `main` 18, 0 *Overfull*.

### Fase 5 — Traducción al inglés y pulido final (ÚLTIMA)

- Traducir secciones, apéndice, suplemento y textos de figuras/leyendas;
  glosario coherente (`V`, `K`, `R`, `J`, cobertura, máscara primaria,
  condiciones).
- Revisar estilo ACL, concisión, tiempos verbales y consistencia terminológica.
- Recompilar `main.tex`, `suplement/suplement.tex` y `mainSimple.tex`;
  comprobar páginas, 0 *Overfull*/0 referencias sin resolver y warnings.
- Comprobar que no queda castellano oculto en PDF, anexos ni figuras.

### Fase 6 — Ampliación opcional de evidencia (solo si se busca premio)

- Validación externa más allá de DREAMT (otro corpus/tarea no fisiológica).
- Validación humana de “respaldo” de afirmaciones.
- Más modelos/semillas o conversión del protocolo en recurso/benchmark citable.
- No iniciar antes de cerrar Fases 1–5 salvo decisión explícita.

---

## 4. Registro de seguimiento

| Fecha | Fase | Estado | Nota |
|---|---|---|---|
| 2027-01-01 | Análisis de premiados | Hecho | 23 PDF de `paper/awards/`; diagnóstico y ruta en este documento |
| 2027-01-01 | Jerarquía de métricas | Hecho | Regla fijada en §0.1: `R`/`J` principales; Gemma y repeticiones solo robustez en apéndice/suplemento |
| 2027-01-01 | Fase 1.2: brazos y repeticiones | **Aprobado; pendiente de servidor** | Gemma 2 27B (2 brazos, 5.760 llamadas) + R=3 en 3 celdas frontera (4.320; cuarta opcional 1.440); `ARM_SPECS` con los 10 brazos |
| 2027-01-01 | Fase 1.1: movimiento | Pendiente | Diagnóstico sin LLM y decisión de validación externa; no bloquea las llamadas de 1.2 |
| | Fase 2: Ilustración | Pendiente | Brief detallado arriba |
| | Fase 3: Artefacto | Pendiente | |
| | Fase 4: Reescritura (ES) | Pendiente | |
| | Fase 5: Traducción (EN) | Pendiente | **Última** |
| | Fase 6: Ampliación | Opcional | |

### Decisiones de Fase 1 (2027-01-01)

1. **Gemma 2 27B** aprobado: 2 brazos, 5.760 llamadas (~6 h), con la
   configuración de servidor de WESAD (`num_ctx=8192`) y sin tocar
   `config.json`.
2. **Repeticiones frontera** aprobadas: `qwen2.5:7b` `C2` y `C3` numérico
   (2.880 llamadas) y `llama3.1:8b` `C1` numérico (1.440); cuarta celda
   opcional `llama3.1:8b` `C4` textual (1.440).
3. **Orden:** lanzar primero las repeticiones frontera (≈1 h 34) y en paralelo
   o a continuación Gemma 2 27B; al copiar los resultados del servidor,
   regenerar informes DREAMT con los 10 brazos y los análisis de repeticiones
   por celda.
4. **Diagnóstico de movimiento (1.1):** mantenerlo como bloque sin LLM
   siguiente; sus resultados deciden la promoción de DREAMT.
5. **Métricas:** regla de §0.1 (sin métricas nuevas ni tablas extra en el
   cuerpo).
