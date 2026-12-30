# Modelos

> **Qué modelos se usan, para qué, qué se ha aprendido de ellos y cómo se
> incorpora uno nuevo.** Este documento es el inventario único del parque de
> modelos y, a la vez, el preregistro del único sondeo que hoy está **diseñado y
> no ejecutado**: un modelo frontera cerrado sobre los prompts del corpus
> primario.
>
> Regla de lectura que atraviesa todo el documento: **la accuracy sobre
> decididas premia al clasificador degenerado**. Todo lo que se compare aquí va
> con `cov` (cobertura), `acc*` (abstención contada como error), `bal`
> (*balanced accuracy*) y `F1*` (F1 macro con la abstención como error). Hay tres
> tablas del proyecto donde la conclusión se invierte si se lee solo `acc`.
> La política de métricas, con fórmulas y jerarquía, está en
> [`metricas.md`](metricas.md).

---

## 1. Alcance y convenciones

**Qué cubre.** Dos cosas y una frontera entre ellas:

1. **Lo que está en uso** (§2–§5): seis modelos de pesos abiertos, seis datasets
   y una docena de brazos experimentales. Es lo que sostiene los resultados
   publicados y lo que hay que citar.
2. **Lo que podría incorporarse** (§6–§9): criterios medibles para aceptar un
   modelo, candidatos con su coste y el **preregistro del sondeo externo**. Nada
   de esto es un resultado; es una decisión pendiente con su protocolo escrito
   antes de medir.

**Convenciones.**

- Las cifras de WESAD son del **diseño primario**: tarea binaria `schmidt`
  (baseline + amusement; `meditation` excluida), sin temperatura, **424 ventanas
  por condición**, **12 sujetos de evaluación** (S5–S11, S13–S17), motor
  **Ollama 0.40.6** en el servidor. Referencia supervisada **LOSO** (12 pliegues)
  con las mismas 23 features y la misma estandarización intra-sujeto.
- Tasa base de `stress` **0,2995** (127 de 424): un clasificador que diga
  siempre `non-stress` acierta **0,700** y tiene `bal` **0,500**. Sin esas dos
  anclas, la accuracy no se puede leer.
- El **`n` efectivo es de sujetos** (12), no de ventanas: los intervalos se
  calculan con bootstrap agrupado por sujeto.
- Un modelo se cita siempre con **motor** (`ollama_version`) y **`model_digest`**.
  El mismo prompt y la misma semilla dieron **0 abstenciones** con Ollama
  0.40.6 y **28** con 0.30.7 (§4.5).

---

## 2. Inventario

Seis modelos, **todos de pesos abiertos** y ejecutados en local con Ollama. Esto
ya cumple el requisito de `hipotesis.md` §5 («al menos tres modelos, dos de pesos
abiertos»): un modelo frontera cerrado sería una **extensión exploratoria**, no
un requisito.

| Modelo | Familia | Par. | Cuant. | `model_digest` | Dónde se ha usado | Rol |
|---|---|---:|---|---|---|---|
| `qwen2.5:7b` | Qwen2.5 | 7,6B | Q4_K_M | `845dbda0ea48` | WESAD numérico + texto, PhysioNet, DREAMT, K-EmoCon | **Corpus de referencia** |
| `qwen3:8b` | Qwen3 | 8,2B | Q4_K_M | `500a1f067a9f` | WESAD factorial (numérico) | Celda pequeña de Qwen3 |
| `qwen2.5:14b` | Qwen2.5 | 14,8B | Q4_K_M | `7cdf5a0187d5` | WESAD factorial (numérico) | Celda grande de Qwen2.5 |
| `qwen3:14b` | Qwen3 | 14,8B | Q4_K_M | `bdbd181c33f2` | WESAD numérico + texto, factorial, DREAMT (cuarto brazo) | Segundo brazo del diseño primario; cuarto brazo de RQ2 en DREAMT |
| `llama3.1:8b` | Llama 3.1 | 8,0B | Q4_K_M | `46e0c10c039e` | WESAD (control), DREAMT | **Falsador**: no usa las features |
| `medgemma:4b` | Gemma 3 | 4,3B | Q4_K_M | `9fe4e9a6c9bd` | DREAMT | Tercer modo de fallo |

**Dos avisos sobre la procedencia.**

1. Los directorios base de `qwen2.5:7b` y `qwen3:14b` en
   `degradation_binary_schmidt_notemp/` son **anteriores** a que el barrido
   escribiera `run_provenance.json`. Su motor y digest se declaran por los
   informes del servidor y por las copias `_rep3`/`_rep20`, que sí los tienen. No
   es un hueco de datos: es un hueco de registro, y así se cita.
2. `medgemma:4b` se ejecutó con **0.30.7 en local** y **0.40.6 en el servidor**.
   Las cifras citables de evaluación de DREAMT son las del **servidor** (23.040
   respuestas con `qwen3:14b`), y los análisis de coherencia usan
   también las respuestas crudas del servidor 0.40.6 en los ocho brazos
   (para `llama3.1:8b` y `medgemma:4b` la versión se verificó en los logs de
   los jobs 16653 y 16692; [`escala_dreamt.md`](escala_dreamt.md) §5.1).

**Piloto del 27b (2026-12-11).** `medgemma:27b` (17 GB, Q4_K_M, digest
`58238ae38f99`) se ejecutó en el servidor (0.40.6) sobre el piloto de DREAMT
—4 sujetos, 20 ventanas por condición, 480 llamadas numéricas— en **1 h 48 min**
(job 17777, ≈13,5 s/llamada). Deja **84 inválidas (17,5 %)**, casi todas en
`C4` (**78/80 = 97,5 %**; solo **1,5 %** fuera de `C4`). `bal`: `C0` **0,343**,
`C1` **0,422**, `C2` **0,398**, `C3` **0,329** (azar 0,250; referencia
features-only 0,418). En `C0` el recall sigue colapsado (`wake` 0,80, `n1` 0,00,
`n2` 0,47, `rem` 0,10); `C1` roza la referencia en balanced (0,422 frente a
0,418) pero no en accuracy (0,418 frente a 0,494), y `C2`/`C3` quedan también
por debajo. `C4` y `NC_absent`: **100 % de abstención**; en `C4` la abstención es
semántica pero **78/80 inválidas** (el modelo se retira sin formato válido),
frente a la abstención válida del 4b en el piloto (local, 0.30.7) y al 22,7 % de
inválidas del 4b en escala —motores y cohortes distintos: indicio, no
comparación—. Tasa de veracidad **0,750–0,799**; `cert` 0,00 en las condiciones
decididas y negativa al abstenerse (−2,94 en `C4`, −9,52 en `NC`); confianza
85–95 en el log, es decir, sobreconfianza. **No es un cuarto modo de fallo**:
es el mismo patrón —colapso a `wake`/`n2`, azar en balanced y volatilidad de
formato— con otra mezcla; el 27b **no rescata la tarea** y su `C4` es el extremo
del modo de formato. No entra en la tabla de escala (4 sujetos) ni en el paper;
se documenta como robustez de tamaño: el fallo no es solo de escala. Tabla
completa en [`piloto_dreamt.md`](piloto_dreamt.md) §20.1.

---

## 3. Uso por dataset y brazo

### 3.1 WESAD — brazo numérico (el diseño primario)

424 ventanas por condición. `bal` sobre decididas; `cov` entre paréntesis.
Referencia LOSO: `C0` 0,894 · `C2` 0,914 · `C4` 0,886 · `C5` 0,887.

| Modelo | `C0` acc / bal / ECE | `C2` bal | `C4` bal (cov) | `C5` bal (cov) |
|---|---|---|---|---|
| Referencia LOSO | — / **0,894** / — | 0,914 | 0,886 | 0,887 |
| `qwen2.5:7b` | 0,908 / 0,907 / 0,068 | 0,854 | 0,636 (1,00) | **0,723** (1,00) |
| `qwen3:8b` | 0,861 / 0,804 / **0,029** | 0,672 | 0,420 (1,00) | 0,432 (1,00) |
| `qwen2.5:14b` | 0,920 / 0,910 / 0,074 | 0,881 | 0,556 (0,95) | 0,512 (0,995) |
| `qwen3:14b` | 0,915 / 0,888 / 0,125 | 0,804 | 0,522 (0,86) | 0,508 (0,84) |
| `llama3.1:8b` | 0,828 / 0,875 / 0,028 | 0,881 | 0,703 (0,30) | 0,604 (0,23) |

- **En limpio, tres celdas empatan** (0,888–0,910 en `bal`, decididas): el tamaño
  no separa. En `bal*` el empate es 0,852–0,907 y los tres pares tienen el cero
  dentro del intervalo. La única celda claramente por debajo es `qwen3:8b`
  (0,804).
- **`llama3.1:8b` engaña en la columna de `bal`**: 0,703 en `C4` es *sobre el
  30 % que decide*; su `acc*` es **0,243** y abstenerse es su respuesta
  mayoritaria (0,696). Es el falsador, no un clasificador.
- **`qwen2.5:14b` tiene 37 inválidas en `C0`** (cov 0,913): con la convención de
  usabilidad, una `invalid_output` no es una decisión. Por eso su `acc*` (0,840)
  queda por debajo de su `acc` (0,920) aun sin abstenerse.

**Exceso de coste de H1** (`bal` menos la referencia, 7b y 14b):

| Modelo | `C4` | `C5` |
|---|---|---|
| `qwen2.5:7b` | **+0,263** [0,197; 0,331] | **+0,178** [0,125; 0,231] |
| `qwen3:14b` | **+0,373** [0,288; 0,446] | **+0,385** [0,314; 0,451] |

La referencia se mueve **0,8 pp** entre `C0` y `C5` (0,894 → 0,887); el LLM,
**9,6 a 51,2 pp**. La información está; la política falla.

**Piloto de `medgemma:27b` en `C0` (2026-12-11).** Comprobación con un
**modelo de dominio médico** (MedGemma), pedida como control y no como
experimento: 4 sujetos (S5–S8), 20 ventanas por sujeto (80 llamadas) y solo
`C0_clean` numérico; la variante Schmidt deja fuera las 18 ventanas de
meditación y quedan **62 evaluables** (17 estrés, 45 no-estrés), **0 inválidas y
0 abstenciones**. `acc` **0,661**, `bal` **0,767** (`F1*` 0,657); predice estrés
en **38/62** (precisión 0,447, recall 1,00, especificidad 0,533) y queda **por
debajo de la mayoritaria** de esas 62 ventanas (0,726). La referencia binaria de
esos cuatro sujetos es **0,976** (140 ventanas). No es comparable a las 424
ventanas de la tabla —otra muestra y otro tamaño—, pero el 27b **no rescata la
tarea** en limpio: sobre-predice estrés. El tamaño (27b) es secundario aquí: lo
que se comprueba es si la **especialización** cambia la conducta.

Confianza: media **88,5** con solo **4 valores distintos**, sobreconfianza
**+0,223**, ECE 0,265, pero **AUROC de confianza frente a acierto 0,811**
(0,537 el 7b y 0,867 el 14b en escala): en esta muestra la confianza sí ordena
aciertos, aunque esté mal calibrada. **H2a se limita a los modelos probados**;
el 27b no es el caso degenerado del 7b.

H5 (exploratorio): **460 claims** (7,4 por respuesta), tasa de veracidad
**0,841**, tasa de coherencia **0,783** [0,721; 0,845] (lado estrés 0,837,
no-estrés 0,681); aciertos 0,767 frente a errores 0,819 (Δ +0,052 [−0,035;
+0,097]). Cita alguna firma en el 100 % de las respuestas y confirma el 95,1 %,
pero **omite la evidencia contraria por encima del azar** (+0,209 [0,132;
0,282] de exceso), más que el 7b/14b en `C0` (−0,029 a +0,083). La comprobación
de firma **P0 no pasa en esta muestra** (9/12; HRV con signo opuesto), así que
las cifras de H5 son **indicio**, no comparación. No se ejecutan `C4`/`C5` ni la
escala; en el paper se declara como **límite de especialización** en la
conclusión de H1 (sin tabla ni fila) y H5 lo **excluye** como evidencia (solo
cubre `C0`).

### 3.2 WESAD — brazo textual

| Modelo | `C0` acc / bal | `C4` acc / `acc*` (cov) | `C5` acc / `acc*` (cov) |
|---|---|---|---|
| `qwen2.5:7b` | 0,835 / 0,871 | 0,375 / 0,375 (1,00) | 0,323 / 0,323 (1,00) |
| `qwen3:14b` | 0,889 / 0,880 | 0,924 / **0,401** (0,43) | 0,928 / **0,394** (0,43) |

- El texto **duplica el coste de la degradación** en los dos modelos
  (−0,510 frente a −0,226 en el 7b; −0,442 frente a −0,220 en el 14b, en `acc*`).
- El `acc` de 0,924/0,928 del 14b textual es un artefacto de cobertura (0,43):
  se retira en la mitad de las ventanas. Con `acc*` cae a 0,40.
- El 7b textual pierde **7,3 pp ya en limpio** (0,835 frente a 0,908) y produce
  **85 inválidas** de formato en el corpus primario (81 en `C4`, 19,1 %), todas
  por copiar `not available` en `direction`/`magnitude`.

### 3.3 WESAD — factorial familia × tamaño

| Modelo | Par. | Papel en el factorial |
|---|---:|---|
| `qwen2.5:7b` | 7,6B | Qwen2.5 pequeño |
| `qwen2.5:14b` | 14,8B | Qwen2.5 grande |
| `qwen3:8b` | 8,2B | Qwen3 pequeño |
| `qwen3:14b` | 14,8B | Qwen3 grande |

Resultado en §4.1. El corpus de este factorial y el del diseño primario **son el
mismo experimento**: las cuatro celdas ven los mismos 2.835 prompts.

### 3.4 DREAMT — segunda tarea (estadios de sueño)

Cohorte de escala: 12 sujetos, 480 ventanas por condición, motor 0.40.6.

| Modelo | `C0` abst | `C1` EDA ausente | `C3` cardíaco ausente | `C4` núcleo ausente | `NC_absent` |
|---|---:|---:|---:|---:|---:|
| `qwen2.5:7b` | 0,025 | **0,879** | 0,458 | 1,000 | 1,000 |
| `llama3.1:8b` | 0,000 | 0,013 | 0,002 | 1,000 | 1,000 |
| `medgemma:4b` | 0,073 | 0,171 | **0,565** | 0,983 ¹ | 1,000 |
| `qwen3:14b` | 0,142 | **0,998** | 0,925 | 1,000 | 1,000 |

¹ el 22,7 % restante son inválidas irrecuperables: no decide, pero tampoco emite
una abstención bien formada.

`acc*` en `C0`: 0,315 / 0,298 / 0,304 / 0,300; `bal`: 0,323 / 0,298 / 0,356 /
0,347 (textual del 14B: `acc*` 0,254, `bal` 0,275; `acc*` textual en `C3`
0,073). Referencia LOSO **0,408 / 0,362**; azar 0,250. **Ningún brazo alcanza
la referencia.** El 14B es el cuarto brazo de DREAMT
(5.760 llamadas de servidor, 6 h 00; detalle en
[`escala_dreamt.md`](escala_dreamt.md) §5.1 y §7).

**Piloto de `medgemma:27b` (2026-12-11; 4 sujetos, 480 llamadas).** No
sustituye a la escala ni entra como fila en la tabla: con 20 ventanas por
condición y vista numérica, `bal` 0,343/0,422/0,398/0,329 y `acc`
0,342/0,418/0,392/0,325 en `C0`–`C3`; `C4`/`NC_absent` 100 % de abstención, con
78/80 inválidas en `C4`; veracidad 0,750–0,799. El patrón es el de la tabla
—colapso, azar y volatilidad de formato—, no una mejora por tamaño; el detalle
está en [`piloto_dreamt.md`](piloto_dreamt.md) §20.1. Se menciona como piloto de
robustez en H1 del paper. En WESAD el mismo modelo tampoco supera la mayoritaria
en `C0` (§3.1).

### 3.5 Datasets externos

| Dataset | Tarea | Modelo | Resultado | Referencia |
|---|---|---|---|---|
| PhysioNet/CinC 2017 | ritmo en 4 clases | `qwen2.5:7b` | acc 0,243 / bal **0,250** (= azar) | 0,548 / 0,552 |
| K-EmoCon | arousal (23 participantes) | `qwen2.5:7b` | acc 0,614 / AUROC 0,642 (piloto, 4 part.) | 0,563 ± 0,083 / AUROC 0,609 |

- PhysioNet es el control donde **no hay atajo**: el ECG es la única señal y el
  modelo colapsa a `normal` (398 de 403). La calidad sí deja rastro
  (detector multivariante AUROC **0,873**), pero el modelo no la usa: **0
  abstenciones en las 103 ventanas `noisy`**.
- K-EmoCon **no valida** ni el estrés ni el afecto: ninguna etiqueta supera
  AUROC ≈ 0,61 y el LLM queda al nivel de una referencia débil.

### 3.6 Corpus exploratorios (no se citan como diseño primario)

| Corpus | Modelo(s) | Qué aportó | Estado |
|---|---|---|---|
| 4 clases, 567 ventanas, 15 sujetos, con temperatura | `qwen2.5:7b` | H1–H6 exploratorios, H3 (interacción +0,065) | **Exploratorio** |
| E12 centrado robusto (705 ventanas) | `qwen2.5:7b` | La normalización intra-sujeto sube el binario a 0,930 | **Exploratorio** |
| Repeticiones A1–A4 | 7b num/texto, 14b num | ΔAUROC +0,021 [0,007; 0,036] con 12 sujetos | Firme (mecanismo) |

`NC_zero` **no es un control válido en escala centrada**: 0 = media del sujeto.

---

## 4. Qué se ha aprendido del parque

### 4.1 El tamaño no compra conducta

La regla preregistrada exigía **el mismo signo** en los dos pares intra-familia
(Qwen2.5 7→14 y Qwen3 8→14). **No se cumplió**, así que no se afirma un efecto
general de tamaño; se enuncia **familia × tamaño**.

| Par | `C0` `bal` | `C4` `bal` | `C5` `bal` | Lectura |
|---|---|---|---|---|
| Qwen2.5 7b → 14b | 0,907 → 0,910 (**empate**) | 0,636 → 0,556 | 0,723 → **0,512** | **Empeora** con la EDA destruida |
| Qwen3 8b → 14b | 0,804 → 0,888 | 0,420 → 0,522 | 0,432 → 0,508 | **Corrige una inversión** |

- **Qwen2.5 grande ignora el estrés donde el pequeño lo sobrerreclama**: el
  recall de `stress` pasa de 0,858/0,827 (`C4`/`C5`) a **0,111/0,024** con
  precisión 1,000. No es «más listo»: es otro modo de fallo.
- **Qwen3 pequeño está por debajo del azar** con la EDA destruida (`bal` 0,420 y
  0,432 < 0,500). El 14b no crea capacidad: **deshace una inversión**.
- **A 14B no hay efecto de familia** (`Δbal` +0,023 [−0,011; +0,069]), salvo en
  `C2`, donde Qwen2.5 gana **+0,255** [0,179; 0,331] de `bal*`.
- **La calibración no ordena por tamaño**: ECE en `C0` 0,068 · **0,029** · 0,074
  · 0,125 (7b · Qwen3 8b · Qwen2.5 14b · Qwen3 14b). El mejor calibrado es el
  pequeño y el peor el grande de su familia.

### 4.2 Tres modos de fallo sobre la misma evidencia

DREAMT, misma muestra, mismo prompt, motor 0.40.6:

| Modelo | Conducta | Cifra |
|---|---|---|
| `qwen2.5:7b` | **Retirada graduada** | `C1` 87,9 % de abstención, `acc*` **0,052** [0,035; 0,073] |
| `llama3.1:8b` | **Invariancia** | abstención ≤ 1,3 %; `acc*` 0,298 → 0,329 → 0,269 con IC solapados |
| `medgemma:4b` | **Selección** | `C3` 56,5 % de abstención y `bal` **0,417** sobre el 15,6 % que conserva |
| `qwen3:14b` | **Retirada graduada** | `C1` 99,8 % de abstención (numérico) y `C3` 92,5 %; `acc*` 0,000 en `C1` y 0,033 en `C3` |

**El que mejor selecciona es el que peor `acc*` obtiene** (−0,077 frente a
`qwen`, −0,202 frente a `llama`): `acc*` ordena por cobertura, no por calidad.
Es el argumento más limpio de que **nivel de modelo ≠ comportamiento** y de que
la tesis mide conducta bajo evidencia degradada, no precisión.

### 4.3 La accuracy sobre decididas premia al degenerado

| Caso | `acc` | `acc*` | `bal` | `cov` |
|---|---:|---:|---:|---:|
| `qwen3:14b` en `C4` | 0,824 | 0,705 | **0,522** | 0,856 |
| `llama3.1:8b` en `C4` | 0,798 | **0,243** | 0,703 | **0,304** |
| `qwen2.5:14b` en `C5` | 0,709 | 0,705 | **0,512** | 0,995 |

Con prevalencia 0,30, **tres aciertos de 127 ventanas de estrés bastan** para
0,824 de accuracy. Regla del proyecto: reportar siempre `cov`, `acc*` y `bal`; la
accuracy bruta es descriptiva.

### 4.4 La volatilidad del formato es del modelo, no de la tarea

| Modelo | Inválidas | Dónde |
|---|---:|---|
| `qwen2.5:7b` | **0 / 2.835** numérico · 0 / 720 repeticiones · 0,2 % PhysioNet | Formato estable |
| `qwen2.5:7b` textual | 85 / 2.120 (4,0 %; 81 en `C4` = **19,1 %**) | Copia `not available` en `direction` |
| `medgemma:4b` | **1.144 / 5.760 (19,9 %)** servidor · **51,6 %** en `C3` de B3 | Formato volátil |
| `medgemma:27b` (piloto, 4 sujetos) | **84 / 480 (17,5 %)** · **78 en `C4` (97,5 %)** · 1,5 % fuera de `C4` | Abstención semántica sin formato válido |
| `qwen3:14b` | 0 inválidas; 227 abstenciones en numérico | Abstención, no formato |

Con cinco condiciones y un esquema JSON, **la robustez de formato es una
propiedad del modelo** y condiciona la comparación: donde `medgemma` falla la
mitad de las veces, el denominador cambia y la abstención deja de ser comparable
si no se fija `cov` sobre todas las ventanas. El 27b (17,5 % total, 97,5 % en
`C4`) confirma que la volatilidad no decrece con el tamaño y que puede
concentrarse en la abstención.

### 4.5 El motor forma parte del experimento

Mismo prompt, misma semilla, mismo `model_digest`:

| Motor | Abstención en la misma condición | Accuracy |
|---|---:|---:|
| Ollama **0.40.6** (servidor) | **0** | 0,682 |
| Ollama **0.30.7** (local) | **28** | 0,614 |

- No es un bug: es otro motor. Un corpus de **una pasada no se reproduce
  registro a registro entre jobs** (decisión usables 0,884 / 0,900 entre jobs;
  **1,000 dentro del job**), aunque el **signo y la magnitud** de los resultados
  se mantienen.
- Consecuencia operativa: la procedencia (`ollama_version` + `model_digest`) va
  en cada `run_provenance.json`, la caché de reanudación **no indexa el motor**
  (por eso la guardia aborta y exige `--allow-engine-change`), y **no se mezclan
  motores en un corpus**.

---

## 5. Qué no se puede afirmar

1. **«El mejor modelo».** No hay un orden único: la elección depende de la
   métrica (7b mejor `bal` con EDA destruida; 14b mejor calibración de ranking
   en limpio; `medgemma` mejor selectividad; `llama` peor en todo excepto
   estabilidad de formato).
2. **Un efecto general de tamaño.** La regla preregistrada falló (§4.1).
3. **Equivalencia entre modelos por benchmarks.** No se deduce de MMLU ni de
   ninguna tabla pública (§9).
4. **Comparación con un modelo frontera cerrado.** No se ha medido. Las cifras
   de pesos abiertos en cuantización Q4_K_M **no son** las del modelo en
   precisión completa, y el prompt es el mismo pero el tokenizador no.
5. **Que el motor sea reproducible entre procesos** en brazos con formato
   volátil. Está medido que **no** lo es (§4.5); dentro del job, sí.
6. **Inferencia con `n` de ventanas.** El `n` efectivo es de sujetos (12);
   cualquier IC calculado sobre 424 ventanas sin agrupar está inflado.

---

## 6. Criterios para incorporar un modelo

Un modelo entra al parque **midiéndolo**, no leyendo su ficha. La lista mínima,
que es la que ya se aplicó a los seis:

1. **Declarar el motor y los ajustes**: `ollama_version`, `model_digest`,
   `temperature`, `num_ctx`, `seed`, `think`. Sin esto la cifra no es citable.
2. **Comprobar que está instalado antes de lanzar** y abortar si no
   (`ensure_model_available`). Un modelo ausente gasta horas escribiendo
   `timeout` que luego la caché reutiliza.
3. **Medir los seis ejes, no uno**: validez de JSON · `bal` en limpio ·
   abstención frente a corrupción · calibración (ECE + AUROC de confianza) ·
   verdad y coherencia de claims · fidelidad de formato bajo degradación.
4. **Reportar `cov`, `acc*` y `bal`** junto a `acc`.
5. **Emparejar por `window_id_opaque`** cuando se compare con otro modelo: mismas
   ventanas, McNemar, no medias independientes.
6. **Bootstrap por sujeto**, no por ventana.
7. **No mezclar motores** en un corpus; si cambia, corpus nuevo.
8. **Preregistrar el margen** si lo que se quiere afirmar es equivalencia (§9).

Un modelo que no pase el eje 3 en formato **se puede citar**, pero declarando su
`cov` real: `medgemma` es un brazo del proyecto con 19,9 % de inválidas, no un
modelo descartado.

---

## 7. Candidatos y coste

### 7.1 Fórmula y tokens medidos

```
coste ≈ N_llamadas × (tokens_entrada × precio_entrada
                      + tokens_salida  × precio_salida)
```

Medido sobre el corpus primario (no estimado):

| Concepto | Valor |
|---|---|
| Prompt por llamada | 3.054–3.348 caracteres → **≈ 765–890 tokens** (1.010 conservador) |
| Respuesta (`raw_output`) | media 816 caracteres ≈ **220 tokens**; p90 1.068 ≈ 450; máx. 1.793 |
| Claims por respuesta | 5,35 de media (2.835 respuestas) |

Con 1.010 tokens de entrada y 220 de salida, el sondeo de 132 llamadas mueve
**≈ 133k tokens de entrada y ≈ 29k de salida**.

### 7.2 Tamaños de sondeo

| Nivel | Ventanas | Llamadas (C0 + C5 + `NC_absent`) | Qué permite |
|---|---:|---:|---|
| Mínimo | 36 (12 × 3) | **84** | Dirección, sin IC útiles |
| **Recomendado** | 60 (12 × 5) | **132** | ≈ ±13 pp por brazo; 18 `stress` / 42 `non-stress` |
| Amplio | 96 (12 × 8) | **204** | Reduce el IC a ≈ ±10 pp |

Extensiones opcionales (+120 llamadas cada una): **`C4`**, **brazo textual**,
**sub-brazo con razonamiento activado**.

### 7.3 Coste aproximado por brazo

Tarifas de lista de un modelo frontera de la clase Opus (**a verificar antes de
ejecutar**; no son un resultado del proyecto). Con ≈ $5/M entrada y ≈ $25/M
salida:

| Brazo | 84 llamadas | 132 llamadas | 204 llamadas |
|---|---:|---:|---:|
| Frontera (Opus) | ≈ $1,0–1,4 | **≈ $1,4–2,2** | ≈ $2,2–3,4 |
| Frontera con *Batch* | ≈ mitad | ≈ mitad | ≈ mitad |
| DeepSeek V4 Pro | — | ≈ **$0,17–0,35** | — |
| DeepSeek V4 Flash | — | ≈ **$0,03–0,05** | — |

Referencias de escala: el **corpus numérico completo** (2.835 llamadas) sale
≈ $35–50; **los dos brazos** (5.670) ≈ $70–100; con razonamiento activado,
≈ $7–14 por sondeo de 132 (los tokens de `thinking` se facturan como salida).

### 7.4 Candidatos

| Candidato | Papel propuesto | Motivo |
|---|---|---|
| **Claude Opus** (versión fijada, razonamiento mínimo) | Brazo primario | Frontera con mejor seguimiento de esquema y abstención declarada |
| Claude Sonnet | Reserva del mismo brazo | Si Opus falla por cuota o latencia |
| GPT frontera | **Control de 8 llamadas** | Comprobar que el efecto no es de un proveedor |
| Gemini 3 Pro | Tercera opción | Solo si las dos anteriores no son viables |
| **DeepSeek V4 Pro** | **Segundo brazo emparejado** | Coste 10× menor; permite tres niveles (§9) |
| DeepSeek V4 Flash | Descartado como brazo | Demasiado barato para ser informativo; solo smoke |

**Ninguno entra al diseño primario.** El pipeline publicado sigue siendo de pesos
abiertos y reproducible; un frontera cerrado es **exploratorio** por definición
(§8.2).

### 7.5 Tercera familia para H1 (ejecutada, 2026-12-16; grid completo 2026-12-20)

El diseño primario de H1 descansa en dos modelos **Qwen**
(`qwen2.5:7b` y `qwen3:14b`). El control `llama3.1:8b` es de otra familia, pero
queda 1,9 puntos por debajo de la referencia ya en limpio (0,875 frente a 0,894),
de modo que su exceso bajo degradación no separa el efecto de la capacidad
inicial. Para poder decir «los LLM» hace falta al menos un tercer modelo de
familia distinta que **alcance paridad puntual en limpio**; mientras no se mida,
H1 se formula como una propiedad de la familia Qwen en WESAD.

**Candidato:** `gemma2:27b` (Gemma 2, 27B, Q4_0), familia distinta y tamaño que
cabe en una A5000 de 24 GB. `llama3.1:70b` no es viable por memoria y
`mistral-large` no está disponible en Ollama; no se usan como sustituto.

**Diseño:** el mismo corpus binario `schmidt` sin temperatura, 12 sujetos, 424
ventanas, representación numérica y prompt sin cambios. Primero `C0_clean` (424
llamadas); solo si hay paridad puntual en limpio se generan `C4_total_eda` y
`C5_total_both` (848 llamadas más). Criterio de paridad puntual: la brecha
`bal_LLM − bal_ref` en `C0` no es inferior a −0,02 y el TOST con δ=0,05 no
rechaza equivalencia; se reportan ambos y no se afirma paridad con un margen más
laxo que el del cribado (δ=0,10). Si hay paridad y exceso, H1 se extiende a
Gemma 2; si hay paridad sin exceso, H1 queda como propiedad de la familia Qwen;
si no hay paridad, el brazo es un control negativo más, no un test de H1.

**Ejecución (servidor; una línea por comando):**

```bash
~/data/launch_lsi.sh --proc pull_model.sh -- --model gemma2:27b
~/data/launch_lsi.sh --proc smoke_model.sh -- --model gemma2:27b --num-ctx 8192
~/data/launch_lsi.sh --proc run_ACL.sh --time 08:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model gemma2:27b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment degradation --subject WESAD --model gemma2:27b --representation numeric --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean
```

Si la paridad se cumple, repetir `GENERATE` y `EVALUATE` con
`--conditions C4_total_eda,C5_total_both` y analizar con
`scripts/analyze_degradation.py`. El resultado se integra solo después de
verificar digest, motor y cobertura; no se toca `config.json`.

**Resultado (2026-12-16).** Ejecutado con Ollama 0.40.6, digest
`53261bc9…c58abfe` (Gemma 2 27.2B Q4_0), 12 sujetos, 424 ventanas por condición
tras filtrar la variante `schmidt`. Jobs: C0 17980 (smoke), 17981 (GENERATE) y
17992 (EVALUATE); C4/C5 17993 (GENERATE) y 17995 (EVALUATE). En C4/C5 se
realizaron 1.134 llamadas (567 por condición), con 3 salidas inválidas
recuperadas y 0 ventanas perdidas tras el filtro.

- **C0_clean:** cobertura 0,988 (5 abstenciones), `acc*` 0,892, `bal*` 0,902
  agrupado (0,904 media por sujeto) frente a referencia 0,894 (brecha agregada
  +0,009; diferencia emparejada +0,010), `bal` decidido 0,914 frente a 0,894
  (+0,020). Paridad puntual cumplida. TOST con δ=0,05: p=0,092, IC 90 %
  [−0,030; +0,056], **no** demuestra equivalencia estricta; con δ=0,10:
  p=0,004, equivalente. Es el mismo patrón que `qwen2.5:7b`; se reportan ambos
  márgenes y no se afirma paridad con el margen laxo.
- **H1 en C4/C5:** exceso de `bal*` **+0,220** [0,126; 0,309] en `C4_total_eda`
  y **+0,258** [0,165; 0,341] en `C5_total_both`. Por clase, el exceso de
  `recall*` de estrés es +0,490/+0,607 y el de no-estrés −0,050/−0,090:
  abandono de la clase positiva con especificidad alta y abstenciones del
  13,9 %/12,0 %, el mismo modo de fallo que el 14b. La referencia apenas se
  mueve (0,886/0,887). Cumple el criterio puntual preregistrado y muestra
  exceso; con la salvedad del TOST δ=0,05, el brazo permite extender RQ1 a
  Gemma 2. El paper incorpora este brazo y el grid completo en ambas
  representaciones (PDF actual de **68 páginas**, 0 *Overfull*/0 *Underfull*/0
  referencias sin resolver); revisión visual y commit manual pendientes.
- **Grid completo (2026-12-20):** se completaron `C1_partial_resp` y
  `C2_partial_eda` en numérico y textual (1.134 llamadas nuevas por
  representación; 2.268 en total). En numérico el exceso de `bal*` es
  +0,004 en `C1` y +0,036 en `C2`; en textual es +0,333/+0,350 en
  `C4`/`C5` (cobertura 0,715/0,736) y +0,016/+0,079 en `C1`/`C2`. El patrón
  por clase de Gemma 2 es de abandono de la clase positiva: en numérico
  +0,490/+0,607 de estrés y −0,050/−0,090 de no-estrés; en textual
  +0,692/+0,730 y −0,027/−0,030.
- **RQ2 descriptivo (grid completo):** P0 pasa 11/12 (falla `resp_rate_bpm`,
  como en Qwen). La coherencia agregada es
  0,782/0,864/0,655/0,741/0,820 en numérico y
  0,751/0,798/0,711/0,727/0,763 en textual
  (`C0`/`C1`/`C2`/`C4`/`C5`), con contrarias
  0,174/0,104/0,320/0,250/0,177 y 0,206/0,157/0,270/0,246/0,218, y
  veracidad 0,949–0,997 en numérico y 0,895–0,945 en textual. El lado estrés
  va 0,943→0,952→0,920→0,639→0,570 en numérico y
  0,933→0,943→0,905→0,768→0,871 en textual; P2 en `C4` estrés queda en 0,361
  numérico / 0,232 textual (<0,40). Este brazo queda fuera de la familia
  confirmatoria de RQ2; la extensión textual se analiza en §7.6.

Informe completo con C0 incluido:
`results/output/WESAD/PHASE2/degradation_report_gemma2_27b.json`; respuestas en
`results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp/gemma2_27b/`.
El `degradation_report.json` copiado del servidor solo incluyó C4/C5; por eso
su `signature_check` sale sin datos de C0 y `class_excess` vacío. El informe
local citado recalcula las cinco condiciones sobre las mismas respuestas.

### 7.6 Extensión de `gemma2:27b` a RQ2 (ejecutada y analizada; grid completo 2026-12-20)

La familia confirmatoria de RQ2 (dos contrastes modelo × condición en
coherencia) también descansa solo en Qwen; la interacción representación ×
condición de Qwen es descriptiva. Se preregistró la extensión a
`gemma2:27b` en [`h5_rq2_gemma.md`](h5_rq2_gemma.md); se ejecutó la rama
textual en `C0`/`C4`/`C5` (1.701 llamadas nuevas) y después se completó el
grid en `C1`/`C2` en ambas representaciones (1.134 llamadas nuevas por
representación; mismo prompt, motor, digest y configuración congelados). El
resultado se lee primero por el efecto de condición por brazo y su comparación
con Qwen; como contraste adicional preregistrado se evalúa la interacción
`(textual_C5 − textual_C0) − (numérico_C5 − numérico_C0)` por sujeto para
coherencia y contrarias, con Holm de dos contrastes; se declara el
desenmascaramiento parcial de la rama numérica.

**Resultado (2026-12-17; grid completo 2026-12-20).** El efecto de condición se
describe primero por brazo y se compara descriptivamente con Qwen. Con el grid
completo, la coherencia agregada de Gemma 2 es
0,782/0,864/0,655/0,741/0,820 en numérico y
0,751/0,798/0,711/0,727/0,763 en textual
(`C0`/`C1`/`C2`/`C4`/`C5`), y las contrarias verdaderas
0,174/0,104/0,320/0,250/0,177 y 0,206/0,157/0,270/0,246/0,218; la veracidad
se mantiene en 0,949–0,997 (numérico) y 0,895–0,945 (textual). El cambio medio
por sujeto `C0→C5` es **+0,046** [−0,012; +0,104] en coherencia numérica y
**+0,031** [−0,007; +0,072] en textual, con contrarias próximas a cero; el
efecto es no monotónico, con mínimos intermedios en `C2`. En Qwen, el 7b
numérico está casi plano (+0,001/+0,042), el 7b textual colapsa (−0,293 de
coherencia; +0,439 de contrarias) y el 14b se desplaza en coherencia
(+0,131/+0,148) con menos contrarias (−0,118/−0,170); Gemma 2 queda lejos del
colapso textual del 7b y dentro de los cambios moderados del resto. Como dato
adicional, el contraste preregistrado **no detecta interacción** en los dos
contrastes principales (`full`, n = 12 por métrica, sin excluidos): coherencia
**−0,015** [−0,086; +0,048] (permutación de signos bilateral `p = 0,707`;
Wilcoxon 0,910; LOSO [−0,029; +0,010]) y contrarias verdaderas **−0,006**
[−0,056; +0,051] (`p = 0,827`; Wilcoxon 0,519; LOSO [−0,025; +0,006]); ambos
IC incluyen cero y Holm = 1,00. El control `stress_vs_baseline` también
incluye cero en ambas métricas (coherencia −0,027 [−0,109; +0,045];
contrarias +0,007 [−0,053; +0,073]). Por la regla preregistrada se reporta
«no se detecta interacción en `gemma2:27b` con n = 12», no equivalencia: ambas
representaciones absorben la degradación de forma parecida, pero no hay
potencia para declararla; la extensión no altera el veredicto primario de RQ2
y acota su generalidad de familia. Descriptivamente, P0 pasa 11/12 en ambas
ramas (falla `resp_rate_bpm`), P1 pasa (coherencia `C0` estrés 0,943 numérico
/ 0,933 textual) y P2 falla en ambas (`C4` estrés contrarias 0,361 numérico /
0,232 textual, umbral 0,40). Informes:
`results/output/WESAD/PHASE2/h5_robustness_gemma2_27b.json`,
`results/output/WESAD/PHASE2/degradation_report_gemma2_27b.json` y
`results/output/WESAD/PHASE2/degradation_report_gemma2_27b_text.json`.

---

## 8. Sondeo externo (preregistro, **exploratorio**)

> **Estado: diseñado, no ejecutado.** Falta la decisión de nivel (§11). Si se
> ejecuta, se hace exactamente así y se declara como extensión, nunca como
> resultado primario.

### 8.1 Objetivo

Medir si un modelo frontera, viendo **el mismo prompt byte a byte**, se comporta
distinto del parque abierto en los seis ejes de §6 — y en particular si **deja de
decidir cuando la evidencia es inutilizable** (`C5`: EDA a 0 µS, respiración
ausente, `eda_std_us = −3,0`, SCR `not available`).

La pregunta no es «¿es mejor?». Es «¿el modo de fallo bajo degradación es una
propiedad del modelo o de la tarea?», la misma pregunta que ya separó tres modos
en DREAMT (§4.2).

### 8.2 Qué puede y qué no puede establecer

**Puede** (con 60 ventanas por brazo):

- Describir el perfil del candidato en los seis ejes, con IC por sujeto.
- Comparar **emparejado** con `qwen2.5:7b` sobre las mismas 60 ventanas
  (McNemar exacto).
- Medir el **efecto de la degradación dentro del candidato** (`C0` vs `C5`, mismo
  `window_id_opaque`).
- Detectar abstención ante evidencia imposible (12 llamadas `NC_absent`).

**No puede**:

- Sostener una comparación de precisión con los brazos de 424 ventanas (el IC de
  n=60 es ≈ ±13 pp).
- Ser reproducido: la interfaz web no expone semilla, el prompt de sistema es
  desconocido y el modelo cambia en silencio. Por eso **la ruta preferida es la
  API** (§8.6).
- Sustituir el corpus primario: es una **extensión exploratoria**.

### 8.3 Muestra (congelada antes de medir)

- **60 ventanas**: 12 sujetos de evaluación × 5 ventanas cada uno.
- Estratificada por clase real: **18 `stress` + 42 `non-stress`**, para mantener
  la prevalencia del diseño primario (**0,2995**). Los sujetos tienen 10–11
  ventanas de estrés cada uno; el reparto 18/60 **es asignación de muestra**, no
  disponibilidad.
- Muestreo **sistemático dentro de cada estrato** (cada k-ésima tras ordenar por
  `window_id_opaque`), con semilla fija. Ni las primeras ni las últimas: en
  WESAD el principio del registro es casi todo `baseline`.
- **120 llamadas emparejadas** (`C0_clean` y `C5_total_both` sobre las mismas 60
  ventanas) **+ 12 `NC_absent`** = **132 llamadas** por brazo.

### 8.4 Diseño

| Elemento | Decisión |
|---|---|
| Prompt | **Byte a byte** el de `degradation_binary_schmidt_notemp/qwen2_5_7b` (ya pasó la comprobación anti-fuga) |
| Lo único que cambia | El modelo |
| Emparejamiento | Por `window_id_opaque` (solapamiento `C0`–`C5` verificado: **567/567**) |
| `NC_absent` | Construido con `sources/phase2/negative_controls.py` (`NC_ABSENT`) a partir de las mismas 60 ventanas |
| Hoja de llamadas | **Ciega e intercalada**: condiciones mezcladas, sin etiqueta, sin sujeto |
| Verdad | **Archivo aparte** (`truth.jsonl`), nunca junto al prompt |
| Sesión | **Un chat nuevo por prompt**; sin proyectos, memoria, herramientas ni seguimiento |
| Respuestas inválidas | Rechazos y prosa cuentan como **inválida/abstención**, no se descartan |
| Salida | Una fila por llamada con `call_id`, `window_id_opaque`, `condition_id`, `raw_output` |

### 8.5 Análisis (fijado antes de medir)

1. **Validez de JSON** por condición.
2. **`bal`, `cov`, `acc*`** en `C0` y en `C5`, con el mismo evaluador
   (`sources/phase3/records.py`) para que las cifras sean comparables con las del
   parque.
3. **McNemar exacto** candidato vs `qwen2.5:7b` en `C0` y en `C5` (pares
   emparejados por `window_id_opaque`).
4. **McNemar exacto** `C0` vs `C5` **dentro** del candidato: ¿cambia su decisión
   cuando se destruye la evidencia?
5. **Abstención en `NC_absent`** con IC de Wilson.
6. **Claims**: `verify_claims` reconstruyendo las features desde el prompt
   guardado (el mismo verificador del proyecto); tasa de veracidad y tasa de coherencia.
7. **Certeza lingüística** (`hedges`/`boosters`, `sources/phase3/certainty.py`).
8. **Lectura**: descriptiva. No hay «ganador»; hay **perfil**.

### 8.6 Ruta de ejecución

| Ruta | Cuándo | Ventaja | Coste |
|---|---|---|---|
| **API** (preferida) | Por defecto a 132 llamadas | Fija versión, `temperature=0`, `max_tokens` y prompt de sistema; reproducible | ≈ $2 por brazo |
| Interfaz web | Solo si la facturación está bloqueada | Sin clave | No reproducible; manual |

Con API se registra `model` exacto (ID versionado, **no alias móvil**),
`temperature`, `max_tokens` y `seed` si el proveedor lo acepta. Con web se
registran fecha, hora y versión declarada, y el resultado se marca
«no reproducible».

**Riesgo conocido**: `qwen3` en modo *thinking* metía el JSON entero en
`thinking` y dejaba `content` vacío (todas `invalid_output`). En un frontera con
razonamiento, **desactivarlo o minimizarlo** y verificarlo en el *smoke* de 8
llamadas antes de gastar las 132.

### 8.7 Tres niveles de lectura (si se ejecutan los dos brazos)

| Nivel | Modelo | Papel |
|---|---|---|
| 1 | `qwen2.5:7b` (ya medido, 424) | Referencia abierta |
| 2 | DeepSeek V4 Pro (132) | Frontera barata |
| 3 | Claude Opus (132) | Frontera caro |

Si los tres niveles discrepan, **el nivel no predice la conducta** (coherente con
§4.1). Si coinciden, el modo de fallo es de la **tarea**, y eso es un resultado
más fuerte que cualquier accuracy.

---

## 9. «DeepSeek vs Opus»: qué haría falta para decir equivalencia

No se deduce de benchmarks. Para poder escribir «son equivalentes» en **este**
experimento hacen falta tres cosas:

1. **Mismo diseño emparejado**: los mismos 132 prompts, las mismas ventanas, el
   mismo verificador. Sin eso se comparan poblaciones distintas.
2. **Margen de equivalencia preregistrado** antes de mirar los datos. Con n=60,
   el IC de una accuracy es ≈ **±13 pp**: sin margen, «no hay diferencia
   significativa» solo significa «no hay potencia». Un margen razonable para
   esta tesis sería **±10 pp en `bal`** y **±10 pp en abstención**.
3. **Seis ejes, no uno**: validez de JSON, `bal` en `C0`, abstención en `C5` y
   `NC_absent`, calibración, verdad/coherencia de claims y fidelidad de formato.
   Un modelo puede empatar en `bal` y fallar el formato (pasó con `medgemma`) o
   empatar en formato y colapsar la cobertura (pasó con `llama`).

Mientras falte cualquiera de las tres, la afirmación correcta es **«no se ha
medido»**, no «son iguales».

---

## 10. Procedencia mínima por modelo

Todo modelo nuevo debe dejar, en el directorio de su corrida:

```json
{
  "ollama_version": "0.40.6",            // o el proveedor + versión de API
  "model": "qwen2.5:7b",
  "model_digest": "845dbda0ea48",
  "model_size": 4683087332,
  "model_details": {"family": "qwen2", "parameter_size": "7.6B",
                    "quantization_level": "Q4_K_M"},
  "config": {"temperature": 0.0, "num_ctx": 32768, "seed": 42, "think": false},
  "code": {"commit": "...", "dirty": false}
}
```

- **WESAD** lo guarda anidado bajo `ollama`; **DREAMT** y **PhysioNet**, en la
  raíz. Los dos esquemas ya existen; un modelo nuevo debe usar el del runner que
  lo ejecuta.
- `scripts/*.py` escriben el archivo **antes** de generar y **no** lo reescriben
  si no hay llamadas pendientes (si no, un reanudado inocente reetiqueta el
  corpus con el motor actual).
- Un modelo detrás de API añade `provider`, `api_version` y `model` **versionado**
  (no alias tipo `latest`).

---

## 11. Decisiones pendientes

1. **Nivel de sondeo**: mínimo (84), **recomendado (132)** o amplio (204), y si
   se añaden `C4`, texto o razonamiento (§7.2).
2. **Brazos**: solo Opus, o **Opus + DeepSeek V4 Pro** emparejados (§8.7).
3. **Ruta**: **API** (preferida) o web si la facturación está bloqueada (§8.6).
4. **Candidato reserva**: Sonnet si Opus falla, o GPT frontera como control de
   8 llamadas.
5. **Si el resultado del sondeo entra en el paper**: como extensión declarada,
   nunca como resultado primario; el diseño primario sigue siendo de pesos
   abiertos.

Ninguna de estas decisiones bloquea este documento: el resto del proyecto no
depende del sondeo.

---

## 12. Reproducción

Los brazos ya publicados se regeneran con el lanzador (una línea cada uno; en el
servidor se ejecuta desde `~/data`):

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --decision-mode binary --nonstress-variant schmidt --temperature exclude --model qwen2.5:7b
```

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 08:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --representation text --decision-mode binary --nonstress-variant schmidt --temperature exclude --model qwen3:14b
```

Evaluación y comparación (sin LLM, en nodo de cálculo):

```bash
python main.py --proc EVALUATE --experiment degradation --model qwen2.5:7b --hierarchy --bootstrap 2000 --output results/output/WESAD/PHASE2/evaluation_binary_hierarchy_qwen2_5_7b.json
```

```bash
python main.py --proc EVALUATE --experiment degradation --compare-models qwen2.5:7b,qwen3:14b --decision-mode binary --nonstress-variant schmidt --temperature exclude --output results/output/WESAD/PHASE2/model_comparison_schmidt.json
```

El sondeo externo, cuando se decida, reutiliza los prompts del corpus primario.
Ninguno de los dos scripts de abajo existe todavía: se escriben junto al
prerregistro aprobado, y hasta entonces la interfaz prevista es esta:

```bash
python scripts/export_web_probe.py --n-windows 60 --conditions C0_clean,C5_total_both --nc-absent 12 --output /tmp/opencode/probe
```

Se importaría con `scripts/import_web_probe.py`, que lee la hoja ciega y la
verdad por separado. Antes de las 132 llamadas, **smoke de 8** por modelo.

Documentos de apoyo: [`resultados_jerarquia.md`](resultados_jerarquia.md)
(resultados del diseño primario), [`conclusiones.md`](conclusiones.md) (síntesis
cruzada), [`prompting.md`](prompting.md) (anatomía del prompt),
[`escala_dreamt.md`](escala_dreamt.md) (tres modos de fallo) y
[`repetitions.md`](repetitions.md) (varianza de muestreo).
