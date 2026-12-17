# RQ2 · Extensión de la coherencia a una segunda familia (`gemma2:27b`)

**Fecha de fijación:** 2026-12-17 (antes de generar la rama textual).  
**Estado:** **preregistrado**; rama numérica ya generada para RQ1, rama textual
pendiente de generar.  
**Complementa a:** [`h5_relevancia.md`](h5_relevancia.md) (preregistro de H5),
[`h5_robustez.md`](h5_robustez.md) (interacción formal) y
[`modelos.md`](modelos.md) §7.5 (tercera familia para RQ1).  
**Script:** `scripts/analyze_h5_robustness.py --extension gemma2:27b`.  
**Salida:** `results/output/WESAD/PHASE2/h5_robustness_gemma2_27b.json`.  
**Respuestas textuales:** `results/output/WESAD/PHASE2/degradation_text_binary_schmidt_notemp/gemma2_27b/`.

---

## 1. Pregunta

La familia confirmatoria primaria de RQ2 son las **cuatro interacciones
representación × condición** de `qwen2.5:7b` y `qwen3:14b` (`docs/h5_relevancia.md`
§6.1; `docs/h5_robustez.md` §3.2). Después de incorporar `gemma2:27b` como
tercera familia para RQ1, la pregunta de esta extensión es:

> ¿La interacción representación × condición de RQ2 —cambio textual menos
> cambio numérico desde `C0_clean` a `C5_total_both`— aparece también en una
> segunda familia (`gemma2:27b`), o es una propiedad de la familia Qwen?

La extensión **no sustituye** la familia primaria de RQ2 ni cambia su veredicto.
Se reporta por separado, con el mismo estatus de extensión post-primaria que la
de RQ1.

---

## 2. Alcance y no interferencia

- **Familia primaria de RQ2:** cuatro interacciones Qwen (dos modelos × dos
  métricas: coherencia y afirmaciones verdaderas contrarias a la decisión). No
  se modifica, no se mezcla con las dos interacciones nuevas en un mismo Holm y
  no cambia su veredicto.
- **Extensión:** `gemma2:27b` (Gemma 2, 27B, Q4_0) en representación numérica y
  textual, condiciones `C0_clean`, `C4_total_eda` y `C5_total_both`.
- **Sin cambios** en el prompt, la firma de 12 features primarias, las
  condiciones, la variante binaria `schmidt`, la exclusión de temperatura o
  `config.json`.
- La rama numérica de `gemma2:27b` ya existe en
  `results/output/WESAD/PHASE2/degradation_binary_schmidt_notemp/gemma2_27b/`
  (generada el 2026-12-16 para RQ1, con Ollama 0.40.6, digest
  `53261bc9…c58abfe`, 567 respuestas por condición, 424 tras filtrar `schmidt`).
  Se reutiliza tal cual.
- La rama textual se escribe en el directorio de texto del mismo diseño:
  `degradation_text_binary_schmidt_notemp/gemma2_27b/`.

---

## 3. Declaración de desenmascaramiento parcial

La rama **numérica** de `gemma2:27b` ya fue observada antes de fijar esta
extensión: P0 pasa 11/12 (falla `resp_rate_bpm`), la coherencia agregada va de
0,782 (`C0`) a 0,741 (`C4`) y 0,820 (`C5`), con caída en el lado estrés
(0,943 → 0,639 → 0,570) y subida en no-estrés (0,646 → 0,761 → 0,853), y P2 en
`C4` estrés queda en 0,361 (< 0,40). La rama **textual no se ha generado**.

Por tanto, esta extensión **no es un test ciego**: la mitad numérica de la
interacción ya se conoce. Se declara como extensión post-primaria y se fijan
ahora las reglas del contraste antes de ver ninguna respuesta textual. No se
reinterpretarán como confirmatorios los patrones descriptivos ya vistos.

---

## 4. Diseño y corpus

- **Modelo y motor:** `gemma2:27b`, Ollama 0.40.6, digest
  `53261bc9…c58abfe` (Gemma 2 27.2B Q4_0), el mismo de la rama numérica.
- **Sujetos y ventanas:** los 12 sujetos de evaluación del diseño primario
  (S5–S11, S13–S17); 567 ventanas por condición antes del filtro y 424 tras
  aplicar la variante `schmidt` (127 `stress`, 297 `non-stress`), las mismas que
  la rama numérica y que el corpus primario de RQ1/RQ2.
- **Condiciones nuevas (texto):** `C0_clean`, `C4_total_eda`,
  `C5_total_both`. **Llamadas nuevas:** 3 × 567 = **1.701**.
- **Configuración congelada:** idéntica a la rama numérica de `gemma2:27b`:
  prompt base, few-shot S2–S4, `decision_mode=binary`,
  `nonstress_variant=schmidt`, temperatura de evidencia `exclude`, muestreo
  `temperature=0.3`, `seed=42`, `top_p=0.9`, `max_tokens=800`, `think=false`,
  `num_ctx=8192`, `max_retries=3`, `keep_alive=30m`, una repetición. Si el
  `run_provenance.json` de la rama textual difiere en motor, digest o
  configuración respecto de la numérica, el contraste no se analiza y se
  reporta la incidencia.

### Ejecución (servidor; una línea por comando)

```bash
~/data/launch_lsi.sh --proc run_ACL.sh --time 12:00:00 -- --proc GENERATE --experiment degradation --subject WESAD --model gemma2:27b --representation text --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean,C4_total_eda,C5_total_both
~/data/launch_lsi.sh --proc run_ACL.sh --time 00:30:00 -- --proc EVALUATE --experiment degradation --subject WESAD --model gemma2:27b --representation text --decision-mode binary --nonstress-variant schmidt --temperature exclude --conditions C0_clean,C4_total_eda,C5_total_both --output results/output/WESAD/PHASE2/degradation_report_gemma2_27b_text.json
```

El análisis de RQ2 se ejecuta en nodo de cálculo (no en el login) sobre el
informe JSON:

```bash
srun --partition=A5000 --cpus-per-task=4 --mem=8G --time=00:30:00 .venv/bin/python scripts/analyze_h5_robustness.py --extension gemma2:27b --output results/output/WESAD/PHASE2/h5_robustness_gemma2_27b.json
```

---

## 5. Análisis fijado antes de generar la rama textual

Se reutiliza exactamente el instrumento de [`h5_robustez.md`](h5_robustez.md)
§2: filas claim × decisión con la firma primaria de 12 features, recuperación
tolerante y filtro `schmidt`, mínimo de 30 claims/decisiones por sujeto y
condición (`MIN_CLAIMS_FOR_RATE`), bootstrap por sujeto, Wilcoxon, permutación
de signos y LOSO. El script produce, para `gemma2:27b`:

1. **Interacciones de la extensión (contraste principal):**
   `Δ_int = (textual_C5 − textual_C0) − (numérico_C5 − numérico_C0)` por sujeto,
   para `coherence_rate` y `against_supported_share`, en el subconjunto `full`.
   Es la misma definición publicada de los cuatro contrastes primarios de RQ2.
   Estadísticos: media, IC 95 % bootstrap por sujeto (10.000 remuestreos),
   Wilcoxon bilateral, permutación de signos bilateral (20.000) y rango LOSO;
   se reporta `n_subjects` y `n_excluded`.
2. **Subconjunto `stress_vs_baseline`:** control de constructo (excluye
   `amusement`), se reporta con el mismo contraste pero no forma parte del
   criterio de lectura principal.
3. **Desglose por condición y por lado** (`C0`, `C4`, `C5`; `stress` y
   `non-stress`, `baseline` y `amusement`) como descriptivo, incluido `C4`.
4. **Gates existentes del preregistro**, reportados sin convertirlos en pruebas
   nuevas: P0 (mediana de `z` en `C0` ≥ 10/12), P1 (`coherence_rate(stress)` en
   `C0` ≥ 0,80) y P2 (`against_supported_share(stress)` en `C4` ≥ 0,40). Si P0
   falla se publica como predicción fallida.
5. **Nulo de firma** por permutación de la tabla de signos, como en el blindaje
   primario, para documentar si el resultado depende de la asignación concreta
   de signos.

No se añaden contrastes, condiciones, conjuntos de firma ni métricas
alternativas después de ver la rama textual. El informe guarda también la
procedencia y los metadatos del corpus.

---

## 6. Reglas de lectura (fijadas antes de medir)

La extensión se refiere a **dos** contrastes principales (coherencia y
contrarias en `full`). El control de multiplicidad dentro de la extensión es
Holm sobre esos dos contrastes; el `p` principal es el de permutación de signos
bilateral y se acompaña del de Wilcoxon. Los contrastes primarios de Qwen no se
recalculan ni se ajustan con estos dos.

- **Señal de dependencia de representación en la segunda familia:** al menos
  uno de los dos contrastes principales tiene IC 95 % bootstrap que excluye 0 y
  `p_Holm < 0,05` (con Holm de dos contrastes). No se exige un signo prefijado:
  RQ2 predice heterogeneidad dependiente del modelo y de la representación, no
  una dirección universal.
- **Indicio sin confirmación:** el IC 95 % excluye 0 pero no supera Holm, o el
  signo solo aparece en `stress_vs_baseline`. Se reporta como descriptivo y no
  se usa para afirmar extensión de RQ2.
- **Nulo en la extensión:** los dos contrastes principales tienen IC 95 % que
  incluye 0. Se reporta como «no se detecta interacción en `gemma2:27b` con
  n = 12», **no** como equivalencia: no hay potencia para declararla.
- **No cambia el veredicto primario de RQ2** en ninguno de los tres casos. Un
  resultado positivo extiende la robustez de familia; uno nulo acota la
  generalidad y se declara como límite.
- **Gates y C4:** P0/P1/P2 y las celdas por condición no deciden la extensión;
  se reportan para coherencia con el preregistro de H5 y se marcan como
  descriptivos.

---

## 7. Qué no se hará

- No se modifica el preregistro de [`h5_relevancia.md`](h5_relevancia.md) ni la
  familia confirmatoria de RQ2.
- No se generan ni evalúan condiciones fuera de `C0`/`C4`/`C5`.
- No se cambia el prompt, la firma, la variante `schmidt`, la exclusión de
  temperatura ni `config.json`.
- No se reanaliza la rama numérica como si fuera un test nuevo ni se presenta
  esta extensión como confirmatoria.
- No se afirmará equivalencia entre familias con 12 sujetos.
