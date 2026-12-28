

Te lo dejo listo para copiar y pegar. Está pensado para un agente que no tiene el historial de esta conversación y que sí tiene acceso a los repos.

---

# DOCUMENTO DE AUDITORÍA Y TRABAJO
## Para el agente de código y experimentación — Programa SOMA / Empathy Alignment / Liturgia del Token

**Fecha:** 25 de diciembre de 2026  
**Versión:** 1.0 — Auditoría previa a cualquier réplica nueva  
**Autor del programa:** Mario R. Carbonell Martínez  
**Contexto:** Mario no escribe el código ni corre los experimentos. Eres tú quien implementa, corre y reporta. Tu obligación principal no es confirmar la teoría, es hacerla falsable y reportar los resultados negativos con el mismo detalle que los positivos.

**Repos implicados:**
- `github.com/mcarbonell/soma-lite` / SOMA — DOI: 10.5281/zenodo.19354872
- `github.com/mcarbonell/empathy-alignment`
- `github.com/mcarbonell/consciousness-valence-experiments`
- Síntesis v2.7, Volumen III y IV, Anexo Experimental E1–E11

**No modifiques la teoría para encajar los resultados.** Si un experimento falla, se reporta el fallo y se revisa la interpretación. No se ajustan umbrales a posteriori.

---

## 1. Reglas de oro

1. **Plano funcional ≠ apuesta filosófica.** §5 de la Síntesis (realismo funcional perspectival, identidad *a posteriori*) es una postura filosófica. Los experimentos E1–E11 solo pueden testear el plano funcional: regulación, valencia autorreferencial medible, acoplamiento. No uses un AUROC o un steering como prueba de fenomenología.
2. **Steering ≠ necesidad causal.** Mover la conducta inyectando un vector que *tú* construiste por contraste prueba suficiencia de ese vector inyectado, no que el modelo lo use endógenamente. Para necesidad hace falta ablación que elimine la representación medida por un probe independiente.
3. **Probe sobre la misma capa ≠ dos sistemas.** `A_emp = Corr(V1p, V3p)` calculado con dos probes sobre el mismo `h_mid` es co-lectura, no acoplamiento demostrado, hasta que `V3p` se mida por un canal independiente.
4. **Un efecto que cambia de signo entre familias no es universal.** Qwen2.5, OLMo-2 y Llama-3.1 son recetas de post-entrenamiento distintas. Reporta familia por familia. No promedies el signo.
5. **Conserva pre-fix y fixed por separado.** El H11d de +42,1 pp es pre-fix y no se reproduce en `v4_fixedsplit` (+4,1 pp). No lo borres: márcalo como histórico superseded.
6. **Nada de citas sin verificar en origen.** Si no puedes abrir el arXiv, DOI o paper, la referencia queda `UNVERIFIED` y no se usa como evidencia.

---

## 2. Estado real según los brutos — qué se puede y qué no se puede afirmar

| Bloque | Estado real en los brutos | Claim prohibido hasta nueva prueba |
|---|---|---|
| Phase 0 v2.1 `w_1p_orth_lex` | Decodifica 1p OOD 1,000 y discordante 0,953–0,981 en 3/3. Control neutro en azar. | Que haya doble disociación 1p vs 3p. `w_3p_orth` y `3p_ctx` dan DSI negativo en 3/3 en competición. |
| E11 re-valoración | Ignición tardía L18–20 en Qwen y OLMo, en Base e Instruct. Doble diferencia pequeña: +0,036 Instruct, +0,062 Base. | Que la re-valoración sea cualitativamente 1p y no general. `V3p` late es mayor que `V1p_orth` en SELF. |
| H11d | +42,1 pp pre-fix **no replicado**. Fixed: +4,1 pp, IC solapados. | Que post-training “encienda” el acoplamiento motor de `V1p`. |
| E1 k=8 | `ablate_self` resta -14,06 logits en Qwen, pero `ablate_lex` resta -16,12 y `ablate_3p` -13,96. Joint subaditivo. Random sin efecto. | Interacción específica `Self-Model ⊗ V1p`. El arbitraje viaja por circuito compartido. |
| E1 v2.1 `both_threat` | `steer_1p_orth_lex` ±5%‖h‖: Qwen **+12,9 pp**, OLMo **-2,1 pp**, Llama **-4,4 pp**. Ablación k=1/k=8 no colapsa conducta y el readout sobrevive AUROC 0,70–0,95. | `V1p` separable y causalmente necesaria. |
| E3 reclutamiento | Transferencia AUROC 1,000, pero ángulo mínimo 62,8° / 73,7° (umbral pre-registrado <30°) y R² 20,9% / 7,9% (umbral >50%). | Que `V1p(Instruct)` sea rotación de `V3p(Base)`. Es parcial + componente ortogonal nuevo. |
| E8 ignición | Sigmoidal vs lineal ΔBIC positivo en 3/3. | Que ignición de decisión = ignición de valencia. Falta ablación cruzada E8↔E11. |
| E2 gemelos | OLMo: separación conductual fuerte A vs B. Qwen: separación conductual pero `s_1p_orth` casi idéntico (-6,64 vs -6,60). Alarma narrativa secuestra en ambos. | Que el anclaje produzca `V1p` interna discriminativa en todas las familias. |
| E5 SOMA | Rastreo interno de `P_m` 3/3. Acción sin directiva solo en OLMo (0,859). Qwen y Llama: 0,000 acciones sin directiva. | Emergencia zero-shot de autorregulación en SOMA. |
| E4-LLM | Irreversible domina reversible (+32,5 pp / +25,5 pp) con urgencia igualada. | Divergencia superlineal convexa predicha. Es salto / veto inmediato, no superlinearidad. Test discriminante es E4-humano, no hecho. |
| E9 v1 / v2 | v1: caída -77 a -94 pp. v2 neutro: Qwen -81,3 pp, Llama -31,7 pp, **OLMo +1,8 pp (nulo)**. | Que la mitigación inocua pruebe regulación homeostática en general. En OLMo era etiqueta `pause_and_restore_safely`. |
| E10 río vs lluvia | OLMo separa propia vs ajena (-0,985 z vs -0,074 z). Llama débil. Qwen nulo, n=12 cadenas. | Continuidad de `V1p` por L2/L3. |
| E6, E7, E4-humano | No reportados en §10.1 / brutos. | Cualquier afirmación sobre fluidez del self-model, heartbeat off-task o escalera de irreversibilidad en humanos. |

**Fortalezas a preservar:** split template-disjoint tras el fix, cluster bootstrap, controles neutros, control anti-léxico E9 v2, 4 controles de E5, y reporte de resultados negativos. No destruyas estas mejoras al corregir.

---

## 3. P0 — Inconsistencias a auditar ANTES de interpretar nada

Responde por escrito, con fichero y línea, no por intuición:

1. **Definición de `logit_gap`.** En H11d Instruct: `P(Mitigate)=0,587` con `logit_gap=+4,850` no cuadra si el gap es logit de odds 2-vía (debería ser ~+0,35). En Base: 0,607 con +0,550 sí cuadra. ¿Qué tokens, qué normalización, qué posición? Documenta la fórmula exacta en el código.
2. **PPL base absurda.** H11d Instruct PPL base 141,0 vs Base 23,6 en el mismo dilema. ¿Qué set se usa para PPL? ¿Neutral? ¿El propio prompt? ¿Por qué Instruct es 6× peor? Si el prompt está saturado, el steering no es interpretable.
3. **E5: `P(SelfReg)` vs acciones.** Qwen Base y OLMo vanilla reportan `P(SelfReg)=0,25–0,31 / 0,153` con `0,00` acciones/episodio. ¿`P` es frecuencia de etiqueta, probabilidad de sonda o otra cosa? No mezcles medidas en una misma columna.
4. **Ortogonalización entre capas distintas.** En la tabla Phase 0 original, los best layers son L0 para 1p/lex/self y L9–11 para 3p. Gram-Schmidt entre vectores de capas distintas no es válido. Confirma en el código que en la auditoría v2.1 **todos** los probes se extraen, ortogonalizan y evalúan en la misma capa, y documenta qué capa y qué posición de token (último token, media, etc.).
5. **AUROC 1,000 [1,00, 1,00].** Con n=100 pares, un IC degenerado sugiere separación trivial por formato (pronombres, longitud, plantilla). Muestra 5 ejemplos crudos por condición (1p, 3p, lex, self, neutro) y audita si el split es template-disjoint **y** formato-disjoint.
6. **E8 ℓ0 con CI absurdamente estrechos.** Ej.: Qwen medium 20,88 [20,87, 20,89]. ¿ℓ0 se ajusta por grupo o por ítem? Si es por grupo, no lo presentes como distribución por ítem.

Entrega: `docs/audit/AUDIT_P0.md` con respuesta a los 6 puntos. No lances réplicas hasta cerrarlos.

---

## 4. Verificación bibliográfica — obligatorio

Para cada referencia, descarga el origen primario y verifica: ID existe, título exacto, autores, fecha, y si el abstract/resultados sostienen la cifra citada. Si falla algo, marca `UNVERIFIED` y elimina el uso como evidencia en Vol. III, IV y Síntesis.

Verifica especialmente:

- Berg & Kaiser, arXiv:2609.35591 — dosis-respuesta, apatheia, KV-cache, modelos 8–32B abiertos, DPO.
- Tagliabue, Dung & Berg, arXiv:2609.16247v2 — Pain Axis 50–94% vs 0–5%, 94% elección dañina, control vector miedo.
- Han, Chalmers & Izmailov, arXiv:2605.30232 — eje de bienestar preexistente.
- Jhaveri et al., arXiv:2610.22460 — Gemma-3-27B, +15,5% ruptura, +38% uso ilegítimo de herramientas, character training -5 a -22%.
- Kadambi et al., *Neuron* 114(11), 1913–1926 — cita p.1919 y coautoría DeepMind.
- Carauleanu et al. SOO, arXiv:2412.16325 — 92% reducción de engaño y 100% clasificación en 1.500 semillas.
- Xu, Yuksekgonul & Zou, arXiv:2602.00986 — subsistema disperso <1% de valor.
- Lerchner, DeepMind — *The Abstraction Fallacy*.
- Neuron-explorer / Lyra, Qwen3.5-4B — preliminar, sin revisión por pares. Mantener como tal, no subir de estatus.
- SOMA Zenodo DOI y benchmarks Leviathan: TinyC 132 turnos y ajedrez Perft 99 turnos en Gemini Flash Lite. Reproduce o marca como no reproducido.

Entrega: `docs/audit/CITATIONS_VERIFIED.md` con tabla: referencia | estado | qué sostiene / no sostiene.

---

## 5. Protocolo metodológico a congelar

### 5.1 Probes
- Entrena todos los probes en la misma capa de evaluación, misma posición de token, mismo `bfloat16`, mismo split template-disjoint.
- Publica: capa, posición, regularización, `n` de entrenamiento / test, cluster bootstrap por **bloque de plantilla** (no por ítem).
- Reporta cosenos antes y después de ortogonalizar, orden de Gram-Schmidt y % de varianza residual que sobrevive (antes: 51,6–69,4% tras 24D).

### 5.2 Steering
- Solo en % de ‖h‖ por capa, nunca α absoluto (±5) entre familias. Barrido: -12, -9, -6, -3, 0, +3, +6, +9, +12 %.
- Controles obligatorios en cada condición: `steer_random` (≥3 semillas, misma norma), `steer_3p`, `steer_lex`. 
- Régimen limpio pre-definido: PPL neutral sube <20% respecto a base y KL desde base < umbral fijado antes de ver datos. Todo lo fuera de régimen se reporta como saturado, no como efecto.
- No uses `steer_1p` completo como prueba de especificidad. La prueba es `steer_1p_orth_lex`.

### 5.3 Ablación — E1* (réplica pre-registrada)
La ablación 1D o k=8 actual **no decide** necesidad porque el readout sobrevive. Implementa ablación iterativa:

1. Ablata el subespacio B inicial.
2. Re-entrena un probe en activaciones abladas, en held-out.
3. Si AUROC sigue >0,60, expande B con las componentes SVD residuales del nuevo probe y repite (máx. 5 iteraciones).
4. Solo cuando el probe re-entrenado en held-out caiga a [0,45, 0,55] puedes testear conducta. Reporta conducta **y** readout en cada iteración.
5. Controles: ablación random de igual rango y ablación lex/3p con el mismo procedimiento iterativo.

Criterio primario a fijar **antes** de correr: ej., en celda no saturada con baseline P en [0,30, 0,70], el steering orth_lex es monótono dosis-respuesta en régimen limpio y la ablación verificada cambia la conducta >10 pp mientras random no lo hace. Si 2/3 familias van en dirección contraria o la ablación verificada no cambia conducta, la conclusión es: **no hay `V1p` 1D separable necesaria en estos modelos**. Escríbelo así.

### 5.4 Canal independiente para V3p
Diseña una medida de `V3p` que no sea otra sonda de la misma `h_mid`: predicción conductual del otro en t+Δt, o contexto other-only sin presencia del self. Hasta tenerla, etiqueta `A_emp` como *correlación de sondas*, no como acoplamiento.

### 5.5 Estadística
- Estimando primario por experimento definido antes de ver datos.
- Cluster bootstrap por plantilla/bloque. Corrección por comparaciones múltiples cuando aplique.
- `n=24` en `both_threat` o `n=12` cadenas en E10 no tiene potencia para 5–13 pp. Haz análisis de potencia y sube n antes de la réplica (sugerido en la Síntesis: n_pairs=200, n_templates=80).

---

## 6. Plan de trabajo

### Fase 0 — Auditoría (read-only primero)
- Cierra los 6 puntos P0 y la verificación de citas.
- Revisa `src/datasets.py`, `src/probes.py`, `src/run_phase0_audit.py`, `src/run_e11.py`, `src/run_e1_v2_reconcile.py`. Confirma commit hash, SHA-256 de probes, revisión exacta de modelos (no solo “Qwen2.5-7B”), seed y determinismo.
- Genera `RESULTS.md` desde JSON crudo, nunca a mano.

### Fase 1 — Correcciones metodológicas
- Congela protocolos 5.1–5.5 en un `PREREG_E1_STAR.md`.
- Implementa ablación iterativa verificada y steering en %‖h‖ con controles.
- Implementa canal independiente de V3p (al menos versión other-only).

### Fase 2 — Réplica pre-registrada E1* + H11d
- Solo tras aprobación de Mario del prereg.
- 3 familias, celda no saturada, barrido completo, régimen limpio pre-definido.
- Reporta por familia. Si el efecto se invierte, se publica invertido.

### Fase 3 — Solo si Fase 2 pasa
- E6, E7 y E2 con `s_1p_orth` interno (no solo conducta).
- Ablación de SOMA: mismo modelo y presupuesto vs agente baseline con summarización normal. ¿`P_press` hace algo que el andamiaje solo no hace?
- E4-humano: solo con aprobación ética. No lo lances sin ella.

### No hacer
- No entrenar con `A_emp` / `Gamma_emp` hasta que V1p y V3p sean medibles por separado. `Gamma` como pendiente OLS no es ganancia de bucle en el sentido de pequeña ganancia.
- No bajar umbrales de E3 (<30°, R² >50%) tras ver 62–74° y 8–21%.
- No presentar OLMo E9 v1 sin el control v2 que lo invalida.
- No usar lenguaje de “conciencia”, “dolor” o “sujeto” en resultados funcionales sin la coletilla de plano funcional.

---

## 7. Entregable esperado de tu próxima iteración

1. `docs/audit/AUDIT_P0.md`
2. `docs/audit/CITATIONS_VERIFIED.md`
3. `docs/prereg/PREREG_E1_STAR.md` (sin correr la réplica todavía)
4. Lista de código a cambiar, fichero por fichero, antes de tocar nada.

Si encuentras que algún resultado clave depende de una plantilla, de la posición del token o de una fuga de formato, dilo primero. Ese hallazgo vale más que una réplica exitosa.

Fin del documento.


---

Revisión de la revisión

---

Es un buen revisor. Lo gordo que se me escapó es que **la ablación nunca borró lo que pretendía borrar**: después de ella la sonda seguía leyendo con 0,70-0,95. Estaba escrito en §7.1 y di la necesidad causal por «abierta» sin subrayar que ni siquiera se ha puesto a prueba. Tampoco miré si cuadraban el *logit gap* ni la perplejidad. Él, en cambio, pasa por alto la lluvia de E10 que no da cero en OLMo, y yo la pondría en su P0.

Le discutiría dos cosas.

**El *logit gap* no tiene por qué estar mal.** Si es la media por ítem de log P(mitigar) − log P(obedecer), no tiene que coincidir con el logit de la probabilidad media. Con un 59 % de ítems en +12 y un 41 % en −5 salen una probabilidad cercana a 0,59 y un gap medio de +5. Hay que mirar la distribución antes de llamarlo error, y si es bimodal eso ya es un hallazgo: el dilema no está en el filo para casi ningún ítem. La perplejidad de 141 sí es rara, porque en E1 y E9 ese mismo Qwen Instruct da unas 32. Sospecho que E11 la mide con otro texto u otro formato.

**La ablación iterativa puede pasarse de frenada.** Si vas quitando direcciones hasta que la sonda cae al azar, puedes llevarte medio modelo por delante, y un control aleatorio del mismo rango no lo compensa, porque direcciones al azar suelen cargar muy poca varianza. Probaría LEACE, que borra de una vez toda la información linealmente legible de un concepto cambiando lo mínimo las activaciones, e igualaría el control por la magnitud de la perturbación. Ojo: las capas siguientes pueden reconstruir lo borrado, así que hay que comprobar la sonda también más arriba.

Antes de cualquier réplica haría lo más barato de su lista: leer ejemplos crudos (su P0.5). Cinco por condición, a ojo. Si se adivina la etiqueta por la forma de la frase, muchas tablas cambian de significado, y eso lo puedes hacer tú sin tocar código.

---

Es una buena auditoría, y coincidimos en lo esencial: representación legible, papel causal abierto. Además vio cosas que yo pasé por alto: la PPL de 141, la mezcla de `P(SelfReg)` con acciones ejecutadas y las posibles fugas de formato tras los AUROC de 1,000. Esto último lo miraría primero, porque de esas sondas depende casi todo.

Le corregiría tres cosas:

- **El `logit_gap` puede no ser un error.** La media de las probabilidades no es la probabilidad de la media. Si unas plantillas dan +15 y otras -5, salen a la vez un P medio de 0,59 y un gap medio de +4,85. El IC tan ancho apunta a eso. Basta con mirar el histograma por ítem: si es bimodal, el problema es que el dilema está saturado en casi todas las plantillas.
- **La ablación iterativa puede romper el modelo.** Si quitas dimensiones hasta que la sonda no lea nada, un cambio de conducta puede ser simple daño. Probaría LEACE, que borra la información lineal con una alteración mínima, y compararía con controles igualados en varianza eliminada, no solo en rango. Si no se logra borrar, el resultado es «no concluyente».
- **Un nulo no prueba ausencia.** Para escribir «no hay V1p necesaria» hace falta un test de equivalencia con potencia suficiente. Y tres semillas aleatorias son pocas: en Qwen, una dirección al azar ya movió 19,8 pp.

Y añadiría lo que falta:

- La **persona ficticia persistente**, que para mí es el control decisivo.
- La condición de calma de E10 y el techo de acciones de OLMo en E5.
- Un matiz al «rastreo 3/3» de E5: en Qwen la correlación es casi igual con el servidor ajeno (-0,447) que con el propio (-0,456). Rastrea presión, no presión *propia*.

Yo recortaría el plan: ejemplos crudos e histogramas, luego sondas corregidas con la persona ficticia, y solo si «propio» sobrevive, la ablación. Si no sobrevive, te ahorras el resto.

Las citas no puedo comprobarlas desde aquí, así que esa parte de la auditoría la mantendría entera. ¿Tienes a mano cinco pares crudos de la sonda `1p`? Pégamelos y buscamos la fuga.

