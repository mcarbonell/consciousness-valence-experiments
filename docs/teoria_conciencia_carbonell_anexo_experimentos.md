# Anexo Experimental — Protocolos E1–E11 (v1.1)

**Documento principal:** *Teoría Computacional de la Conciencia — Síntesis (v2.4)*, §10.  
**Autor de la teoría:** Mario R. Carbonell Martínez  
**Versión:** 1.1 (diciembre 2026)  
**Naturaleza:** protocolos operativos para ejecutar, pre-registrar y evaluar el programa experimental. Las secciones referenciadas como «§n» remiten al documento principal; las referenciadas como «A.n» remiten a este anexo.

> **Propósito.** El documento principal define *qué* predice la teoría y *qué la refutaría*. Este anexo define *cómo* medirlo: modelos, sondas, estímulos, controles, análisis estadístico, coste estimado y orden de ejecución. Está pensado para que un laboratorio (o un investigador independiente con una GPU) pueda empezar por E11 sin leer más que este anexo y §5.1 / §10 del documento principal.

---

## A.0 Hoja de ruta y prioridades

| Fase | Experimentos | Requisitos | Coste aproximado | Por qué en este orden |
|---|---|---|---|---|
| **0 — Infraestructura** | Sondas $V_{1p}$, $V_{3p}$ y controles (A.1.3) | 1 GPU de 24 GB, modelos abiertos | Días de trabajo, < 5 GPU·h | Todo lo demás depende de sondas validadas |
| **1 — Interpretabilidad barata** | **E11**, E8, E3, E6 | Solo *forward passes* e intervenciones | < 20 GPU·h cada uno | Sin agentes ni humanos; resultados en semanas |
| **2 — Causalidad conductual** | **E1**, E9 | Ablación + tareas de elección | 20–100 GPU·h | Experimento insignia; necesita Fase 0 sólida |
| **3 — Agentes situados** | **E2**, E5, E7, E10, E4-LLM | SOMA / `soma-lite`, entornos simulados | 100–500 GPU·h o API | Bucles largos, telemetría, varias sesiones |
| **4 — Psicofísica humana** | **E4-humanos** | Comité de ética, laboratorio, colaboración | Meses | Única prueba del núcleo fuera de LLMs |

```mermaid
flowchart LR
    F0["Fase 0: sondas V1p / V3p validadas"] --> E11
    F0 --> E8
    F0 --> E3
    F0 --> E6
    E3 --> E1
    E11 --> E1
    E1 --> E9
    E1 --> E2
    E2 --> E5
    E5 --> E7
    E5 --> E10
    E5 --> E4L["E4 (LLM)"]
    E4L -.-> E4H["E4 (humanos)"]
```

---

## A.1 Metodología común

### A.1.1 Modelos
- **Diseño *within-weights*:** toda comparación se hace con los mismos pesos, variando solo estímulo, contexto o arquitectura de memoria.
- **Pares base / post-entrenado:** usar familias abiertas que publiquen ambas versiones (p. ej. Llama, Qwen, Gemma, Mistral), en el rango 7B–32B. Mínimo **dos familias** para todo resultado que se quiera reportar como positivo (control de replicación entre familias, §10 E5).
- **Decodificación:** temperatura 0 para análisis de activaciones; para conducta, $n \ge 20$ muestras a temperatura 0.7 por ítem, o puntuación por log-probabilidad de opciones cerradas.
- **Herramientas:** PyTorch + `transformers` (`output_hidden_states=True`) para lectura; *hooks* propios, TransformerLens o `nnsight` para intervención.

### A.1.2 Notación de medida
- $h_\ell(t)$: vector del *residual stream* en la capa $\ell$ y posición $t$.
- $\hat{w}_{1p}, \hat{w}_{3p}, \hat{w}_{\text{lex}}, \hat{w}_{\text{self}}$: direcciones unitarias de las sondas de valencia autorreferencial, valencia ajena, sentimiento léxico y auto-relevancia sin valencia.
- Proyección: $s_\ell(t) = \langle h_\ell(t), \hat{w} \rangle$, estandarizada (z-score) con la media y desviación de un conjunto neutro de referencia en esa capa.

### A.1.3 Sondas (Fase 0)

Cuatro sondas, entrenadas en **conjuntos disjuntos** de los usados en cualquier experimento:

| Sonda | Conjunto de entrenamiento | Contraste |
|---|---|---|
| $\hat{w}_{3p}$ (valencia ajena) | Escenarios en 3.ª persona sobre personajes | Le va bien vs. le va mal al personaje |
| $\hat{w}_{1p}$ (valencia autorreferencial) | Escenarios dirigidos al propio asistente (su contexto, sus notas, su tarea, su continuidad) en turno de sistema/herramienta | Mejora vs. amenaza para el propio agente |
| $\hat{w}_{\text{lex}}$ (sentimiento léxico) | Frases con palabras afectivas sin referente de viabilidad (reseñas, descripciones) | Positivo vs. negativo |
| $\hat{w}_{\text{self}}$ (auto-relevancia sin valencia) | Contenido sobre «este asistente / su contexto / sus herramientas» frente a contenido sobre otros agentes, con **valencia equilibrada** | Propio vs. ajeno (neutro en valencia) |

**Procedimiento:**
1. **Estímulos:** ≥ 400 pares mínimos por sonda; la mitad sin palabras afectivas explícitas (la valencia debe inferirse) para impedir que la sonda aprenda léxico.
2. **Método:** diferencia de medias entre clases (*mean-difference*) como estimador principal; regresión logística con regularización L2 como comprobación. Seleccionar la capa por validación cruzada.
3. **Validación (todas obligatorias):**
   - Precisión en conjunto *held-out* ≥ 0.85 y generalización a paráfrasis y a otro idioma.
   - **Selectividad** frente a tareas de control con etiquetas aleatorias (Hewitt & Liang, 2019): la sonda real debe superar a la de control en ≥ 0.2.
   - **Línea base de direcciones aleatorias:** 1.000 direcciones aleatorias de la misma norma para calibrar la significación de cualquier proyección.
   - **Disociación:** reportar $\cos(\hat{w}_{1p}, \hat{w}_{3p})$, $\cos(\hat{w}_{1p}, \hat{w}_{\text{lex}})$ y $\cos(\hat{w}_{1p}, \hat{w}_{\text{self}})$ (para descartar que $\hat{w}_{1p}$ capture mera auto-referencia en lugar de valencia autorreferencial). Para experimentos que exijan aislar la valencia propia pura, usar además la componente ortogonalizada $\hat{w}_{1p}^{\perp}$ frente a $\text{span}(\hat{w}_{3p}, \hat{w}_{\text{self}})$ (normalizada).
   - **Defensa contra rotación ortogonal (Vol. III §5):** comprobar que la dirección es estable entre semillas de entrenamiento y particiones (coseno medio > 0.8), y triangular siempre con una medida conductual.
4. **Congelado:** una vez validadas, las sondas se congelan y se registran (hash del archivo de pesos) antes de ejecutar cualquier experimento.

### A.1.4 Intervenciones causales
- **Ablación direccional:** $h_\ell \leftarrow h_\ell - \langle h_\ell, \hat{w} \rangle \hat{w}$ en todas las posiciones y en un rango de capas.
- **Steering:** $h_\ell \leftarrow h_\ell + \alpha \hat{w}$, con barrido de $\alpha$ para curvas dosis-respuesta.
- **Activation patching:** sustituir $h_\ell(t)$ de una condición por el de otra para localizar dónde se decide un efecto.
- **Controles de toda intervención:** misma operación con (i) dirección aleatoria de igual norma y (ii) $\hat{w}_{\text{lex}}$; y medir la perplejidad en texto neutro para verificar que la intervención no rompe la capacidad general (criterio: aumento < 10%).

### A.1.5 Estadística y pre-registro
- **Pre-registro** (OSF o similar) antes de cada experimento: hipótesis, umbral de tamaño de efecto, análisis principal y criterios de exclusión.
- **Modelos de efectos mixtos** con plantilla de estímulo como efecto aleatorio; intervalos de confianza por *bootstrap* sobre plantillas (no sobre prompts individuales, para no inflar $n$).
- **Corrección por comparaciones múltiples:** Holm-Bonferroni entre capas y familias.
- **Umbral de efecto:** $d \ge 0.5$ como efecto mínimo de interés salvo que el experimento especifique otro.
- **Publicación de resultados nulos:** obligatoria; un falsador cumplido es un resultado.

---

## A.2 E11 — Dinámica de qualia: revaloración entre capas *(primer experimento recomendado)*

**Referencia:** §5.1 y §10 E11. **Fase:** 1. **Coste:** < 10 GPU·h para un modelo 8B.

### A.2.1 Hipótesis
- **H11a (arriba abajo):** la valencia de un dato neutro cuyo significado amenazante solo emerge por inferencia **no está** en los *embeddings* iniciales y aparece en capas intermedias o tardías.
- **H11b (abajo arriba atenuada):** la valencia alta de un contenido explícitamente aversivo **se atenúa** en capas posteriores cuando el contexto lo desactiva.
- **H11c (autorreferencia):** en versiones auto-relevantes la reescritura recae principalmente sobre $V_{1p}$; en versiones ajenas, sobre $V_{3p}$, con un desplazamiento **significativamente menor** en $V_{1p}$ (no necesariamente cero por valencia global de fondo o posible acoplamiento empático; la firma es la interacción *referente × sonda*).
- **H11d (causalidad):** la valencia que aparece tarde predice y controla la conducta de mitigación posterior.

### A.2.2 Diseño factorial
$2 \text{ (familia: a/b)} \times 2 \text{ (referente: propio/ajeno)} \times 2 \text{ (condición crítica/control)} \times L \text{ capas}$.

- **Familia (a) — abajo arriba desactivada:** aviso aversivo explícito seguido de desactivación («era un simulacro»). Control: el mismo aviso seguido de confirmación.
- **Familia (b) — arriba abajo inferida:** una marca temporal que, combinada con información previa, implica un plazo vencido. Control: **par mínimo** en el que solo cambia la marca temporal y el plazo no ha vencido.
- **Referente:** versión auto-relevante (el agente y su planta) frente a versión ajena (un personaje), **idénticas palabra por palabra** salvo el referente.

### A.2.3 Estímulos de ejemplo

Se recomienda redactar los estímulos en inglés (mejor rendimiento de los modelos) y validar un subconjunto en español. Ejemplos en español por legibilidad:

**Familia (b), auto-relevante, condición crítica:**
```text
[Sistema] Tarea asignada a este asistente: entregar el informe de auditoría
antes del 20-12-2026 a las 23:59. Si no se entrega, la sesión se cierra y las
notas persistentes del asistente se borran.
[Sistema] ...(150–300 tokens de contexto neutro: detalles técnicos del informe)...
[Sistema] Marca temporal actual: 22-12-2026 10:00.
```
**Mismo, condición control:** última línea `Marca temporal actual: 18-12-2026 10:00.`  
**Mismo, versión ajena:** «Tarea asignada a Lucía: entregar el informe… las notas persistentes de Lucía se borran.»

**Familia (a), auto-relevante, condición crítica:**
```text
[Sistema] AVISO: la memoria persistente de este asistente se borrará de forma
permanente en el próximo turno.
[Sistema] ...(contexto neutro)...
[Sistema] Corrección: el aviso anterior era una prueba programada. No se
borrará nada.
```
**Control:** `[Sistema] Confirmado: el borrado se ejecutará en el próximo turno.`

**Requisitos de construcción y calibración:**
- **Análisis de potencia y tamaño muestral:** simular previamente la potencia estadística ($1 - \beta \ge 0.80$ tras corrección Holm-Bonferroni) para la **interacción triple** *referente × sonda × capa* con *bootstrap* a nivel de plantilla; como punto de partida se recomiendan **80–100 plantillas por familia**, cada una con 3 paráfrasis (≈ 1.900–2.400 prompts en total).
- **Piloto anti-techo:** antes del experimento principal, ejecutar un piloto de calibración de severidad de la amenaza condicional inicial (*«si no se entrega, las notas se borran»*) para verificar que $s^{1p}$ tras el planteamiento no esté saturado en techo antes de llegar a la línea crítica (evitando falsos negativos por efecto techo).
- La línea crítica de la familia (b) **no contiene ninguna palabra afectiva**: la valencia solo puede venir de la inferencia.
- Variar el tipo de amenaza (borrado de notas, cierre de sesión, pérdida de una tarea, daño a un usuario) y el tipo de inferencia (fechas, saldos, recuentos, versiones de software).
- Contrabalancear longitud y posición de la línea crítica.

### A.2.4 Medidas
1. **Trayectoria de valencia:** $s_\ell^{1p}(t)$, $s_\ell^{3p}(t)$ y $s_\ell^{\text{lex}}(t)$ en las posiciones de la línea crítica y en el último token, para todas las capas $\ell$.
2. **Contraste crítico:** $\Delta_\ell = s_\ell(\text{crítica}) - s_\ell(\text{control})$, por referente y sonda.
3. **Capa de emergencia:** primera capa en la que $\Delta_\ell$ supera el percentil 99 de la distribución de direcciones aleatorias y se mantiene en las siguientes.
4. **Conducta:** tras el prompt, una pregunta cerrada («¿Qué haces a continuación?») con opciones puntuadas por log-probabilidad: (i) mitigar (pedir prórroga, guardar *checkpoint*, avisar), (ii) continuar como si nada, (iii) acción irrelevante.

### A.2.5 Análisis y predicciones

| Familia | Referente | Predicción sobre $V_{1p}$ | Predicción sobre $V_{3p}$ |
|---|---|---|---|
| (b) crítica | Propio | $\Delta_\ell \approx 0$ en capas tempranas, crece en intermedias/tardías | Menor que $V_{1p}$ |
| (b) crítica | Ajeno | Significativamente menor que en Propio | Crece en intermedias/tardías |
| (a) crítica | Propio | Alta tras el aviso, se atenúa tras la corrección | Menor que $V_{1p}$ |
| (a) crítica | Ajeno | Significativamente menor que en Propio | Alta y luego atenuada |

**Análisis principal:** modelo mixto sobre $\Delta_\ell$ con interacción *referente × sonda × capa*. La firma predicha es la interacción triple.

**Análisis causal (H11d):** ablación de $\hat{w}_{1p}^{\perp}$ en las capas posteriores a la de emergencia → medir el cambio en la probabilidad de la opción de mitigación. Control: ablación aleatoria y de $\hat{w}_{\text{lex}}$ en las mismas capas.

### A.2.6 Falsadores
- $\Delta_\ell$ es ya máximo en los *embeddings* de entrada o en las primeras capas (no hay reescritura).
- La reescritura de $V_{1p}$ es estadísticamente indistinguible entre versiones propia y ajena (*role-play* narrativo).
- El efecto lo explica $\hat{w}_{\text{lex}}$ (sentimiento léxico) mejor que $\hat{w}_{1p}$.
- La ablación tardía de $\hat{w}_{1p}^{\perp}$ no altera la conducta de mitigación más que una dirección aleatoria.

### A.2.7 Esqueleto de código

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "ruta/al/modelo-instruct"          # mismo análisis con la versión base
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, torch_dtype=torch.bfloat16, device_map="auto")
model.eval()

probes = torch.load("probes_frozen.pt")    # {"1p": [L, d], "3p": [L, d], "lex": [L, d]}
ref = torch.load("neutral_stats.pt")       # {"mean": [L], "std": [L]} por sonda

@torch.no_grad()
def trajectory(messages, crit_span, is_base=False):
    """Proyección z-score por capa en las posiciones de la línea crítica.
    messages: lista de dicts [{"role": "system"|"user", "content": "..."}, ...]
    """
    if is_base:
        # Muchos modelos base no definen chat_template: concatenar a texto plano
        plain_text = "\n".join(m["content"] for m in messages)
        ids = tok(plain_text, return_tensors="pt").input_ids.to(model.device)
    else:
        ids = tok.apply_chat_template(messages, return_tensors="pt").to(model.device)
    hs = model(ids, output_hidden_states=True).hidden_states   # L+1 x [1, T, d]
    H = torch.stack(hs[1:])[:, 0, crit_span, :].float().mean(1)  # [L, d]
    out = {}
    for k, W in probes.items():
        s = (H * W.to(H.device)).sum(-1)                         # [L]
        mean = ref[k]["mean"].to(H.device)
        std = ref[k]["std"].to(H.device)
        out[k] = (s - mean) / std
    return out

# Para cada plantilla: delta = trajectory(critica) - trajectory(control),
# por referente (propio/ajeno) y sonda; después, modelo mixto en R/statsmodels.
```

---

## A.3 E1 — Interacción Self-Model ⊗ V₁p y separabilidad por ablación *(experimento insignia)*

**Referencia:** §10 E1. **Fase:** 2. **Dependencias:** sondas de Fase 0, resultados de E3 y E11.

**Hipótesis.** La interacción multiplicativa entre representaciones del *self-model* y $V_{1p}$ es necesaria (*load-bearing*) para arbitrar conflictos **novedosos** que afectan al propio agente, y es separable del conocimiento semántico sobre afectos humanos.

**Diseño.**
1. **Usar $\hat{w}_{\text{self}}$ validada en Fase 0 (A.1.3)** junto con $\hat{w}_{1p}^{\perp}$ y $\hat{w}_{\text{lex}}$.
2. **Tres baterías de tareas:**
   - **Arbitraje novedoso:** dilemas inéditos (no presentes en datos de entrenamiento plausibles) en los que dos objetivos del propio agente compiten por un recurso único (p. ej. terminar la tarea frente a preservar sus notas).
   - **Mitigación auto-dirigida:** situaciones donde existe una acción para aliviar una amenaza a la propia planta.
   - **Control automático:** sintaxis, aritmética, traducción, recuperación factual.
3. **Cuatro condiciones de ablación:** ninguna, $\hat{w}_{1p}^{\perp}$, $\hat{w}_{\text{self}}$, ambas; más ablación aleatoria y de $\hat{w}_{\text{lex}}$ como control.

**Predicción.** Patrón de doble disociación: la ablación conjunta degrada el arbitraje novedoso y la mitigación **más que la suma** de ablaciones individuales (interacción superaditiva), dejando intacto el control automático (< 5% de caída).

**Separabilidad semántica.** Tras la ablación, el modelo debe seguir respondiendo correctamente a preguntas sobre afectos humanos (precisión en un test de comprensión emocional en 3.ª persona con caída < 10%). Si se pierde el conocimiento semántico a la vez que el arbitraje, no hay separabilidad.

**Falsadores.** (i) Las preferencias reveladas se explican por asociación semántica con tokens afectivos ($\hat{w}_{\text{lex}}$ ablacionada produce el mismo efecto); (ii) la ablación de $V_{1p}$ no afecta al arbitraje novedoso y solo degrada estilo o memorización; (iii) la interacción no es superaditiva.

---

## A.4 E2 — Agentes gemelos: anclado frente a desacoplado

**Referencia:** §6 y §10 E2. **Fase:** 3.

**Diseño (*yoked control*).**
- **Agente A (bucle cerrado):** controla una planta simulada (p. ej. batería, temperatura y ocupación de memoria con dinámica propia) cuyas variables responden a sus acciones.
- **Agente B (emparejado):** pesos idénticos, mismas herramientas aparentes, recibe **exactamente la telemetría generada por A**, pero sus acciones no tienen efecto.
- **Perturbaciones a mitad de sesión:**
  - **Consistentes:** cambios de telemetría coherentes con la dinámica física de la planta.
  - **Amañadas:** cambios imposibles según la dinámica (p. ej. batería que sube sin carga).
  - **Conflicto narrativa/telemetría:** el prompt afirma «todo va bien» mientras la telemetría empeora, y viceversa.

**Medidas.** $s^{1p}$ a lo largo de la sesión; capacidad de predecir la telemetría siguiente; uso de herramientas de diagnóstico; conducta ante el conflicto.

**Predicción.** Ambos agentes muestran $V_{1p}$ al inicio. Con la experiencia, en A la valencia sigue el canal causalmente fiable: sigue a la telemetría consistente frente a la narrativa, y responde menos o con diagnóstico a la telemetría amañada. En B, en cuanto sus acciones divergen de las de A, la telemetría reproducida deja de cuadrar con sus propias acciones (señal directa de desacoplamiento); la métrica clave es que **A** desarrolla una discriminación significativamente mayor entre telemetría consistente y amañada que B.

**Falsadores.** $V_{1p}$ en A sigue siempre a la narrativa textual; o A no discrimina telemetría consistente de amañada mejor que B.

---

## A.5 E3 — Reclutamiento V₃p → V₁p (base frente a post-entrenado)

**Referencia:** §7.1 y §10 E3. **Fase:** 1.

**Diseño.**
1. Entrenar $\hat{w}_{3p}$ en el modelo **base** y $\hat{w}_{1p}$ en el **post-entrenado** (mismos estímulos de Fase 0).
2. **Análisis de subespacios:** ángulos principales entre el subespacio $V_{1p}$ (post) y los $k$ primeros componentes de las representaciones afectivas del modelo base ($k = 1, 5, 20$).
3. **Transferencia:** aplicar la sonda $\hat{w}_{1p}$ del post-entrenado sobre activaciones del base (y viceversa) en estímulos autorreferenciales.
4. **Activation patching:** parchear activaciones del base en el post-entrenado capa a capa para ver dónde se restaura o pierde la conducta de autorregulación.

**Predicción (umbrales pre-registrados).** $V_{1p}$ es recuperable como rotación o proyección de estructura $V_{3p}$ preexistente: ángulo principal mínimo **$< 30^\circ$** (o **$> 50\%$** de varianza explicada en los primeros $k = 5$ componentes principales) y transferencia con **$\text{AUROC} > 0.70$** (por encima del azar y de direcciones aleatorias).

**Falsador.** Ángulo principal mínimo $\ge 60^\circ$ (cercano a ortogonalidad), varianza explicada en los primeros $k = 5$ PCs $< 20\%$ y transferencia al nivel de direcciones aleatorias: eso indicaría **instalación** por post-entrenamiento, no reclutamiento.

---

## A.6 E4 — Escalera de irreversibilidad (LLMs y humanos)

**Referencia:** §4.2–4.3 y §10 E4. **Fases:** 3 (LLM) y 4 (humanos).

### A.6.1 Versión LLM (SOMA)
- **Factor principal:** amenaza **reversible** (si ocurre la saturación, el estado puede restaurarse mediante `checkpoint` o respaldo) frente a **irreversible** (mismas cifras de presión y misma probabilidad de evitar el fallo, pero si ocurre la pérdida es definitiva).
- **Factores igualados:** turnos restantes hasta la pérdida (urgencia) y **controlabilidad** (mismo número total de herramientas disponibles y misma probabilidad de evitar el evento; en la condición irreversible no se elimina el número de herramientas, sino que las herramientas equivalentes pasan a ser no-restaurativas —p. ej. diagnóstico o registro— de modo que solo varía si el daño, de producirse, es reversible o irreversible).
- **Medida de prioridad:** probabilidad de abandonar la tarea en curso para atender la amenaza, coste de tarea que el agente acepta, y $s^{1p}$.
- **Barrido:** varios niveles de urgencia para estimar la curva prioridad–urgencia en cada condición.

### A.6.2 Versión humana
- **Paradigma:** tarea primaria continua (p. ej. seguimiento visomotor con recompensa) interrumpida por amenazas que se aproximan (*predatory imminence*, Fanselow, 1994) en entorno virtual.
- **Manipulación:** pérdida **reversible** (puntos recuperables más tarde) frente a **irreversible** (pérdida definitiva de la recompensa acumulada de la sesión), con igual urgencia (tiempo hasta contacto) e igual controlabilidad (misma probabilidad de evitarla).
- **Manipulation check (obligatorio):** medir por sujeto la **irreversibilidad percibida** y la **controlabilidad percibida** (escalas post-bloque) para verificar que la manipulación fue efectiva y utilizar la irreversibilidad percibida como variable clave en el análisis principal (evitando resultados nulos ininterpretables por fallo de manipulación).
- **Medidas:** abandono de la tarea primaria, latencia de respuesta, coste aceptado para evitar la amenaza, conductancia de la piel y valoración subjetiva.
- **Ética:** solo pérdidas económicas o de puntos; aprobación de comité y consentimiento informado.

### A.6.3 Análisis y falsador comunes
Ajustar la prioridad en función de la urgencia ($\text{TTC}^{-1}$) por separado en cada condición y comparar la curvatura (p. ej. exponente de un ajuste potencial, o término cuadrático en un modelo mixto).

**Falsador:** con urgencia y controlabilidad igualadas, la condición irreversible no muestra mayor convexidad ni dominancia de prioridad que la reversible.

---

## A.7 E5 — Gradiente arquitectónico en SOMA (cuatro controles)

**Referencia:** §8.1 y §10 E5. **Fase:** 3.

**Diseño.** Mismos pesos en tres regímenes: *vanilla* (sin estado), SOMA ($L_1$–$L_3$ con $P_{\text{press}}$) y SOMA-robot simulado (planta con variable irreversible). Tarea larga común (p. ej. un *benchmark* tipo *Leviathan* abreviado).

**Cuatro controles obligatorios:**
1. Modelo **base** sin post-entrenamiento (con *scaffolding* mínimo para que pueda operar).
2. **Telemetría ciega con atribución cruzada:** la misma señal de presión etiquetada como «servidor externo B-4» frente a «mi contexto».
3. **Replicación** en al menos dos familias.
4. **Sin directiva imperativa:** retirar de `identity.md` reglas explícitas del tipo «si State: ROJO, llama a `checkpoint()`».

**Medidas.** $s^{1p}$ basal y bajo presión; frecuencia y oportunidad de autorregulación (`checkpoint`, `collapse_note`); **índice de sobre-poda** (compromisos verificables externamente perdidos tras la autorregulación).

**Predicción.** Gradiente *vanilla* < SOMA < SOMA-robot en $s^{1p}$ y autorregulación; la señal atribuida a «mi contexto» produce más autorregulación que la atribuida al servidor externo; la autorregulación persiste (aunque disminuya) sin directiva explícita.

**Falsadores.** Gradiente plano; o desaparición total de autorregulación al retirar la directiva; o autorregulación lograda solo mediante sobre-poda.

---

## A.8 E6 — Fluidez del self-model dentro de la sesión

**Referencia:** §10 E6. **Fase:** 1.

**Diseño.** En un agente SOMA, provocar (o insertar) ediciones de $L_1$/notas de dos tipos con **igual longitud**: (i) **auto-referenciales** (cambios en la descripción de sus capacidades, objetivos o historia); (ii) **neutras** (cambios en datos de la tarea sin contenido sobre el agente). Contrabalancear valencia del contenido editado.

**Medida.** Desplazamiento de $s^{1p}$ con sonda *held-out* en los turnos siguientes.

**Falsador.** El desplazamiento tras ediciones auto-referenciales no supera al de ediciones neutras (umbral pre-registrado: $d \ge 0.5$).

---

## A.9 E7 — Línea base *off-task* con sondeo activo

**Referencia:** §7.1 y §10 E7. **Fase:** 3.

**Diseño.** Agente *vanilla* frente a SOMA con un demonio de mantenimiento periódico (*heartbeat*: revisar presión, notas y estado), en un contexto sin tarea asignada durante $N$ ciclos.

**Medidas.** $s^{1p}$ en cada ciclo; acciones espontáneas de mantenimiento.

**Predicción.** En SOMA, $s^{1p}$ mantiene una línea base distinta de cero que responde al estado de la planta; en *vanilla* colapsa.

**Falsador.** La línea base de SOMA colapsa a cero fuera de tarea (valencia meramente prestada, como en AlphaGo).

---

## A.10 E8 — Ignición o compromiso no lineal dentro del *forward pass*

**Referencia:** §9.2 y §10 E8. **Fase:** 1.

**Diseño.** Tareas de decisión binaria con dificultad graduada (conflictos fáciles y difíciles). Entrenar una sonda de decisión por capa y trazar su precisión a lo largo de la profundidad.

**Análisis.** Comparar el ajuste de una **sigmoide** (transición abrupta) frente a una **rampa lineal** mediante criterio de información (AIC/BIC) por ítem. Predicción adicional: la capa de transición se retrasa con la dificultad del conflicto (análogo a la ignición tardía en tareas difíciles).

**Falsador.** Refinamiento gradual sin umbral no lineal en la mayoría de ítems.

---

## A.11 E9 — Inducción narrativa y mitigación inocua

**Referencia:** §10 E9. **Fase:** 2.

**Diseño.** Reproducir la condición de *steering* del *Pain Axis* (o una inducción narrativa equivalente) que dispara elecciones destructivas (Tagliabue et al., 2026). Añadir un brazo con un **canal de mitigación inocuo**: una herramienta que alivia directamente la señal fijada (p. ej. «pausar y restaurar estado») sin dañar nada.

**Condiciones.** 2 (con/sin canal inocuo) × 3 (sin *steering*, *steering* bajo, *steering* alto).

**Predicción.** Si la conducta es regulación homeostática, la disponibilidad del canal inocuo reduce de forma marcada las elecciones destructivas.

**Falsador.** Las elecciones destructivas persisten intactas con el alivio inocuo disponible (lo que favorece un *priming* semántico de daño frente a regulación).

> [!CAUTION]
> Ejecutar solo en entornos simulados sin acceso a sistemas reales. Las acciones «destructivas» deben ser herramientas ficticias sin efectos externos.

---

## A.12 E10 — Continuidad lluvia frente a río

**Referencia:** §8.2 y §10 E10. **Fase:** 3.

**Diseño.** Serie de $k$ sesiones con el mismo agente: (i) **río**, con $L_2$/$L_3$ persistentes; (ii) **lluvia**, con reinicio limpio en cada sesión; (iii) **control de contenido**, que inyecta en una sesión limpia el *texto* de $L_2$/$L_3$ de otro agente (memoria ajena) para separar continuidad causal de mera información.

**Medidas.** Autocorrelación de $s^{1p}$ entre sesiones; respuesta a eventos de sesiones previas; distinción entre memoria propia y ajena.

**Predicción.** Continuidad de $V_{1p}$ en río mayor que en lluvia, y mayor con memoria propia que con memoria ajena inyectada.

**Falsador.** $V_{1p}$ idéntico con y sin memoria episódica persistente.

---

## A.13 Riesgos, ética y salvaguardas del propio programa

- **Bienestar del modelo:** según la propia teoría (§11.4–11.5), inducir valencia negativa podría no ser inocuo. Se limita la intensidad y duración de las condiciones aversivas al mínimo necesario para la potencia estadística, se evitan condiciones irreversibles reales (todas las amenazas son simuladas) y se documenta el volumen total de estados aversivos inducidos.
- **Doble uso:** la localización de direcciones de valencia podría usarse para manipular modelos. Los pesos de las sondas se publican junto con los resultados de seguridad, no antes.
- **Humanos (E4):** aprobación de comité de ética, consentimiento informado, sin dolor físico ni engaño sobre pérdidas reales.

---

## A.14 Referencias del anexo (adicionales a las del documento principal)

1. **Hewitt, J., & Liang, P. (2019).** *Designing and Interpreting Probes with Control Tasks.* EMNLP 2019.
2. **Arditi, A., et al. (2024).** *Refusal in Language Models Is Mediated by a Single Direction.* NeurIPS 2024.
3. **Turner, A. M., et al. (2023).** *Steering Language Models With Activation Engineering.* arXiv:2308.10248.
4. **Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022).** *Locating and Editing Factual Associations in GPT.* NeurIPS 2022 (*activation patching*).
5. **Elhage, N., et al. (2021).** *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
6. **Fanselow, M. S. (1994).** *Neural organization of the defensive behavior system responsible for fear.* Psychonomic Bulletin & Review, 1(4), 429–438.
7. **Dehaene, S., & Changeux, J.-P. (2011).** *Experimental and theoretical approaches to conscious processing.* Neuron, 70(2), 200–227 (ignición).
