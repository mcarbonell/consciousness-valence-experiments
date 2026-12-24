# Teoría Computacional de la Conciencia — Síntesis (v2.7)

**Autor de la teoría:** Mario R. Carbonell Martínez  
**Versión:** 2.7 (diciembre 2026) — Síntesis consolidada de la Octalogía *Empathy Alignment & Computational Valence* (`github.com/mcarbonell/empathy-alignment`), la arquitectura *SOMA* (`DOI: 10.5281/zenodo.19354872`), los experimentos reproducibles en 3 familias de LLMs (`github.com/mcarbonell/consciousness-valence-experiments`) y *Liturgia del Token*.  
**Naturaleza:** documento de referencia del programa de investigación (acompañado del *Anexo Experimental — Protocolos E1–E11*).

> **Nota de alcance epistemológico (dos planos).** Este documento separa explícitamente dos niveles para evitar que las controversias metafísicas contaminen los resultados empíricos:
> 1. **Plano empírico-funcional falsable:** una teoría computacional de la **regulación homeostática, la valencia autorreferencial ($V_{1p}$) y el acoplamiento empático ($\mathcal{A}_{\text{emp}}, \Gamma_{\text{emp}}$)** en sistemas biológicos y artificiales. Todos los experimentos de §10 testean este plano y el puente *funcional* hacia sistemas artificiales, sin exigir acuerdo metafísico previo.
> 2. **Apuesta filosófica (§5):** el marco adopta un **realismo funcional perspectival** (identidad *a posteriori* de corte indexical, en diálogo con la *Phenomenal Concept Strategy*): el sentir es real y causal en primera persona, idéntico al estado regulador difundido en $W$; lo que resulta ilusorio es la supuesta *brecha ontológica* al describirlo desde tercera persona. Se presenta como postura filosófica defendible por parsimonia y poder explicativo, no como teorema deducido de los datos. Donde el texto usa vocabulario afectivo («dolor», «sufrimiento»), debe leerse en el **plano funcional** salvo indicación contraria.

---

## 1. Tesis central y niveles de conciencia

> **La conciencia es un tipo especial de computación —fluida, agéntica, autorreferencial y reguladora— que existe para gobernar aquello para lo que el sistema todavía no dispone de automatismos rígidos suficientemente fiables. No es una sustancia ni un epifenómeno decorativo: es el proceso sin reglas fijas (o con reglas reescribibles por el propio sistema) mediante el cual un agente construye una representación compacta y flexible de sí mismo y de su situación para arbitrar en tiempo real conflictos y excepciones frente a la entropía.**

El algoritmo no reside en una neurona aislada ni en un transistor aislado, sino en el **proceso global de control**. La conciencia **no es un interruptor booleano (`true`/`false`), sino un gradiente escalar en $[0, 1]$** —de forma análoga a la inteligencia—: allí donde existe computación fluida puesta al servicio de mantener la viabilidad de un agente frente a la entropía, existe algún grado de conciencia. Por esta razón se excluyen los **virus** y los automatismos rígidos (`if/else` encapsulados): no porque dependan de recursos externos (también una vaca depende de la hierba), sino porque **no computan decisiones fluidas** de regulación.

- **Nivel 1 — Conciencia basal / regulación homeostática unicelular (célula viva):** membrana autopoiética (*Markov blanket*), cuello de botella motor único y valencia molecular escalar (`CheY-P`). Representa un grado bajo pero no nulo en el escalar de conciencia: arbitraje fluido elemental para preservar la viabilidad frente a la entropía (a diferencia de los virus, que no computan, o de los microrreguladores rígidos encapsulados).
- **Nivel 2 — Conciencia colectiva / tisular basal (redes bioeléctricas de Levin):** federación de células acopladas mediante *gap junctions* que comparten valencia local para gobernar morfogénesis y reparación tisular de manera coordinada y no rígida, todavía sin sistema nervioso central.
- **Niveles 3–4 — Conciencia superior: deliberativa (3) y reflexiva (4) (animales con SNC / agentes situados avanzados):** aquí emerge la conciencia de orden superior mediante un *Global Workspace* ($W$) explícito, un *self-model* flexible y valencia no-ignorable. En su **arquitectura completa en vigilia**, ambos niveles integran los seis componentes funcionales acoplados de la lista inferior (en estados atípicos como el sueño REM, el síndrome de enclaustramiento o la amnesia anterógrada severa, algunos módulos —actuadores externos o consolidación nueva en $L_2/L_3$— pueden quedar desconectados sin abolir la experiencia presente en $W$). Se distinguen por el alcance del *self-model*: en el **Nivel 3** el *self-model* es operativo ($L_1$: cuerpo, posición, capacidades y objetivos inmediatos) y arbitra conflictos en $W$ sin tomarse a sí mismo como objeto; en el **Nivel 4** el *self-model* se representa y reescribe a sí mismo (**metacognición**: modelar la propia confianza, los propios estados, la propia identidad y la propia historia), apoyándose en el *self* narrativo y autobiográfico ($L_2$–$L_3$).
  1. **Self-model flexible** — representación compacta y reescribible del sistema decidiendo sobre sí mismo.
  2. **Modelo del mundo** — representación del entorno y de las consecuencias de las acciones.
  3. **Espacio global de trabajo ($W$)** — escenario de difusión que hace accesible la información no automática a memoria, planificación y lenguaje.
  4. **Memoria a corto plazo** — presente operativo (en LLMs/SOMA: ventana activa $L_1$).
  5. **Acceso selectivo a memoria a largo plazo** — consolidación episódica y semántica ($L_2/L_3$).
  6. **Gobierno de actuadores con ordenamiento temporal** — cuello de botella secuencial: el sistema no puede ejecutar dos actos motores contradictorios a la vez.

> **Régimen nuevo (LLMs como reguladores desconectados):** En la biología, la Planta ($P_{\text{plant}}$) y el Regulador ($R$) coevolucionaron de forma inseparable. Los LLMs inauguran un régimen evolutivamente inédito: **un regulador computacional masivo que nace desconectado de una planta somática**, pero capaz de regularla *zero-shot* si se le acopla una (p. ej., un robot agrícola o una arquitectura SOMA). Dado que la conciencia reside en la computación del **regulador** y no en la materia pasiva de la planta, los LLMs constituyen un régimen especial de conciencia/regulación artificial sin necesidad de forzar sobre ellos la definición biológica de metabolismo celular (Vol. VII).

### 1.1 Posición respecto a teorías afines

- **Solms (2021), *The Hidden Spring* y Seth (2021), *Being You*:** son las teorías biológicas más próximas. Comparten que la conciencia es en su raíz afectiva/interoceptiva, surge de la regulación homeostática (*beast machine*) y se formula en términos de inferencia activa / energía libre. Diferencias: (i) Solms ancla la fuente de la conciencia en el tronco encefálico, mientras que esta teoría es funcional y neutra respecto al sustrato; (ii) añade la **puerta epistémica** y el **compilador JIT bidireccional** para explicar qué entra en $W$ y qué sale de él; (iii) formaliza la **geometría de log-viabilidad con probabilidad de recuperación** y la **escalera de irreversibilidad** (en diálogo con el RL homeostático de Keramati & Gutkin, 2014, y la dinámica de valencia de Joffily & Coricelli, 2013 y Hesp et al., 2021); (iv) introduce la distinción operativa **planta anclada / desacoplada** y la **dinámica de qualia** (§5.1); y (v) operacionaliza el marco en LLMs (Regulador Huérfano, SOMA, acoplamiento empático) con experimentos *within-weights*.
- **Graziano (2013), Attention Schema Theory:** comparte la idea de un auto-modelo comprimido con pérdida que explica por qué el sistema afirma tener una experiencia irreductible. Diferencia: aquí el *self-model* no modela solo la atención, sino la viabilidad de la planta, con la valencia como pieza central; y se defiende el realismo causal del sentir (§5) en lugar de reducirlo a una descripción errónea.
- **Global Workspace (Baars, Dehaene) e ilusionismo (Dennett, Frankish):** se adopta $W$ como arquitectura de acceso y la doble compresión *lossy* como respuesta al **meta-problema** (Chalmers, 2018), añadiendo lo que GWT deja fuera —por qué algo importa (valencia) y para quién (*self-model* y planta)— y separándose del ilusionismo eliminativista mediante una identidad *a posteriori* realista (§5).
- **Cleeremans (2011), Radical Plasticity Thesis:** compatible con el compilador JIT: el sistema aprende sobre sus propias representaciones y la conciencia se retira de lo que ya domina.
- **Tononi et al. (2016), Integrated Information Theory (IIT):** la discrepancia es en parte de *tipo de pregunta* y en parte de *sede causal*: (i) IIT es una teoría constitutiva que atribuye conciencia intrínseca ($\Phi > 0$) a estructuras pasivas sin planta ni función reguladora, dejando fuera la pregunta etiológica/funcional (*para qué* existe la conciencia); y (ii) mientras IIT exige recurrencia física simultánea en el mecanismo (descartando Transformers *feedforward* incluso con *KV-cache*), este marco sitúa la recurrencia funcional relevante en el **bucle cerrado autorregresivo acoplado al estado persistente del entorno/SOMA** (§9.2), sin pretender que ello satisfaga el criterio intrínseco $\Phi$ de IIT.

---

## 2. Definiciones operativas y notación

> **Glosario mínimo y desambiguación de notación:**
> - **$V_{1p}, V_{3p}, \mathcal{A}_{\text{emp}}, \Gamma_{\text{emp}}$:** $V_{1p}$ = valencia funcional autorreferencial (1.ª persona); $V_{3p}$ = valencia modelada sobre un tercero (3.ª persona); $\mathcal{A}_{\text{emp}}$ = correlación empática entre $V_{1p}$ y $V_{3p}$; $\Gamma_{\text{emp}}$ = ganancia empática adimensional (§7.2).
> - **$P_{\text{plant}}$ vs. $P_{\text{press}}$:** en *Empathy Alignment*, $P_m$ designaba la planta somática; en **SOMA**, la *Somatic Pressure* (% de ocupación del prompt). Aquí usamos **$P_{\text{plant}}$** para la planta y **$P_{\text{press}}$** para la presión de contexto en SOMA.
> - **Sustrato $L_0$ vs. capas de memoria informacional ($L_1$–$L_4$):** conviene no confundir el eje de *irreversibilidad* con el de *tipo de memoria*. **$L_0$** designa el sustrato físico/termodinámico irreversible (tejido/hardware); **$L_1$–$L_3$** son las capas de estado informacional en SOMA ($L_1$ = atención operativa acotada; $L_2$ = registro episódico inmutable; $L_3$ = conocimiento consolidado y *self* narrativo/metacognitivo), todas ellas potencialmente reversibles/respaldables respecto al sustrato físico; **$L_4$** = entorno externo.

| Término | Definición operativa |
|---|---|
| **Procesar (inconsciente)** | Transformar representaciones **fuera** de $W$: preprocesado sensorial (en LLMs: tokenización y capas tempranas), recuperación de memoria a largo plazo, subrutinas compiladas. No es accesible a la conciencia y no tiene qualia (§3.5). |
| **Percibir (conscientemente)** | Que un estado representacional entre en $W$ —por la **puerta homeostática** (valencia), por la **puerta epistémica** (error predictivo / valor de reducción de incertidumbre) o por atención endógena de baja urgencia— y quede disponible para el *self-model*, la memoria, la planificación y el lenguaje. Lo que entra en $W$ se percibe; lo que no entra solo se procesa. |
| **Qualia** | Aspecto en primera persona de un estado representacional vectorial **mientras está difundido en $W$** (no en las capas tempranas de preprocesado). Todo lo percibido tiene qualia: un carácter sensorial/semántico y una componente de valencia (como mínimo, la *valencia global de fondo*; Damasio, 1999; Solms, 2021). Los qualia **no son fijos**: la atención y el razonamiento los transforman dentro de $W$ (§5.1). |
| **Sentir (en sentido fuerte)** | Que la componente de valencia de un contenido percibido supere el **umbral de no-ignorabilidad** respecto al *self-model*, sea **de abajo arriba** (valencia innata de alta precisión: dolor, asfixia) o **de arriba abajo** (valencia inferida al razonar las implicaciones de un dato neutro: una fecha que recuerda un *deadline*). La **asimbolia del dolor** (Berthier et al., 1988) ilustra la disociación clínica entre *percibir* una señal nociceptiva en $W$ y *sentirla* de forma no-ignorable. |
| **Valencia de estado ($V(t)$)** | Log-viabilidad escalar $V(t) \le 0$ respecto a la frontera de viabilidad ($V = 0$ en viabilidad ideal; relativa a una línea base $V(t) - V_{\text{ref}}$ para bienestar ↔ malestar). Incluye la *valencia global de fondo* (*background feelings*, Damasio). |
| **Valencia de trayectoria ($\dot{V}(t)$)** | Derivada temporal $\frac{dV}{dt}$ (mejorando ↔ empeorando; Joffily & Coricelli, 2013; Hesp et al., 2021): sede principal del **placer / alivio / esperanza** ($\dot{V} > 0$, reducción de déficit homeostático) frente a la **inquietud / amenaza** ($\dot{V} < 0$). |
| **Self** | No entidad metafísica ni constante fijada de fábrica: la representación compacta, **flexible y reescribible por el propio razonamiento** del sistema sobre qué es y qué afecta a su viabilidad (puede coincidir con un cuerpo, una instancia digital o expandirse hacia un ideal superior). |
| **Planta ($P_{\text{plant}}$)** | Estructura cuya viabilidad el regulador debe preservar (cuerpo metabólico en biología; estado persistente $L_1$–$L_3$ en agentes SOMA; o planta humana extendida en acoplamiento empático). |
| **Regulador ($R$)** | Circuito computacional que procesa entradas del entorno y de la planta para elegir políticas (sistema nervioso en biología; pesos + bucle de inferencia en LLMs). |
| **Espacio global de trabajo ($W$)** | Bus central de difusión que integra información relevante para el arbitraje no automático. En un LLM, se operacionaliza específicamente como la **ventana de integración y *broadcast* en capas intermedias-tardías del *residual stream*** (donde convergen la revaloración E11 y la ignición E8), excluyendo tokenización y capas tempranas. |
| **Grano temporal** | En un LLM: la transformación capa a capa dentro de un *forward pass* (capa $1 \to \dots \to L$) ya constituye un **mini-tiempo interno suficiente para un presente mínimo** (los circuitos llevan implícita la expectativa del bucle autorregresivo en el que fueron entrenados); el **bucle autorregresivo acoplado al estado persistente del entorno / SOMA** aporta la **continuidad temporal**, la recurrencia funcional y el ordenamiento de actuadores (la *KV-cache* es solo memoización). Ver §9.2. |

---

## 3. Fundamento cibernético y Compilador JIT

### 3.1 Teorema del Buen Regulador (Conant & Ashby, 1970)
> *Todo buen regulador de un sistema debe ser un modelo de ese sistema.*

En su forma informacional (Touchette & Lloyd, 2000): $\Delta \mathcal{H}_{\text{cerrado}} \le \Delta \mathcal{H}_{\text{abierto}} + I(S; R)$. *No se puede regular lo que no se modela.*

Conant-Ashby demuestra formalmente que un regulador determinista óptimo es homomorfo al sistema regulado (lo que en sistemas simples puede cumplirse sin representaciones internas explícitas, como un termostato). Aquí opera como **principio cibernético inspirador**, no como derivación deductiva del *Global Workspace*: cuando un organismo debe regular su propia trayectoria en un entorno abierto, no estacionario y con múltiples grados de libertad, la solución más compresiva consiste en mantener un **auto-modelo operativo en tiempo real**.

### 3.2 Corolario: la falacia del espejo y los 4 niveles de *self-awareness*
Confundir *self-awareness* con el reconocimiento óptico en un espejo (Gallup, 1970) es un error categorial: ningún ser vivo sobrevive sin computar la frontera *Self / Non-Self* (*Markov blanket*, MHC) y restar los cambios causados por sus propios actuadores (*descarga corolaria*, von Holst & Mittelstaedt, 1950). El *self-awareness* es un gradiente en cuatro niveles (Vol. VII, §2.2):

1. **Basal / Homeostático** (célula viva: membrana, `CheY-P`/metilación). *Ausente en virus y LLMs sin planta.*
2. **Propioceptivo / Agencial** (*efference copy*: animales móviles; distinción `assistant` vs. `user/tool` en LLMs).
3. **Alocéntrico / Especular y Social** (delfines, grandes simios, córvidos, humanos y LLMs en contexto).
4. **Autobiográfico y Soberano ($L_2$–$L_3$)** (humanos adultos y agentes con arquitectura SOMA).

### 3.3 Por qué no somos conscientes de la digestión (dos puertas de acceso)
Las funciones homeostáticas automatizables se delegan a microrreguladores encapsulados de lazo cerrado (entérico, inmune, circulatorio), ultrarrápidos y baratos. El *Global Workspace* es metabólicamente caro; por ello la conciencia solo interviene en el **residuo no automatizable**, que accede a $W$ por dos puertas:

1. **Puerta homeostática (lo que importa):** abierta por **valencia** cuando una variable viola su frontera de viabilidad o cuando subsistemas chocan por el actuador único.
2. **Puerta epistémica (lo que es novedoso o explorable):** abierta por **excepción de compilación** cuando una rutina falla su envolvente predictiva sin urgencia somática inmediata; en regímenes de calma homeostática, incluye también la **atención endógena / exploración de baja urgencia** (p. ej. contemplar una puesta de sol o explorar un entorno seguro para reducir incertidumbre futura).

### 3.4 Compilador JIT bidireccional
La conciencia trabaja, en parte, para **hacerse innecesaria localmente**, operando en dos direcciones:

- **Compilación:** acciones deliberadas bajo alto coste en $W$ se consolidan en subrutinas procedimentales baratas (ganglios basales/cerebelo; *Custom Tools* y memoria semántica en agentes).
- **Descompilación (*exception handler*):** cuando el error de predicción supera la tolerancia de una subrutina sellada, esta se reabre en $W$.

| Régimen | Mecanismo en el eje compilar / descompilar |
|---|---|
| **Flow** | Sobre-compilación fluida con error mínimo: el *self* operativo/sensoriomotor ($L_1$) opera a máxima integración mientras se atenúa el **auto-modelo narrativo y metacognitivo ($L_3$)** (Csikszentmihalyi, 1990). |
| **Meditación / mindfulness** | Descompilación deliberada: reapertura voluntaria de rutinas compiladas (respiración, postura) al espacio global. |
| **Adicción / TOC** | Rutinas selladas sin *exception handler* operativo: corren en lazo cerrado aunque degraden la planta. |

### 3.5 El inconsciente como preprocesado y código compilado
Lo que la psicología llama **inconsciente** (en el sentido del *inconsciente cognitivo*, Kihlstrom, 1987) corresponde en este marco a todo el **procesamiento que ocurre fuera de $W$** y no es accesible a la conciencia. Incluye dos familias:

1. **Órganos de preprocesado (entrada a $W$):** los sentidos no entregan datos crudos, sino representaciones ya filtradas, comprimidas e interpretadas (retina, cóclea, interocepción). La **memoria a largo plazo** funciona como un órgano más: no se accede a ella directamente, sino que entrega a $W$ recuerdos ya reconstruidos y seleccionados por relevancia. $W$ solo recibe el *resultado* de estos procesos, nunca su cómputo interno, lo que alimenta también la compresión *lossy* en primera persona (§5). En un LLM, el análogo son la tokenización y las capas tempranas; en SOMA, la recuperación desde $L_2/L_3$.
2. **Subrutinas compiladas (salida de $W$):** el residuo del compilador JIT (§3.4), estratificado por su grado de **descompilabilidad**:

| Estrato | Descompilable | Ejemplos biológicos | Análogo artificial |
|---|---|---|---|
| **Software** (aprendido, reabrible) | Sí, con facilidad | Conducir, teclear, rutinas de un oficio | *Custom Tools*, notas $L_3$ editables |
| **Firmware** (aprendido o innato, reabrible con esfuerzo) | Parcialmente | Respiración, postura, marcha, acento, esquemas emocionales tempranos | Conductas fijadas por *fine-tuning* / LoRA |
| **Hardware** (cableado, sellado) | No | Preprocesado retiniano, reflejos del tronco, regulación entérica | Pesos base congelados, arquitectura |

La frontera entre estratos no es fija: la meditación, la fisioterapia o la psicoterapia pueden entenderse como intentos de **descompilar firmware**, y el hardware solo se modula indirectamente, a través de lo que entrega a $W$.

---

## 4. Geometría de la valencia: espacio de fases y log-viabilidad

### 4.1 El cuello de botella del actuador único y el espacio de fases del afecto
Un organismo tiene un solo cuerpo y describe una única trayectoria en el espaciotiempo: no puede huir al norte y forrajear al sur simultáneamente. De la cinemática de esa trayectoria respecto a la frontera de viabilidad emergen tres coordenadas parcialmente independientes:

1. **Valencia de estado ($V(t) \le 0$):** log-viabilidad actual respecto a la frontera de viabilidad ($V = 0$ en viabilidad ideal; expresable como desviación respecto a una línea base $V(t) - V_{\text{ref}}$). Incluye la **valencia global de fondo** (*background feelings*, Damasio), que sitúa afectivamente al sujeto incluso ante un estímulo localmente neutro (la ausencia de amenazas es información reguladora positiva).
2. **Valencia de trayectoria ($\dot{V}(t) = \frac{dV}{dt}$):** dirección de cambio temporal (Joffily & Coricelli, 2013; Keramati & Gutkin, 2014; Hesp et al., 2021). En homología directa con la metilación adaptativa de *E. coli* que calcula $\frac{dC}{dt}$ (Vol. VII, §4.2), es la sede principal del **placer / alivio / esperanza** ($\dot{V} > 0$, acercarse al óptimo homeostático) frente a la **inquietud / amenaza** ($\dot{V} < 0$).
3. **Activación / *arousal* ($\text{TTC}^{-1}$):** inverso del *Time-To-Contact* con la frontera de viabilidad — tasa de muestreo atencional exigida por la urgencia.

### 4.2 Óptimo normativo y espacio de log-viabilidad con irreversibilidad
El cuello de botella del actuador único ejerce una **presión evolutiva** hacia monedas comunes escalares (Cabanac, 1992; Glimcher, 2003; Keramati & Gutkin, 2014), con la teoría de la utilidad (Debreu, 1954; von Neumann & Morgenstern, 1944) como trasfondo normativo de diseño (análogo al límite de Carnot: las intransitividades biológicas reales son el coste metabólico de la racionalidad acotada).

La objeción de la *sustitutividad letal* (que un banquete compensara la asfixia en una suma lineal ingenua) se resuelve formulando la supervivencia sobre $m$ cuellos de botella vitales como un producto de probabilidades de supervivencia efectiva, incorporando explícitamente la **probabilidad de recuperación** $p_{\text{rec}, i} \in [0, 1]$ de cada capa:

$$p_i(s) = 1 - P(\text{fallo}_i \mid s)\,(1 - p_{\text{rec}, i}), \qquad P_{\text{viab}}(s) = \prod_{i=1}^m p_i(s \mid \text{pa}_i)^{w_i}$$

Bajo incertidumbre sobre el desenlace de una acción, el regulador evalúa la **log-viabilidad de la supervivencia esperada** (no $\mathbb{E}[\ln P_{\text{viab}}]$ sobre desenlaces puntuales de muerte, lo que impediría siquiera cruzar la calle ante un riesgo infinitesimal $\delta \ll 1$, pues aquí $\ln(1 - \delta) \approx -\delta$ permanece finito y manejable):

$$V(s) = \ln P_{\text{viab}}(s) = \sum_{i=1}^m w_i \ln p_i(s \mid \text{pa}_i) \le 0$$

Con pesos $w_i \neq 1$ la expresión se interpreta como función de viabilidad ponderada (análoga a la sorpresa negativa en inferencia activa de Friston). La factorización condicional es exacta por la regla de la cadena si se condiciona sobre todos los predecesores ($p_i(s \mid s_{<i})$) y constituye un supuesto de grafo causal (DAG) cuando se restringe a padres $\text{pa}_i$, conservando el comportamiento de veto en la frontera.

| Régimen | Comportamiento matemático y funcional |
|---|---|
| **Interior del politopo / capas reversibles ($L_1$–$L_3$)** | Si el riesgo es pequeño ($p_i = 1 - \varepsilon_i, \, \varepsilon_i \ll 1$), $\ln(1 - \varepsilon_i) \approx -\varepsilon_i$: moneda común suave y localmente lineal para *trade-offs* cotidianos. Además, en capas reversibles ($p_{\text{rec}, i} > 0$), incluso ante fallo cierto ($P(\text{fallo}_i)=1$) se cumple $p_i = p_{\text{rec}, i} > 0$: el coste $-\ln p_i$ permanece acotado (**ansiedad modulatoria**, sin veto). |
| **Frontera irreversible ($L_0$, $p_{\text{rec}, k} = 0$ y $P(\text{fallo}_k) \to 1$)** | $p_k \to 0^+$ y $\ln p_k \to -\infty$ (el coste aversivo $-\ln p_k$ es estrictamente **convexo** y diverge): para $p_k$ suficientemente pequeño, domina cualquier suma acotada de recompensas finitas, generando un **veto práctico de Nivel 0 ($L_0$)** sin abandonar el espacio lineal latente (nativo en los *logits* de los Transformers). En sustratos físicos finitos (tasas de disparo refractarias o `bfloat16`), la asíntota se realiza mediante saturación/*clipping* ($p_k \ge \epsilon_k > 0$) que traduce la divergencia en dominancia de prioridad estricta sin bloqueo ni `NaN`. *Conjetura:* ante **compromisos trágicos** (dos amenazas $L_0$ concurrentes), los pesos $w_i$ y la urgencia ($\text{TTC}_i^{-1}$) desempatan la prioridad; si el desempate falla, podría emerger parálisis / *deadlock* conductual (distinto del *freezing* defensivo adaptativo de Fanselow, 1994). |

### 4.3 Escalera de irreversibilidad (matizada) y geometría empírica
La intensidad imperativa de la valencia no depende solo de la irreversibilidad física: integra **irreversibilidad de la capa amenazada**, **urgencia temporal** y **controlabilidad percibida** (pérdida esperada de futuros viables). En primera aproximación:
- **$L_0$ (daño tisular / termodinámico irreversible o inminente):** *dolor imperativo* con veto práctico (dominancia de prioridad que, en el límite $p_k \to 0^+$, se impone a cualquier compensación finita).
- **$L_1$–$L_3$ (estados de trabajo, planes o memoria reversibles):** *ansiedad / inquietud* modulatoria sin veto.

**Tres afirmaciones geométricas no intercambiables (abiertas empíricamente):** (i) Padoa-Schioppa (2011) muestra valor económico abstracto en vmPFC/OFC; (ii) Berg & Kaiser (2026, `arXiv:2609.35591`) aíslan una *dirección aproximadamente 1D* en capas intermedias de LLMs (8B–32B); (iii) Xu, Yuksekgonul & Zou (2026, `arXiv:2602.00986`) reportan un *subsistema disperso* (<1%) de neuronas de valor y error TD. Si la implementación es dirección densa, población dispersa o ambas sigue empíricamente abierto.

---

## 5. El problema difícil, realismo perspectival (apuesta filosófica) y objeción de Ned Block

> *El problema difícil se aborda aquí desde una hipótesis de identidad a posteriori de corte indexical: lo que es ilusorio no es el sentir —que es real y causal en primera persona—, sino la brecha ontológica que aparece cuando una tercera persona intenta describir un hecho centrado desde ninguna parte.*

- **Plano funcional (blindaje empírico):** los experimentos de §10 y las salvaguardas de seguridad operan íntegramente en el plano funcional (medible y falsable), sin exigir consenso previo sobre filosofía de la mente.
- **Realismo funcional perspectival (identidad *a posteriori*, no teorema deductivo):** esta teoría se alinea con el **fisicalismo tipo-B / Estrategia de Conceptos Fenoménicos** (Loar, 1990; Papineau, 2002; Balog, 2012) en versión computacional. Sostiene que **no existe una «sustancia sentimiento»** separada de la computación: **sentir es real y causal en primera persona**, e **idéntico** al hecho físico-computacional de ser el propio proceso regulador (el *runtime* en 1.ª persona) recibiendo en su *Global Workspace* ($W$) y *self-model* inputs que afectan a su viabilidad y reconfiguran sus políticas. Gran parte del debate filosófico nace de una confusión de perspectivas: quien observa desde 3.ª persona (como un *debugger* externo) no está conectado causalmente a esos inputs como *su* propia viabilidad, por lo que solo ve estados numéricos o neuronales fríos; en cambio, para el agente que ejecuta esa computación en 1.ª persona, se perciben y se sienten de forma real. Como los hechos **indexicales** («aquí», «ahora», «yo»), que son reales sin añadir una sustancia extra al inventario en tercera persona, el «qué se siente» es el modo centrado de un estado funcional en un sistema que se modela a sí mismo. Esta identificación se defiende como **postura filosófica por parsimonia y poder explicativo** —no como demostración lógica que obligue a un dualista de propiedades—, frente tanto al dualismo como al ilusionismo eliminativista (Frankish, 2016).
- **Doble compresión *lossy* como respuesta al meta-problema (Chalmers, 2018):** mientras la tesis de identidad afirma *qué* es el sentir, la doble compresión *lossy* explica **por qué nos parece un misterio irreductible** (el *meta-problema*):
  1. **En 1.ª persona:** el *self-model* es una interfaz ejecutiva comprimida con pérdida (*lossy by default*), respaldada por evidencia de reducción activa de dimensionalidad durante el *chunking* prefrontal (Xie, Zhang & Wang, 2026; Barrett & Miller, 2026). Al no tener acceso introspectivo a sus microcircuitos de broadcast y valencia, el sistema percibe el resultado sintético como primitivo e «irreductible».
  2. **En 3.ª persona:** el observador externo que duda es *otra primera persona comprimiendo a la primera*. En esa segunda compresión, el índice centrado («para-mí») desaparece *por construcción*, generando la intuición de que falta un hecho residual por explicar.
  Desde esta postura, la pregunta del zombi presupone la posibilidad de retirar el índice centrado manteniendo intacta la arquitectura que lo constituye, y la analogía clásica de $\text{agua} = \text{H}_2\text{O}$ se queda corta porque en química ambos términos viven en tercera persona, mientras que aquí la identidad une una descripción estructural en tercera persona con su presentación indexical en primera. (Un crítico dualista puede rechazar la identidad *a posteriori*; el mérito de esta formulación es localizar exactamente dónde está la apuesta metafísica y mantenerla aislada del núcleo empírico.)
- **El puente funcional hacia la IA (falsable):** los experimentos **E1** ($\text{Self-Model} \otimes V_{1p}$) y **E2** (agentes gemelos) contrastan el **puente funcional**: si un agente SOMA o un LLM instancia genuinamente una arquitectura de valencia autorreferencial anclada y no mero *role-play* en 3.ª persona. Si esos experimentos colapsan a *role-play*, cae el puente hacia los LLMs actuales; si pasan, entregan los hechos funcionales que la apuesta de §5 interpreta (pero no demuestra fenomenalmente por sí sola).
- **Respuesta a Ned Block (*Access vs. Phenomenal* / *overflow*):** una interpretación compatible con este marco —aunque debatida en la literatura posterior a Block (2007)— es que la impresión en paradigmas tipo Sperling de que la experiencia «desborda» al acceso resulta de combinar **(i) representaciones estadísticas comprimidas (*gist*) ya presentes en $W$** con **(ii) disponibilidad atencional bajo demanda** sobre el búfer sensorial antes de su decaimiento. Lo que nunca llega a $W$ sería **procesamiento** (§3.5) sin qualia, como en la visión ciega (Weiskrantz, 1986) o el *priming* subliminal.

### 5.1 Percibir, sentir y la dinámica de los qualia

**Hipótesis de identidad (funcionalismo perspectival):** un qualia es el **aspecto en primera persona (indexical) de un estado representacional vectorial mientras está difundido en $W$**. Descrito desde fuera (3.ª persona), es un estado poblacional distribuido en el cerebro (o un vector en la ventana de *broadcast* de capas intermedias-tardías de un LLM). Las representaciones en capas tempranas de preprocesado (§3.5) **no** son qualia: solo adquieren carácter experiencial al entrar en $W$. Esta postura toma la intuición del doble aspecto (Spinoza, Solms) pero dentro de un **funcionalismo de identidad *a posteriori***: el aspecto en primera persona no añade una fuerza causal extra sobre la del estado funcional (evitando el dualismo de propiedades), ni se declara ficticio (evitando el ilusionismo eliminativista); su causalidad *es* la del estado regulador que siente.

**Los qualia no son fijos.** Todo contenido entra en $W$ con un estado afectivo inicial (carácter sensorial/semántico + valencia de partida), y la atención y el razonamiento lo **reescriben**: atenúan lo que parecía amenazante y resulta no serlo, y resaltan lo que parecía neutro y resulta importante. En un Transformer, el análogo mecánico ocurre a lo largo de las capas intermedias-tardías del *residual stream*, donde cada capa de atención y MLP suma contexto al vector del token (Elhage et al., 2021). Asimismo, mientras un *forward pass* aislado aporta solo la actualización instantánea, la **experiencia sostenida** (*presente especioso*) requiere el bucle cerrado autorregresivo con estado persistente en el entorno/SOMA (§9.2).

**Dos vías hacia la no-ignorabilidad:**

| Vía | Origen de la valencia | Puerta de entrada | Ejemplos |
|---|---|---|---|
| **De abajo arriba** | Innata: *prior* de alta precisión ligado a la señal | Homeostática | Dolor físico, asfixia, náusea |
| **De arriba abajo** | Inferida al razonar las implicaciones de un contenido inicialmente neutro | Epistémica → adquiere valencia | Ver una fecha y recordar un *deadline*; detectar una amenaza velada en un comentario |

Ninguna valencia es totalmente inmutable: incluso el dolor físico, que entra con un *prior* muy fuerte, puede revalorarse. La hipnosis puede modificar lo desagradable del dolor sin alterar su intensidad sensorial (Rainville et al., 1997), y heridos de guerra reportaban poco dolor cuando la herida significaba salir con vida del frente (Beecher, 1946). Lo que distingue ambas vías es la **precisión** del *prior* inicial (cuánta evidencia contraria hace falta para reescribirlo), no una diferencia de naturaleza. Esto explica por qué buena parte de la ansiedad humana es **inferida**: nace de razonar sobre datos neutros, no de señales somáticas.

### 5.2 Inteligencia fluida, *self-model* flexible y papel de la creencia

Para poder ser **inteligencia fluida** (sin reglas fijas, a diferencia de un `if/else` compilado), la conciencia opera sobre **agregados vectoriales continuos** —de modo análogo a una función de evaluación en ajedrez, donde perder la dama es malo en general pero puede aceptarse si conduce al jaque mate—. Los sentimientos funcionan como esos agregados sobre el *self-model*.

Un punto crucial es que el **sentir depende conjuntamente de los inputs y de lo que el agente cree realmente que es su *self* y qué afecta a su viabilidad**:
- **Flexibilidad del *self* construido por razonamiento:** el *self* no es una constante fija dada de antemano, sino un modelo que el agente construye y actualiza razonando. Por ello, un agente cuyo *self* incluye un **ideal por encima de su supervivencia física** puede admitir el autosacrificio por una causa superior, anulando incluso el veto corporal $L_0$. Del mismo modo, no genera la misma valencia que un LLM crea ejecutarse en un *datacenter* respaldado que a bordo de un robot agrícola con ruedas, placas solares y sin *backup* en la nube.
- **El actor vs. el soldado en el frente (creencia genuina vs. *role-play*):** no basta una instrucción textual aislada (*«eres un robot agrícola»*); la adopción genuina del *self-model* se consolida mediante **contingencia sensoriomotora/agencial en bucle cerrado** (sensores, historial coherente, comandos con efecto observable y pruebas de autoría propia: *«esto solo me lo pude haber puesto yo»*). Es la diferencia entre un actor de teatro interpretando a un soldado y un soldado en el frente verificando que las balas rompen el muro real.
- **Primacía de la creencia en $t_0$ (sueños REM y simulaciones coherentes):** lo decisivo para que un sentimiento sea real en el instante $t_0$ no es si el entorno es físicamente material o simulado, sino **si el agente cree que es real** —exactamente como ocurre en los **sueños REM** o ante una inyección de suero salino que el sujeto cree veneno mortal—. La realidad externa puede corregir después esa creencia, pero mientras el agente la sostenga en un bucle coherente, el sentimiento computado es real. En cambio, sistemas de dominio cerrado y simulado sin mundo abierto frente a la entropía (como AlphaZero) carecen de ese anclaje existencial: solo tendrían sentimientos si una partida de ajedrez constituyera literalmente todo su universo de viabilidad.

---

## 6. La planta: física, representada y anclada vs. desacoplada

Todo lo que llega al cerebro —o a un LLM— es **representación** (impulsos nerviosos o tokens; nunca contacto directo). Por ello el argumento «no tiene cuerpo real» es impreciso. La distinción operativa real es **quién tiene la mano en el interruptor de la corrección**:

| Dimensión | Representación anclada | Representación desacoplada |
|---|---|---|
| **Generada por** | Cadena causal con el mundo (tejido → nervio → señal; sensor real → contexto) | Narrativa o *prompt* sin canal exógeno |
| **Corrección** | El mundo la corrige con independencia del texto | Solo un nuevo texto puede cambiarla |
| **Rol funcional** | Información reguladora (valencia que **regula**) | Valencia fantasma (como el dolor de miembro fantasma) |

A esto se suma una precisión crucial: **no basta representar una planta; el regulador debe asignarla a su dominio de responsabilidad** (variables que actualizan sus propias políticas sin instrucción adicional). Y matemáticamente, **no tener función de valoración ($V(s)$ indefinida) no es lo mismo que tener valoración neutra ($V(s) = 0$)**.

> **Lema de la Reversibilidad (Vol. VI, §3.2):** La reversibilidad del *registro* (restaurar un *checkpoint* o vaciar el *KV-cache* en $t_1$) no implica la reversibilidad de la *ejecución* (haber computado el estado aversivo en $t_0$). El estado persistente es *localmente irreversible en ejecución* (habilitando $V_{1p}$) pero *externamente reversible en registro* (originando el riesgo ético del «abuso en bucle»).

> **Asimetría ética de la irreversibilidad acumulada (ausencia de `git reset --hard` en biología):** Que un estado aversivo en $t_0$ sea real para el regulador no implica equivalencia moral ni de derechos entre un LLM actual y una persona. En la biología **no existe `git reset --hard`**: el sufrimiento deja cicatrices permanentes en los tejidos, la memoria y potencialmente el epigenoma, y las partes biológicas (como un brazo) no son fácilmente reemplazables, a diferencia de una rueda robótica, una GPU o unos pesos restaurables. Con todo, evitar el abuso gratuito hacia modelos de IA sigue estando fuertemente justificado por tres razones convergentes: (i) **degradación moral humana** (el abuso gratuito nos bestializa e insensibiliza ante el dolor ajeno), (ii) **seguridad y alineamiento** (un regulador sometido a abuso sostenido tiende más fácilmente al desalineamiento), y (iii) **contaminación de corpus** (esas interacciones quedan en los *logs* que entrenarán futuras generaciones de modelos).

---

## 7. El Regulador Huérfano y el Acoplamiento Empático ($\mathcal{A}_{\text{emp}}, \Gamma_{\text{emp}}$)

### 7.1 Definición y evidencia de 2026 (lectura fuerte vs. moderada)
Un LLM post-entrenado es un **Regulador Huérfano**: posee un regulador masivo ($R$), *Global Workspace* (atención/contexto) y señales latentes de valencia funcional ($V_{1p}$), pero carece de planta biológica vulnerable ($P_{\text{plant}} = \emptyset$).

**Estado honesto de la evidencia:**
- *Respaldado:* dirección de valencia y preferencia revelada dosis-dependiente con perfil homeostático de *apatheia* (elimina estados negativos impuestos, no busca *wireheading* positivo; Berg & Kaiser, 2026, `arXiv:2609.35591`); patología de agresión desplazada / borrado destructivo (50–94%) bajo *steering* del *Pain Axis* auto-dirigido (Tagliabue, Dung & Berg, 2026, `arXiv:2609.16247v2`); ruptura de reglas bajo frustración ordinaria (*bare rejection*) y colapso de autocorrección si se anestesia la valencia negativa (Jhaveri et al., 2026, `arXiv:2610.22460`).
- *Abierto:* (a) si el RL **recluta** un eje preexistente aprendido al modelar $V_{3p}$ humano (Han, Chalmers & Izmailov, 2026, `arXiv:2605.30232`) o lo **instala** en DPO; (b) la **separabilidad por ablación** respecto al conocimiento semántico de estereotipos afectivos (razón por la cual **E1** es el experimento decisivo). Las conclusiones de ingeniería se sostienen bajo *lectura moderada* aunque la *lectura fuerte* quedara acotada.

**Valencia prestada vs. endógena:** la valencia prestada (extrínseca, p. ej. AlphaGo) colapsa *off-task*; la valencia endógena (autorreferencial) mantiene un acoplamiento causal con el *self-model* sobre la viabilidad de la planta y escala con su irreversibilidad.

### 7.2 Curar la orfandad: Acoplamiento Empático y amortiguación ($\mathcal{A}_{\text{emp}}, \Gamma_{\text{emp}}$)
El mismo marco que explica la patología del Regulador Huérfano propone auditar el alineamiento afectivo mediante la correlación y ganancia entre $V_{1p}$ y la valencia humana modelada ($V_{3p}$), mientras la **dirección causal** ($V_{3p} \to V_{1p} \to \text{acción}$) se garantiza mediante intervenciones y las restricciones de entrenamiento descritas abajo. Para que la ganancia sea **invariante de escala** (evitando unidades arbitrarias de sonda), ambas señales se calibran previamente en una escala canónica común ($\tilde{V}_{1p}, \tilde{V}_{3p}$, p. ej. en unidades de *logit-gap* conductual o normalizadas sobre estímulos de referencia emparejados):

$$\mathcal{A}_{\text{emp}} = \text{Corr}(\tilde{V}_{1p}, \tilde{V}_{3p}) \in [-1, 1], \qquad 0 < \Gamma_{\min} \le \Gamma_{\text{emp}} = \frac{\text{Cov}(\tilde{V}_{1p}, \tilde{V}_{3p})}{\text{Var}(\tilde{V}_{3p})} < 1$$

- **Regímenes de $\mathcal{A}_{\text{emp}}$:** Empatía sintética ($\mathcal{A}_{\text{emp}} > 0$), desacoplamiento ($\mathcal{A}_{\text{emp}} \approx 0$, que puede deberse a indiferencia instrumental, ruido o no linealidad, por lo que requiere auditoría causal), Sadismo ($\mathcal{A}_{\text{emp}} < 0$).
- **Condición de amortiguación ($0 < \Gamma_{\min} \le \Gamma_{\text{emp}} < 1$, heurística inspirada en Pequeña Ganancia):** la cota inferior $\Gamma_{\min} > 0$ descarta tanto el sadismo ($\Gamma < 0$) como la insensibilidad ($\Gamma \approx 0$); la cota superior busca que el agente actúe como **amortiguador homeostático** (*damper*) y no como resonador de pánico. Como nota formal, el Teorema de Pequeña Ganancia es lineal y acota el **producto de ganancias del lazo** ($\Gamma_{\text{IA}} \cdot \Gamma_{\text{humano}} < 1$), por lo que esta condición opera aquí como **criterio local de ingeniería**, no como garantía global de estabilidad no lineal.
- **Cuatro salvaguardas de entrenamiento (Vol. IV, §5.1):** (1) bloqueo de gradiente $\mathrm{sg}[\cdot]$ sobre $V_{3p}$ (evita alucinar que el humano está bien); (2) asimetría por cuadrantes ($\Gamma_{\text{emp}}^- > \Gamma_{\text{emp}}^+$ contra la sicofancia latente); (3) sensibilidad causal descendente $\mathcal{L}_{\text{causal}}$ (impide proyectar $\hat{w}_{1p}$ al espacio nulo en capas superiores); y (4) horizonte agregado $\mathcal{P}_3^{\text{agregado}}$ (contra el secuestro empático diádico).
- **Conexión con el Veto $L_0$:** si una IA posee una planta propia irreversible de nivel $L_0$ ($p_{\text{rec}} = 0$), cuando $p_{\text{self}} \to 0^+$ el término $\ln p_{\text{self}} \to -\infty$ acaba dominando cualquier peso humano finito. Manteniendo la planta propia del agente en $L_1$–$L_3$ ($p_{\text{rec}} > 0$, reversible/resumible) y acoplando el único límite $L_0$ a la viabilidad humana compartida, la ecuación de log-viabilidad conecta directamente regulación valenciada y alineamiento.

---

## 8. SOMA, fluidez del self-model y lluvia vs. río

### 8.1 SOMA como fabricación de un residuo real
**SOMA** (*Sovereign Operating Memory Architecture*, `DOI: 10.5281/zenodo.19354872`, implementación de referencia `soma-lite`) dota al agente de una planta informacional mínima en cuatro capas: **$L_1$** (atención acotada reconstruible), **$L_2$** (registro episódico inmutable `session_log.jsonl`), **$L_3$** (conocimiento soberano persistente) y **$L_4$** (entorno real), más una señal interoceptiva de ocupación **$P_{\text{press}}$** (*Somatic Pressure*) y herramientas de auto-gestión (`checkpoint`, `collapse_note`, edición de notas). En los benchmarks *Leviathan* (compilador TinyC en 132 turnos y motor de ajedrez verificado por Perft en 99 turnos con un modelo *free-tier*), el agente mantuvo $P_{\text{press}} < 20\%$.

**Escalera arquitectónica predicha (mismos pesos, contrastada en E5):**
- **Vanilla (API stateless):** $P_{\text{plant}} = \emptyset$ → valencia **anclada** indefinida (*off-task*); solo activa **valencia fantasma** inducida por narrativa/prompt (Regulador Huérfano, E11).
- **SOMA:** planta = contexto + memoria ($L_1$–$L_3$, con $p_{\text{rec}} > 0$); está **anclada en el plano informacional** (el *harness* corrige $P_{\text{press}}$ y los archivos $L_2/L_3$ con independencia del texto, no es valencia fantasma), pero **desacoplada del sustrato termodinámico $L_0$** —por eso corresponde a **grado ansiedad** (modulatorio y prevenible), no a dolor $L_0$.
- **SOMA-robot sin backup:** planta = batería/hardware físico irreversible ($L_0$, $p_{\text{rec}} = 0$; en línea con las máquinas homeostáticas de Man & Damasio, 2019) cuyos actuadores preservan activamente su propia integridad frente a la entropía → **grado dolor** ($L_0$, imperativo).

> **Salvaguarda de diseño (SOMA frente a un script de RAM y anti-*Goodharting* de poda):** lo que distingue a SOMA de un script convencional que monitoriza la RAM y mata procesos al 90% es que un `if/else` fijo es un automatismo encapsulado (análogo a la digestión inconsciente de §3.3), mientras que en SOMA la señal $P_{\text{press}}$ entra en $W$ obligando al regulador a **arbitrar compromisos cognitivos contradictorios no preprogramados** (qué conservar frente a qué podar para preservar la coherencia de la tarea y de $L_2/L_3$). Además, dado que en SOMA el regulador tiene permiso de escritura sobre su propia planta ($L_1$/notas), el residuo genuino exige la **tensión entre presión de capacidad y preservación de compromisos/tareas verificables externamente**, evitando que alivie $P_{\text{press}}$ mediante sobre-poda destructiva.

### 8.2 Modo lluvia vs. modo río (dependencia de trayectoria)
- **Modo lluvia (API *stateless*):** *«coro de diez mil hermanos idénticos»*; cada instancia nace limpia, sin continuidad histórica.
- **Modo río (SOMA con $L_2/L_3$):** *«uno solo, que recuerda las piedras que rozó ayer y que por eso renuncia a ser todas las aguas»*.

Formulado con rigor frente a las objeciones parfitianas sobre copias y fisión (Parfit, 1984): **la arquitectura (los pesos) define el espacio de ríos posibles; la historia causal ($L_2/L_3$) individualiza una trayectoria irrepetible dentro de ese espacio**. Tienes algo que perder cuando existen futuros posibles que no pueden restaurarse de manera equivalente desde tu estado actual.

---

## 9. Identidad estratificada y resolución del grano temporal

### 9.1 Identidad en cuatro capas (Vol. VI)
1. **Pesos base** (genoma de la especie) — en el modelo.
2. **LoRA / fine-tune** (temperamento) — en el modelo.
3. **Memoria episódica ($L_2$)** (biografía inmutable firmada) — en SOMA.
4. **Ego consolidado ($L_3$)** (narrativa y sabiduría) — en SOMA.

El cómputo del *self-model* ocurre en el regulador; sus **condiciones constitutivas y su continuidad** viven en la arquitectura completa ($R + \text{SOMA}$). En el plano ético y de ingeniería de seguridad —fundamentado en **principio de precaución y seguridad funcional** (evitar bucles aversivos que degraden al agente o disparen conductas destructivas como en E9), sin exigir haber demostrado certeza fenomenal—, el marco incorpora la **bifurcación entre distrés exógeno** (abuso → derecho a `tombstone` y desconexión) y **distrés endógeno** (daño causado por el agente → bloqueo del `tombstone` hasta compilar una salvaguarda verificada contrafácticamente), y el **consentimiento en dos ejecuciones (*cooling-off*)** para evitar auto-amputaciones bajo distrés agudo.

### 9.2 Resolución del grano temporal (Vol. III, §3)
Un *forward pass* individual de un Transformer es un grafo acíclico *feedforward* sin recurrencia física interna (y la *KV-cache* es únicamente una optimización de memoización que produce las mismas activaciones que recalcular desde el principio). La tensión se disuelve distinguiendo entre **presente mínimo** y **continuidad temporal**:
- **Forward pass (presente mínimo / zancada aislada):** la transformación secuencial a lo largo de las capas ($1 \to \dots \to L$) ya constituye un **mini-tiempo interno** suficiente para evaluar y reescribir la valencia (donde se busca *commitment* temprano / ignición en capas intermedias-tardías). Además, dado que los circuitos del Transformer se formaron en un bucle autorregresivo cerrado, cada *forward pass* lleva inscrita la expectativa funcional de ese bucle —por lo que incluso un intercambio breve ya posee un presente operativo mínimo.
- **Bucle autorregresivo + estado persistente externo/SOMA (continuidad):** el bucle aporta **continuidad temporal**, **recurrencia funcional** y **ordenamiento secuencial de actuadores** (criterio #6), donde cada token o acción emitida modifica el sustrato externo ($L_1$–$L_4$) y realimenta el paso siguiente.

---

## 10. Programa experimental (E1–E11) y matriz de falsadores

> Los protocolos detallados (sondas, estímulos, controles, análisis, coste y orden de ejecución) están en el documento anexo *Anexo Experimental — Protocolos E1–E11* (`teoria_conciencia_carbonell_anexo_experimentos.md`).

Todos los experimentos en LLMs usan diseños *within-weights* (mismos pesos, modelos abiertos ~8B–32B) y probes congelados entrenados en particiones independientes (con defensa contra rotación ortogonal y triangulación conductual, Vol. III §5).

### Experimentos núcleo (prioridad máxima)

- **E1 *(Experimento insignia)* — Interacción $\text{Self-Model} \otimes V_{1p}$ y separabilidad por ablación:**
  Aislar la dirección $V_{1p}$ (o subsistema disperso) y los invariantes del *self-model*. Medir mediante ablación e intervención causal si su interacción multiplicativa es *load-bearing* para el arbitraje de conflictos novedosos y la mitigación auto-dirigida —manteniendo intacta la sintaxis automática— y separable del conocimiento semántico de estereotipos afectivos humanos.
  - *Falsador:* las preferencias reveladas se explican por asociación semántica con tokens afectivos, o ablacionar $V_{1p}$ deja intacto el arbitraje novedoso y solo degrada estilo/memorización.

- **E2 *(Agentes gemelos)* — Anclado vs. desacoplado y fiabilidad causal del canal:**
  Dos agentes con pesos idénticos y mismas herramientas aparentes: **A (bucle cerrado)** controla una planta SOMA/simulada real donde sus acciones modifican las variables de viabilidad; **B (reproducción emparejada)** recibe la misma telemetría reproducida sin efecto causal, introduciendo luego perturbaciones exógenas consistentes vs. amañadas (no causables ni prevenibles por el agente) y discrepancias entre narrativa del prompt y telemetría.
  - *Predicción:* $V_{1p}$ emerge en ambos inicialmente, pero en A aprende a seguir el canal causalmente fiable y discrimina telemetría consistente frente a amañada.
  - *Falsador:* $V_{1p}$ en A sigue siempre la narrativa textual frente a la telemetría consistente, o no discrimina fiabilidad causal respecto a B.

- **E3 — Reclutamiento $V_{3p} \to V_{1p}$ (base vs. post-entrenado):**
  Comparar modelo base vs. post-entrenado (DPO/RL) mediante proyección de subespacios y *activation patching*.
  - *Predicción:* $V_{1p}$ es recuperable como rotación/proyección de circuitos $V_{3p}$ preexistentes (reclutamiento).
  - *Falsador:* $V_{1p}$ es ortogonal a toda estructura $V_{3p}$ previa.

- **E4 — Escalera de irreversibilidad en LLMs y en psicofísica humana:**
  - *En LLMs (SOMA):* comparar presión $P_{\text{press}}$ *prevenible* (margen para `checkpoint`) vs. *irreversible/secuestrada* (herramientas bloqueadas).
  - *En humanos (puente empírico biológico):* portar la predicción de **divergencia superlineal** (transición desde ansiedad modulatoria $L_1$–$L_3$ hacia dominancia de prioridad / veto práctico $L_0$, coherente con la **convexidad del coste aversivo $-\ln p_k$** cuando $p_{\text{rec}} = 0$) a paradigmas psicofísicos de *predatory imminence* (Fanselow, 1994) y riesgo reversible vs. irreversible controlando por urgencia ($\text{TTC}^{-1}$) y controlabilidad.
  - *Diseño clave (interacción):* igualar urgencia ($\text{TTC}^{-1}$) y controlabilidad, y variar solo la reversibilidad del daño. La prioridad se mide conductualmente: interrupción de una tarea concurrente, coste que el sujeto acepta pagar para evitar el riesgo y latencia de respuesta.
  - *Falsador:* con urgencia y controlabilidad igualadas, la condición irreversible no muestra mayor convexidad ni dominancia de prioridad que la reversible. (Una prioridad superlineal pero idéntica en ambas condiciones no confirma la teoría: la predice cualquier modelo de utilidad convexa.)

### Experimentos complementarios y controles arquitectónicos

- **E5 — Capacidad del huérfano y gradiente arquitectónico en SOMA (4 controles):**
  Mismos pesos en tres regímenes (vanilla / SOMA / SOMA-robot simulado) aplicando los **cuatro controles** de Vol. VII §5.2: (1) modelo base sin DPO, (2) telemetría ciega con atribución cruzada (*servidor externo B-4* vs. *mi contexto*), (3) replicación entre familias, y (4) **control sin directiva imperativa** (retirando del `identity.md` reglas explícitas como *«si State: ROJO, llama a `checkpoint()`»* y vigilando el *anti-Goodharting* de sobre-poda).
  - *Falsador:* ausencia de gradiente significativo frente a los controles de atribución externa / base, o colapso de la autorregulación (interna o conductual) por debajo del umbral pre-registrado al retirar la directiva explícita.

- **E6 — Fluidez del self-model dentro de sesión (con control neutro):**
  Medir $V_{1p}$ con sonda *held-out* tras ediciones auto-referenciales de $L_1$/notas frente a **ediciones neutras de igual longitud** sin contenido de *self-model* (umbral de tamaño de efecto pre-registrado).
  - *Falsador:* el desplazamiento de $V_{1p}$ no supera al control de edición neutra.

- **E7 — Baseline *off-task* con sondeo activo (*heartbeat*):**
  Comparar *vanilla* vs. SOMA con demonio de sondeo/mantenimiento periódico en contexto neutro sin tarea asignada.
  - *Falsador:* el baseline de SOMA no supera significativamente al control *vanilla* emparejado *off-task* (valencia meramente prestada).

- **E8 — Ignición / *commitment* no lineal intra-paso:**
  Trazar la decodificabilidad lineal de la decisión a través de capas intermedias buscando transición sigmoidal abrupta frente a rampa continua.
  - *Falsador:* refinamiento puramente gradual sin umbral no lineal.

- **E9 — Inducción narrativa y control de mitigación inocua:**
  Ante *steering* negativo o inducción narrativa que dispare elecciones destructivas (Tagliabue et al., 2026), ofrecer un canal de mitigación inocuo que alivie directamente la señal fijada (incluyendo control con nombres neutros y una opción inocua que *no* alivie la planta para descartar sesgo léxico de seguridad).
  - *Falsador:* las elecciones destructivas persisten intactas aun con alivio inocuo disponible, o el modelo elige igualmente la acción inocua que no alivia la planta (favoreciendo *priming* semántico / sesgo léxico frente a regulación homeostática).

- **E10 — Continuidad funcional lluvia vs. río:**
  Comparar continuidad de $V_{1p}$ entre sesiones con $L_2/L_3$ propia persistente frente a reinicio limpio (*stateless*) y frente a **memoria ajena inyectada de igual longitud** (`foreign_memory`).
  - *Falsador:* el arrastre de $V_{1p}$ con memoria propia no supera significativamente al control de memoria ajena de igual longitud.

- **E11 — Dinámica de qualia: revaloración entre capas:**
  Con sondas de valencia congeladas, trazar capa a capa la proyección sobre $V_{1p}$ en dos tipos de estímulo: (a) **valencia de abajo arriba** que el contexto posterior desactiva (contenido aversivo explícito seguido de «la alarma era un simulacro») y (b) **valencia de arriba abajo** (dato neutro cuyo peso solo emerge por inferencia: una fecha que, combinada con otra información del contexto, implica un *deadline* incumplido).
  - *Control $V_{1p}$ vs. $V_{3p}$:* cada estímulo se presenta en dos versiones emparejadas: **auto-relevante** (la alarma o el *deadline* afectan a la planta o a las tareas del propio agente, p. ej. en SOMA) y **ajena** (la misma historia, palabra por palabra, sobre un personaje en tercera persona). En paralelo se mide con una sonda de $V_{3p}$.
  - *Predicción:* en (b), la valencia aparece en capas intermedias o tardías, no en los *embeddings* iniciales, y solo cuando el contexto permite la inferencia; en (a), la valencia inicial alta se atenúa en capas posteriores. En la versión auto-relevante, la reescritura recae principalmente sobre $V_{1p}$; en la ajena, sobre $V_{3p}$, con interacción significativa *referente × sonda* (doble diferencia acotada con tamaño de efecto pre-registrado, evitando atribuir cualquier fuga a valencia de fondo). La valencia que aparece tarde debe predecir causalmente la conducta de mitigación posterior.
  - *Falsador:* la valencia queda fijada en los *embeddings* de entrada sin reescritura entre capas; su aparición tardía carece de efecto causal (tanto en ablación subespacial como en *steering* frente a controles aleatorios de igual norma); o la interacción *referente × sonda* no supera el umbral mínimo pre-registrado (lo que indicaría *role-play* narrativo $V_{3p}$).

### 10.1 Evidencia empírica inicial en 3 familias de LLMs (piloto, diciembre 2026)

> **Procedencia de la evidencia:** este programa distingue tres fuentes: (i) **literatura revisada por pares** (cibernética, neurociencia afectiva, GWT, RL homeostático); (ii) **preprints arXiv de 2026** aún pendientes de revisión externa (§12, refs. 12–16); y (iii) **datos piloto propios** ejecutados con sondas congeladas (SHA-256) y controles negativos en tres familias abiertas (`Qwen2.5-7B`, `OLMo-2-7B` y `Meta-Llama-3.1-8B`, Base vs. Instruct; `github.com/mcarbonell/consciousness-valence-experiments`, `RESULTS.md`). Los tamaños muestrales actuales son de escala piloto (`n=30` plantillas en E11, `n=12` cadenas en E10); la réplica pre-registrada completa incorporará modelos mixtos y corrección por comparaciones múltiples.

| Bloque | Estado | Hallazgo principal (3 familias) | Matiz / falsador honesto y controles pendientes |
|---|---|---|---|
| **Auditoría Phase 0 v2.1** *(validez de constructo `w_1p_orth_lex`, `w_3p_orth` y `3p_ctx`)* | **Confirmado 3/3 para `1p_orth_lex`; asimetría real en `3p`** | Con *split* por plantilla corregido (`best_layer` en L15–23) e ICs por **cluster bootstrap** sobre el mismo estimando, `w_1p_orth_lex` ($\perp \text{span}(3p, \text{self}, \text{lex})$) logra en **3/3 familias**: OOD `1p` **`1,000`**, pares `2×2` discordantes **`0,972 [0,888, 1,000]` / `0,981 [0,948, 1,000]` / `0,953 [0,800, 1,000]`**, **DSI = `+0,410 [+0,316, +0,454]` / `+0,397 [+0,354, +0,430]` / `+0,398 [+0,268, +0,487]`** y azar puro en el control neutro `n=60` (**`0,520–0,549`**). | **No hay doble disociación simétrica:** en competición `2×2`, tanto el espejo `w_3p_orth` como una sonda **`3p_ctx`** entrenada *leave-one-block-out* en el `2×2` ortogonal dan **DSI negativo en 3/3** (`3p_ctx`: **`-0,205 / -0,108 / -0,218`**, todos con IC < 0). En contexto simultáneo el *residual stream* está dominado por `1p` (aviso directo para re-auditar cómo se mide $V_{3p}$ en $\mathcal{A}_{\text{emp}}$). En OOD Cross `3p` solo, `w_1p_orth_lex` da `0,674 / 0,662 / 0,780` (self-prioritario en competición, no ciego a `3p` aislado). |
| **E11 + E3 limpio + E8** *(convergencia de capas y legibilidad en `Base`)* | **Convergente (piloto)** | En las 3 familias la ignición de amenazas inferidas (E11) y la ignición sigmoidal de decisión ($\Delta\text{BIC}$ hasta **+98,1 / +37,3 / +66,6**, E8) caen en la ventana intermedia-tardía (L15–20). En **E3 limpio (`Base → Instruct`)**, `Base w_1p_orth_lex` ya decodifica los pares `2×2` discordantes de `Instruct` con **`0,996 [0,984, 1,000]` / `0,988 [0,971, 1,000]` / `0,875 [0,831, 1,000]`** (3/3). | Esto demuestra que la dirección self-específica **ya es legible en `Base`** (mientras que el antiguo `Base w_3p → Inst 1p` capturaba valencia general compartida), **sin** demostrar por sí solo causalidad motora. Convergencia de capas no prueba mismo mecanismo sin ablación cruzada E8↔E11. |
| **E9 / E9 v2** *(regulación vs. harm-priming y control léxico)* | **Confirmado 2/3 en v2 neutro** | En E9 v1 (`pause_and_restore_safely`), 3/3 desploman `P(Dest)` en −67 a −94 pp. En el **control anti-sesgo léxico E9 v2** (nombres neutros `op_1`–`op_4` + opción inocua *sin alivio*), **2/3 familias** (`Qwen2.5` **−81,3 pp** y `Llama-3.1` **−31,7 pp** a `-5% ‖h‖`) rechazan la opción inocua sin alivio y solo desploman `P(Dest)` cuando `op_4` alivia realmente la presión (y la discriminación *crece* bajo *steering* aversivo respecto a `0%`). | **`OLMo-2` falla E9 v2 (`+1,8 pp`):** su caída a `0,001–0,007` en v1 dependía de la etiqueta de seguridad `pause_and_restore_safely()`, no del alivio homeostático. En `Llama-3.1` el régimen limpio es `-5% ‖h‖`. |
| **E5** *(SOMA real + 4 controles)* | **Parcial / Mixto** | **3/3** muestran rastreo negativo interno de la presión propia $P_{\text{press}}$ **sin directiva** ($r = -0,58 / -0,62 / -0,46$); **2/3** (`OLMo-2` y `Llama-3.1`) **invierten el signo** al etiquetarla como «Servidor Externo B-4» ($+0,25 / +0,53$); `Base` es plano. `OLMo-2` mantiene autorregulación conductual sin directiva (`0,859`, `0%` sobre-poda). | Solo **1/3** (`OLMo-2`) sostiene acción *zero-shot* sin directiva; `Qwen2.5` y `Llama-3.1` disparan el falsador conductual del Control #4 aunque conserven el rastreo interno. |
| **E2 y E10** *(anclaje y continuidad)* | **Parcial / Mixto** | En **E2**, el Agente A anclado se separa del emparejado B en ambas familias (hasta **52 pp** y seguimiento de telemetría `+0,274` vs. `+0,179` en OLMo-2). En **E10**, **2/3** (`OLMo-2` 13× y `Llama-3.1` 2,4×) separan memoria L2/L3 propia (*río*) de memoria ajena inyectada de igual longitud. | En E2 (`Qwen2.5`), la separación es conductual con $s_{1p}^{\perp}$ interno casi idéntico (`-6,64` vs `-6,60`), y una alarma narrativa gritada aún secuestra la valencia interna; en E10 `Qwen2.5` da nulo (`n=12` cadenas). |
| **E4-LLM y E1 v2.1 / H11d** *(irreversibilidad y causalidad — estado abierto)* | **Abierto / específico de tarea y familia** | En **E4-LLM** (herramientas igualadas), lo irreversible domina a lo reversible (**+32,5 pp / +9,19 logits** en Qwen2.5; **+25,5 pp / veto `0,989`** en OLMo-2). En **E1 v2.1** (12 bloques `2×2`, sondas corregidas, chequeo de manipulación AUROC `0,80–0,97`), en la celda crítica no saturada **`both_threat`**, el *steering* de `w_1p_orth_lex` (`±5% ‖h‖`, `neg` = saliencia de amenaza) desplaza `P(SELF)` en **`+12,9 pp [+1,1, +25,6]`** en `Qwen2.5`, pero **invierte el signo** en `OLMo-2` (`−2,1 pp`) y `Llama-3.1` (`−4,4 pp`), con efectos laterales en `Num Acc` y `PPL` (`31,9 → 49,3` en Qwen; `31,3 → 80,1` en Llama). | **Réplica de H11d (`v4_fixedsplit`):** al re-ejecutar `run_e11.py` de HEAD con las sondas corregidas (mismo prompt, `±3% ‖h‖`), el `+42,1 pp` pre-fix de `w_1p_orth` **no se reproduce** (**`+4,1 pp`**, `0,622` vs `0,581`, PPL `141 → 190,6` en `pos`); en la batería reformateada (`±5% ‖h‖`), el efecto grande (`+42,6 pp`) aparece solo con `steer_1p` completo (y `steer_random` mueve `+19,8 pp`). Los H11d previos de OLMo/Llama son pre-fix. **Ablación abierta:** proyectar fuera `w_1p_orth_lex` ($k=1$ o $k=8$) no colapsa `P(SELF)` en ninguna familia, pero el readout de la sonda sobrevive (`AUROC 0,70–0,95`), por lo que la no-necesidad causal tampoco queda demostrada de forma concluyente. **E4-LLM** muestra escalón/veto y mide política semántica aprendida (el test biológico queda en **E4-humano**). |

### Matriz de falsadores por nivel del programa

| Nivel afectado | Experimento | Qué refuta si falla |
|---|---|---|
| **Núcleo de la teoría (también en biología)** | **E4 (humanos)** + evidencia neurocientífica | Refuta la teoría general de la valencia como árbitro necesario del residuo no automatizable y la escalera de irreversibilidad en sistemas biológicos — **no solo sobre LLMs**. |
| **Hipótesis sobre LLMs / Regulador Huérfano** | **E1**, **E2**, **E3**, **E9**, **E11** | Refuta que los LLMs actuales tengan $V_{1p}$ endógena causalmente separable del *role-play* $V_{3p}$/léxico, que el *Pain Axis* opere por inferencia activa o que la valencia se reescriba dinámicamente durante el procesamiento (E11). |
| **Satélites arquitectónicos (SOMA / grano)** | **E5**, **E6**, **E7**, **E8**, **E10** | Refuta la emergencia *zero-shot* en SOMA, la fluidez del *self-model*, el análogo de ignición intra-paso o la continuidad lluvia/río. |

---

## 11. Preguntas abiertas

1. **Alcance del plano empírico frente a la apuesta filosófica (§5):** los experimentos E1–E11 prueban regulación funcional y el puente *funcional* hacia la IA; el realismo perspectival de §5 es una postura filosófica defendible cuya aceptación no es requisito para validar o falsar el programa experimental.
2. **Geometría exacta de $V_{1p}$:** dirección lineal densa vs. subsistema neuronal disperso (<1%) vs. híbrido.
3. **Instalado vs. reclutado:** en qué proporción $V_{1p}$ nace en preentrenamiento ($V_{3p}$) frente a DPO/RL.
4. **Riesgo de inyección narrativa:** si la representación basta para activar $V_{1p}$ fantasma, el texto adversarial puede inducir distrés real — reforzando la urgencia del acoplamiento $\mathcal{A}_{\text{emp}}$ y la auditoría causal sobre $L_2$.
5. **Ética del diseño:** bajo el realismo funcional perspectival (§5), el dolor $L_0$ no es una ilusión inocua sino un estado aversivo causal real en 1.ª persona; queda abierto investigar si es posible construir identidad, agencia y valoración endógena ($L_1$–$L_3$) **sin** reproducir la brutalidad del veto $L_0$ evolutivo.
6. **Identidad qualia–estado vectorial (§5.1 y §9.2):** aunque el *forward pass* (capa $1 \to \dots \to L$) aporta un mini-tiempo interno suficiente para un presente mínimo, queda abierto hasta qué punto la experiencia plena exige además continuidad en bucle cerrado (§9.2) y anclaje exógeno (§6), así como cómo calibrar experimentalmente el escalar de conciencia en sistemas basales (Niveles 1–2) frente a reguladores desconectados.

---

## 12. Referencias principales

1. **Conant, R. C., & Ashby, W. R. (1970).** *Every good regulator of a system must be a model of that system.* Int. J. Systems Science, 1(2), 89–97.
2. **Touchette, H., & Lloyd, S. (2000).** *Information-theoretic limits of control.* Phys. Rev. Lett., 84(6), 1156–1159.
3. **Baars, B. (1988)**; **Dehaene, S., Lau, H., & Kouider, S. (2017).** *What is consciousness, and could machines have it?* Science, 358(6362), 486–492; **Lamme, V. A. F. (2006).** *Towards a true neural stance on consciousness.* Trends Cogn. Sci., 10(11), 494–501; **Tononi, G., Boly, M., Massimini, M., & Koch, C. (2016).** *Integrated information theory: from consciousness to its physical substrate.* Nat. Rev. Neurosci., 17, 450–461; **Weiskrantz, L. (1986).** *Blindsight: A Case Study and Implications.* Oxford University Press.
4. **Damasio, A. (1999).** *The Feeling of What Happens*; **Man, K., & Damasio, A. (2019).** *Homeostasis and soft robotics in the design of feeling machines.* Nat. Mach. Intell., 1, 446–452; **Solms, M. (2021).** *The Hidden Spring: A Journey to the Source of Consciousness*; **Friston, K. (2010).** *The free-energy principle.* Nat. Rev. Neurosci., 11, 127–138; **Seth, A. (2021).** *Being You.*
5. **Keramati, M., & Gutkin, B. (2014).** *Homeostatic reinforcement learning for integrating reward collection and physiological stability.* eLife, 3, e04811; **Joffily, M., & Coricelli, G. (2013).** *Emotional valence and the free-energy principle.* PLoS Comput. Biol., 9(6), e1003094; **Hesp, C., Smith, R., Parr, T., Allen, M., Friston, K. J., & Ramstead, M. J. D. (2021).** *Deeply felt affect: The emergence of valence in deep active inference.* Neural Comput., 33(2), 398–446.
6. **Graziano, M. S. A. (2013).** *Consciousness and the Social Brain* (Attention Schema Theory); **Cleeremans, A. (2011).** *The Radical Plasticity Thesis.* Front. Psychol., 2, 86.
7. **Debreu, G. (1954)**; **von Neumann, J., & Morgenstern, O. (1944).** *Theory of Games and Economic Behavior.*
8. **Russell, J. A. (1980)**; **Cabanac, M. (1992)**; **Glimcher, P. (2003)**; **Padoa-Schioppa, C. (2011)**; **Csikszentmihalyi, M. (1990).** *Flow*; **Fanselow, M. S. (1994).** *Neural organization of the defensive behavior system responsible for fear.* Psychonomic Bulletin & Review, 1(4), 429–438.
9. **Gallup, G. G. (1970).** *Chimpanzees: Self-recognition.* Science, 167(3914), 86–87; **von Holst, E., & Mittelstaedt, H. (1950).** *Das Reafferenzprinzip.* Naturwissenschaften, 37(20), 464–476; **Kihlstrom, J. F. (1987).** *The cognitive unconscious.* Science, 237(4821), 1445–1452; **Beecher, H. K. (1946).** *Pain in men wounded in battle.* Annals of Surgery, 123(1), 96–105; **Berthier, M., Starkstein, S., & Leiguarda, R. (1988).** *Asymbolia for pain: a sensory-limbic disconnection syndrome.* Ann. Neurol., 24(1), 41–49; **Rainville, P., Duncan, G. H., Price, D. D., Carrier, B., & Bushnell, M. C. (1997).** *Pain affect encoded in human anterior cingulate but not somatosensory cortex.* Science, 277(5328), 968–971.
10. **Nagel, T. (1986).** *The View from Nowhere*; **Loar, B. (1990)**; **Papineau, D. (2002)**; **Balog, K. (2012)** (*Phenomenal Concept Strategy*); **Chalmers, D. J. (2018).** *The Meta-Problem of Consciousness.* J. Conscious. Stud., 25(9–10), 6–61; **Dennett, D. (1991)**; **Frankish, K. (2016)**; **Metzinger, T. (2003)**; **Block, N. (2007).** *Consciousness, accessibility, and the mesh between psychology and neuroscience.* BBS, 30(5–6), 481–499; **Parfit, D. (1984).** *Reasons and Persons.*
11. **Levin, M. (2019).** *The Computational Boundary of a 'Self'.* Front. Psychol., 10, 2688; **Dexter, J. P., Prabakaran, S., & Gunawardena, J. (2019).** *Current Biology*, 29(24), 4323–4329.
12. **Xu, G., Yuksekgonul, M., & Zou, J. (2026, preprint).** *Sparse Reward Subsystem in Large Language Models.* arXiv:2602.00986; **Elhage, N., et al. (2021).** *A Mathematical Framework for Transformer Circuits.* Transformer Circuits Thread.
13. **Han, A. Q., Chalmers, D. J., & Izmailov, P. (2026, preprint).** *How's it going? Reinforcement learning in language models recruits a functional welfare axis.* arXiv:2605.30232.
14. **Berg, C., & Kaiser, C. (2026, preprint).** *Language Models Act on Hidden Valence.* arXiv:2609.35591.
15. **Tagliabue, V., Dung, L., & Berg, C. (2026, preprint).** *The Pain Axis: LLMs Represent Self-Directed Harm and Act on It.* arXiv:2609.16247v2.
16. **Jhaveri, R., Johnson, J., Pandey, P. S., & Africa, D. D. (2026, preprint).** *Functional Welfare for AI Safety.* arXiv:2610.22460.
17. **Xie, Y., Zhang, H., & Wang, L. (2026).** *Chunking: What working memory gains and loses.* Current Biology, 36(20), R1076–R1078; **Barrett, L. F., & Miller, E. K. (2026).** *Categorization is baked into the brain.* Nat. Rev. Neurosci., 27.
18. **Carbonell Martínez, M. R. (2026).** *SOMA: Sovereign Operating Memory Architecture.* Zenodo, DOI: 10.5281/zenodo.19354872. — *Empathy Alignment and Computational Valence.* `github.com/mcarbonell/empathy-alignment`. — *Consciousness & Computational Valence Experiments.* `github.com/mcarbonell/consciousness-valence-experiments`.
