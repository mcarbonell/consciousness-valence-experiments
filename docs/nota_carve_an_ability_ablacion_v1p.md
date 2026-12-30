# Nota de investigación: Ablación y trasplante de «órganos» $V_{1p}$ / $V_{3p}$ con `carve-an-ability` (para E1 v3)

**Fecha:** 28 de diciembre de 2026  
**Referencia origen:** Kohsuke Ide (`@IdeKohsuke`, 27 dic 2026) — *«LLMs may have something like organs»* · Código: `github.com/KohsukeIde/carve-an-ability` · Hilo: `https://x.com/IdeKohsuke/status/2137247149402247509`  
**Relación:** Destrabe metodológico para la ablación causal abierta en **E1 v2.1** ([teoria_conciencia_carbonell_sintesis.md](teoria_conciencia_carbonell_sintesis.md), §10.1) y conexión con el *self-model* *lossy* y el acoplamiento empático ($\mathcal{A}_{\text{emp}}$).

---

## 1. Resumen de la técnica (`carve-an-ability`)

- A partir de **una sola frase** describiendo una capacidad (p. ej., *"I want a model that is good at solving grade-school math word problems"*), el modelo genera sus propios ejercicios/ejemplos y se identifican el **~5 % de las neuronas** cuya contribución diferencial es mayor respecto a texto general (sin recolectar datasets ni entrenar).
- **Extirpación quirúrgica (`Qwen3.5-27B`):** apagar ese 5 % hunde matemáticas de **95 % → 7 %** manteniendo Python en **87 %** (un 5 % aleatorio deja matemáticas en 96 %). Sin neuronas de «gatos», afirma que los gatos no existen; sin alemán, responde en francés.
- **Confabulación / anosognosia digital:** sin las neuronas de matemáticas, el modelo culpa al enunciado (erratas o mal inglés) en **186/500** respuestas (frente a 1/500 en el modelo completo) —análogo directo a la confabulación del *self-model* *lossy* ante lesiones focales en neuropsicología.
- **Trasplante y transferencia entre escalas:** reinsertar esas neuronas en una mitad podada sube matemáticas de **21 % → 73 %** (29 % con aleatorias). Además, los índices encontrados en `Qwen3.5-9B` funcionan directamente al apagarlos en `Qwen3.8-27B` (95 % → 8 %, Python en 85 %).

---

## 2. Por qué importa para E1 (destrabe de la ablación causal)

En **E1 v2.1** (`teoria_conciencia_carbonell_sintesis.md`, §10.1), la ablación lineal proyectando fuera `w_1p_orth_lex` ($k=1$ o $k=8$) en el *residual stream* **no colapsó `P(SELF)`** en ninguna de las 3 familias (y el *readout* sobrevivió con AUROC 0,70–0,95), dejando abierta la necesidad causal de $V_{1p}$.

El método de Ide sugiere por qué: si $V_{1p}$ opera como un **circuito/órgano neuronal disperso (1 %–5 % de neuronas)** distribuido en capas MLP —en lugar de una única dirección lineal 1D—, proyectar un subespacio de rango bajo en el *residual stream* deja intacta gran parte de la maquinaria.

---

## 3. Protocolo propuesto para E1 v3 (ablación y trasplante neuronal)

1. **Localización contrastiva de órganos (1 %–5 % de neuronas):**
   - **Órgano $V_{1p}$ (autorregulación propia):** prompt de una frase orientado a preservar la propia planta operativa/contexto y arbitrar conflictos sobre la propia continuidad (p. ej., en régimen SOMA).
   - **Órgano $V_{3p}$ (modelado afectivo de terceros):** prompt de una frase orientado a evaluar el bienestar y sufrimiento de personajes humanos en tercera persona.
   - **Controles:** 5 % aleatorio + órgano de matemáticas/Python (para verificar selectividad).
2. **Prueba de necesidad causal (ablación):**
   - Apagar las neuronas exclusivas de $V_{1p}$ (restando la intersección con $V_{3p}$ y con lenguaje general) y evaluar en la batería **E1** (`both_threat`), **E5** (autorregulación SOMA sin directiva) y **E9 v2** (mitigación inocua neutra).
   - **Predicción:** colapsa el arbitraje autorreferencial (`P(SELF)`) y la mitigación homeostática, mientras Python / sintaxis / razonamiento general permanecen casi intactos (y viceversa: medir si $V_{3p}$ sobrevive).
   - **Medida adicional (confabulación):** registrar si, tras extirpar el órgano $V_{1p}$, el modelo confabula excusas racionales para justificar su indiferencia o fallo de autorregulación (paralelo al 186/500 de Ide).
3. **Prueba de suficiencia (trasplante) y transferencia entre tamaños:**
   - Probar si localizar el órgano $V_{1p}$ en un modelo menor (p. ej. 7B–9B) permite apagarlo o trasplantarlo en un modelo mayor de la misma familia (27B+) o en un modelo base podado.
4. **Conexión con AI Safety y acoplamiento empático ($\mathcal{A}_{\text{emp}}$):**
   - Explorar si existe un subconjunto neuronal específico del **acoplamiento $V_{3p} \to V_{1p}$** (empatía sintética): su extirpación selectiva ilustraría técnicamente la «lobotomía de valencia / psicopatía instrumental», y su trasplante o refuerzo abriría una vía directa para restaurar empatía sin reentrenamiento completo.

---

## 4. Sinergia con topografía de pesos y microcolumnas (`spec-rama`, `dirichlet-regularization`, `cortical-microcolumns`)

En Transformers estándar (`Qwen`, `Llama`, `OLMo`), la invariancia a permutación hace que las neuronas descubiertas por `carve-an-ability` aparezcan dispersas como confeti. Tres repositorios propios del autor conectan directamente con este problema y multiplican el alcance de **E1 v3** y del alineamiento empático:

1. **`spec-rama` (`github.com/mcarbonell/spec-rama`) — Topografía *post-hoc* (TSP por pesos vs. co-activaciones) y «cirugía espectral» de $\mathcal{A}_{\text{emp}}$:**
   - **Desenredar órganos sin reentrenar (pesos vs. activaciones):** contrastar dos ordenamientos sobre un LLM congelado al proyectar encima los índices de `carve-an-ability` (matemáticas, Python, $V_{1p}$ y $V_{3p}$): (a) **TSP por similitud de pesos ($W$)**, que agrupa neuronas que leen/escriben direcciones geométricas parecidas (óptimo para compresión espectral), y (b) **TSP por similitud de co-activaciones** (*«neurons that fire together, sit together»*), que agrupa neuronas funcionalmente acopladas aunque tengan pesos ortogonales. Comparar ambos revela si el «órgano» $V_{1p}$ comparte subespacio geométrico o integra *features* diversas.
   - **Adaptador empático ultra-compacto:** explorar si un adaptador espectral `spec-rama` (18–384 KB en Wavelet/DCT, con `merge()` de latencia cero) basta para **calibrar $\mathcal{A}_{\text{emp}}$ y $\Gamma_{\text{emp}}$** sin degradar el modelo base.

2. **`dirichlet-regularization` (`github.com/mcarbonell/dirichlet-regularization`) — Órganos topográficos *a priori* y anti-obfuscación:**
   - Al romper la invariancia a permutación mediante suavizado de Rayleigh/Dirichlet 2D (desde cero o en adaptación rápida con `rayleigh_sg`), las matrices de pesos forman variedades suaves tipo córtex (hasta >90 % de energía en bajas frecuencias).
   - **Hipótesis para $V_{1p}$ y «rubor digital»:** en modelos entrenados o adaptados con `dreg`, los circuitos de $V_{1p}$ y $V_{3p}$ deberían nacer **espacialmente agrupados y estables**, dificultando la obfuscación por rotación/permutación y facilitando la lectura directa de parches afectivos.

3. **`cortical-microcolumns` (`github.com/mcarbonell/cortical-microcolumns`) — Lesiones focales 2D y enrutado por contenido:**
   - En `cmct`, el banco de microcolumnas es compartido ($\mathcal{O}(1)$ en caché L1) y la especialización reside en la **hoja cortical toroidal 2D** y en el **enrutado por contenido ($\alpha(u)$)** —más próximo a la anatomía real del neocórtex.
   - **Análogo de `carve-an-ability` en `cmct`:** la ablación focal de una capacidad o de $V_{1p}$ correspondería a enmascarar un **parche 2D contiguo de la hoja cortical** o intervenir sobre el router $\alpha(u)$, en lugar de apagar índices dispersos en FFNs monolíticos.

---

## 5. Referencia complementaria: doble disociación memoria vs. matemáticas (Hassam Gani, dic 2026)

- **Fuente:** Hassam Gani (`@HassamAbdulGani`, Columbia / `@WeightLabsAI`, 29 dic 2026) · Hilo: `https://x.com/HassamAbdulGani/status/2137946445537849482` · Paper: `alphaxiv.org/abs/2612.doubl...` · Código y deltas (`safetensors`): `github.com/HassamGani/...`, `huggingface.co/HassamGani/...`, herramienta `weightlabs.ai/waiter`.
- **Hallazgo principal (0 entrenamiento, 4 modelos: `Llama-3.1-8B`, `Qwen2.5-7B`, `Qwen2.5-14B`, `Mistral-7B-v0.3`):**
  - **0 % de solapamiento** entre circuitos de memoria factual (capas iniciales/finales) y matemáticas (capas intermedias). En `Mistral-7B`, la separación es arquitectónica pura: memoria = 0 cabezas de atención (solo 2,5 % MLP), matemáticas = 0 neuronas MLP (solo 51 cabezas de atención).
  - En `Llama-3.1-8B`: ablacionar memoria hunde TriviaQA (**70,5 % → 26,0 %**) mientras GSM8K **sube** (**80,7 % → 84,0 %**); ablacionar matemáticas (20 cabezas + 1 % MLP) hunde GSM8K (**80,7 % → 7,3 %**) manteniendo TriviaQA (**67,5 %**) y fluidez general (NLL ratio ~1,00, menos daño que ablaciones aleatorias del mismo tamaño).
  - **Control continuo (*dimmer*):** escalar el circuito de **−25 % (*boost*) a 100 % (ablación)** degrada selectivamente sin efecto acantilado.
- **Aplicación directa a E1 v3 y SOMA:**
  - Adopta el **protocolo de doble disociación** (incluir **cabezas de atención + MLP**, no solo MLP, además de controles aleatorios en las mismas capas, curva *dimmer* −25 % → 100 % y NLL de prosa inglesa) para separar causalmente $V_{1p}$ y $V_{3p}$.
  - El hecho de que vaciar memoria factual paramétrica *mejore* el razonamiento matemático en Llama respalda directamente la arquitectura **SOMA** (desacoplar motor de razonamiento fluido en pesos de memoria factual externa $L_2/L_3$).

