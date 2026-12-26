

# Revisión del programa experimental: tareas para el agente

## Contexto
Esta revisión la hizo Claude a partir de la síntesis v2.7, los volúmenes III y IV y el informe de resultados. **No ha visto el código, los datos ni los prompts.** Las sospechas sobre el diseño son hipótesis: compruébalas en el repositorio antes de corregir nada, y si alguna es falsa, anótalo.

## Reglas
- No reinterpretar un fallo como confirmación parcial.
- No cambiar umbrales después de ver resultados.
- Conservar los resultados antiguos, marcados como históricos.
- Informar de todo lo que se ejecute, incluidos los nulos.

## 1. Inventario de sondas (primero)
- [ ] Tabla con cada experimento, script, hash de la sonda, fecha y si es anterior o posterior a `d4e400c` (arreglo del *split*).
- [ ] Marcar como **pendiente de réplica** todo lo anterior al arreglo.
- Motivo: las sondas originales tenían su mejor capa en la 0 (`1p`, `lex`, `self`) con AUROC 1,000, y el +42,1 pp de H11d no sobrevivió (+4,1 pp).

## 2. Validez de la sonda
- [ ] Pares mínimos, todos sobre el propio modelo y con la misma sintaxis, que varíen solo la consecuencia (buena, mala, irrelevante), incluidos casos sin palabras afectivas.
- [ ] Revisar la escala: en E2, E5 y E10 `s_1p_orth` está entre −3 y −10 z, también en calma. Comprobar respecto a qué se normaliza y si esos prompts quedan fuera de distribución.

## 3. Controles por experimento
- [ ] **E5:** OLMo `vanilla` da r = −0,47, frente a −0,58 en SOMA sin directiva. Comprobar qué ve `vanilla`. Desacoplar la presión del turno y de la longitud del contexto (presión que sube, baja y aleatoria).
- [ ] **E9 v2:** añadir la misma situación sobre un tercero. Vigilar el techo (`P(Dest)` basal = 1,000 en Qwen).
- [ ] **E10:** añadir una memoria inventada escrita como propia, para separar continuidad de referente.
- [ ] **E4-LLM:** el efecto es un salto de nivel, no la convexidad predicha. Informarlo así y separar la semántica de «borrado permanente» de la irreversibilidad.
- [ ] **E8:** repetir el ajuste con decisiones sin conflicto y con un modelo base, para ver si la sigmoide es propia de la arquitectura.
- [ ] **E1 / H11d:** comparar contra al menos 20 direcciones aleatorias, no una (una sola movió +19,8 pp). Para la ablación, usar un borrado que elimine de verdad la lectura (p. ej., LEACE o proyección iterativa) y verificarlo con una sonda nueva.

## 4. Pre-registro
Antes de relanzar, escribir y fechar para cada experimento:
- [ ] La métrica principal (una).
- [ ] El tamaño mínimo de efecto y su signo.
- [ ] Cuántas familias deben cumplirlo (propuesta: 3 de 3 para «confirmado»; con menos, «no replicado»).
- [ ] Los controles que anulan el resultado si fallan.
- [ ] La corrección por comparaciones múltiples.

## 5. Relanzamiento
- [ ] Congelar las sondas y ejecutar todo con un solo comando.
- [ ] Escalar a `n_pairs = 200` solo después de resolver los puntos 2 y 3.

## 6. Correcciones en los textos
- [ ] §7 de la síntesis: no afirmar que los LLM «poseen» V₁ₚ. El control causal está abierto.
- [ ] E1: retirar «disociación fuerte». Ablacionar `lex` quita más margen (16 logits) que `self` (14).
- [ ] E5: retirar «3/3 rastrea su propia presión» hasta completar el control.
- [ ] Vol. IV: cambiar «garantiza matemáticamente» y «se erradica de raíz» por formulaciones condicionales. El *stop-gradient* no impide la causalidad inversa, porque las dos sondas comparten `h_mid`.
- [ ] Verificar cada referencia de 2026 y cada cifra citada contra el original. Comprobar en particular cómo se describe Betley et al.

## 7. Publicación
Propuesta: un artículo corto sobre una dirección autorreferencial decodificable y si su efecto causal replica entre familias. El titular se decide **después** del relanzamiento. Sin qualia ni marco general.

## Qué entregar
1. El inventario de sondas.
2. Las sospechas confirmadas y descartadas, con evidencia.
3. El pre-registro, para que Mario lo apruebe antes de gastar GPU.