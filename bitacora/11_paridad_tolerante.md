# 11 · Paridad tolerante a empates con *teacher forcing*

**Fecha:** 2026-12-17 · **Código:** `export/templates/reference_v110.py` (`check`, `forced_argmax`), `export/42_make_golden.py`, `bench/tinyomni_bench.cpp`

## Problema
La prueba de paridad del plan exige que el teléfono reproduzca los primeros 32 tokens del golden en ≥ 4 de 5 casos. Pero:
- los golden tienen **casi empates**: el margen mínimo entre el primer y el segundo logit es de 0.03 a 0.2 logits en los 5 casos de v1.1.0-rc;
- el cómputo int8 por bloques (`accuracy_level=4`) y los kernels de otra arquitectura cambian el redondeo.

En x86, solo con cambiar la optimización de ORT a `BASIC`, 3 de los 10 casos golden (q4 y q8) cambian su secuencia. En ARM, con otros kernels, se esperan más volteos. Dos volteos legítimos bastarían para reprobar el 4/5 sin que haya ningún error en la app.

## Diseño
El golden guarda, para cada uno de los primeros 32 pasos, el primer candidato, el segundo y su margen en `logits` (`trace_32` en `expected.json`). La comparación se hace con *teacher forcing*:
1. Se alimentan al decoder los tokens del golden, en vez de los propios.
2. En **cada** paso, el argmax del dispositivo debe ser el primer candidato del golden.
3. Solo se perdona que elija el **segundo** candidato, y solo en pasos donde el margen del golden era menor que `tie_margin = 0.5` logits (una razón de probabilidades ≤ 1.65).
4. Un caso pasa si pasan todos sus pasos. El criterio del paquete sigue siendo ≥ 4 de 5 casos, más las tolerancias de los encoders.

El *teacher forcing* evita que un volteo legítimo temprano oculte los pasos siguientes: se comparan todos los pasos bajo la misma historia. Para la alumna es fácil de implementar: le da al decoder los tokens de `expected.json` en vez de los suyos.

## Validación (x86, candidato v1.1.0-rc)
| Ejecución | Resultado | Pasos aceptados por empate |
|---|---|---|
| Referencia (`ALL`, 4 hilos) | 5/5 casos | ninguno |
| q4, optimización `BASIC`, 1 hilo | 5/5 | d2 paso 0 (margen 0.051), p3 paso 9 (0.121) |
| q8, optimización `BASIC`, 1 hilo | 5/5 | p3 paso 8 (0.101) |
| Binario C++ (el mismo de Android), q4 y q8 | 10/10 (todos los pasos idénticos) | ninguno |

### Controles negativos: errores típicos de implementación
| Error simulado | ¿La paridad lo detecta? | Cómo |
|---|---|---|
| Imagen en BGR en vez de RGB | **sí** | features de imagen fuera de tolerancia (5/5 casos) |
| Estados DeltaNet reiniciados en cada paso | **sí** | solo coincide 1 de N pasos |
| Posición de decode = S (sin la compresión M-RoPE) | no | tokens idénticos |
| Posición de decode que no avanza | no | tokens idénticos |
| Decoder q4 (GPTQ) contra los golden de q8 | pasa 4/5 | ambas son cuantizaciones válidas del mismo modelo: solo difieren en casi empates |

## Lectura
1. **La prueba detecta los errores que rompen el modelo** (preprocesamiento, estados) y tolera las diferencias numéricas legítimas entre kernels.
2. **Hallazgo: el decoder es casi insensible a la posición absoluta en el decode.** Desplazar las posiciones de los tokens generados (+182 en Describir) o congelarlas no cambia ni un token en 82 pasos. Es coherente con la arquitectura:
   - el *rotary* es parcial: 64 de las 256 dimensiones de cada cabeza;
   - θ = 10⁷;
   - solo 6 de las 24 capas usan atención; las 18 DeltaNet no tienen posiciones.

   La «trampa nº 1» del contrato (usar `next_position`) sigue siendo la práctica correcta, pero un error ahí no se notaría en salidas cortas. Queda documentado.
3. La prueba no distingue entre variantes cuantizadas del mismo modelo, y no debe hacerlo: no es su propósito.

## Decisión
`tie_margin = 0.5` es `[propuesto]`. Se confirma con la ronda B en ARM: si un caso falla con un margen apenas superior, se revisa con los datos.
