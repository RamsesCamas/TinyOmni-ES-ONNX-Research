# 1.3 Plantilla y posiciones para Preguntar (10 casos de VizWiz-val, PyTorch fp32, greedy)

- A = «Responde en español a la pregunta del audio sobre la imagen.»
- B = «¿Qué puedes ver en esta imagen?» (plantilla del entrenamiento)
- C_ref = la pregunta como texto, igual que en el entrenamiento. **No es viable en la app** (requeriría ASR); solo sirve de referencia.
- 1d = posiciones secuenciales (lo que vio Preguntar en la Phase 2); mrope = M-RoPE nativo.
- Audio: edge-tts es-MX-DaliaNeural → 16 kHz → relleno a 30 s. Prefill ≈ 1725 tokens.

## VizWiz_val_00000011: «¿De qué color es esto?» (VizWiz: *white*)

| Condición | Respuesta |
|---|---|
| A_1d | Acercamiento de un pañuelo de tela sobre una mesa de madera |
| A_mrope | Acercamiento de un pañuelo de tela sobre una mesa de madera |
| B_1d | Acercamiento de un pañuelo de tela sobre una mesa de madera |
| B_mrope | Acercamiento de un pañuelo de tela sobre una mesa de madera |
| C_ref_1d | Acercamiento de un pañuelo de baño sobre una mesa de madera |
| C_ref_mrope | Acercamiento de un pañuelo de tela sobre una mesa de madera |
| describir | Acercamiento de un pañuelo de tela sobre una mesa de madera |

## VizWiz_val_00000170: «¿De qué color es esta falda?» (VizWiz: *blue*)

| Condición | Respuesta |
|---|---|
| A_1d | Imagen de fondo azul con líneas horizontales |
| A_mrope | Fondo azul con líneas horizontales |
| B_1d | Vista de fondo de un tablero de madera con líneas horizontales |
| B_mrope | Vista de fondo de un tablero de madera con líneas horizontales |
| C_ref_1d | Falda de color azul con líneas horizontales |
| C_ref_mrope | Falda azul con líneas horizontales |
| describir | Fondo azul con líneas horizontales |

## VizWiz_val_00000002: «¿Cuál es el título de este libro?» (VizWiz: *dog years*)

| Condición | Respuesta |
|---|---|
| A_1d | Foto de libro con texto en español |
| A_mrope | Foto de libro con texto en español |
| B_1d | Foto de una libreta con texto en español |
| B_mrope | Foto de libro con texto en español |
| C_ref_1d | Título de libro con foto de un hombre y un perro |
| C_ref_mrope | Título de libro con foto de un hombre y un perro |
| describir | Foto de una hoja de papel con texto en español y un logo de una biblioteca |

## VizWiz_val_00000028: «¿Es una mujer?» (VizWiz: *yes*)

| Condición | Respuesta |
|---|---|
| A_1d | Mujer con camisa rosa y pantalones de pijama en cocina |
| A_mrope | Mujer con camisa rosa y pantalones de pijama en cocina |
| B_1d | Mujer con camisa rosa y pantalones de pijama en cocina |
| B_mrope | Mujer con camisa rosa y pantalones de pijama en cocina |
| C_ref_1d | Mujer con camisa rosa y pantalones de pijama en cocina |
| C_ref_mrope | Mujer con camisa rosa y pantalones de pijama en cocina |
| describir | Personas en cocina con fondo de madera y un refrigerador blanco |

## VizWiz_val_00000057: «¿Qué hay en la funda de la almohada?» (VizWiz: *texas*)

| Condición | Respuesta |
|---|---|
| A_1d | Acercamiento de una cama con un almohadón de color naranja con la palabra Texas y un leopardo |
| A_mrope | Acercamiento de una cama con un almohadón de color naranja con la palabra Texas y un leopardo |
| B_1d | Acercamiento de una cama con un almohadón de color naranja con la palabra Texas y un leopardo |
| B_mrope | Acercamiento de una cama con un almohadón de color naranja con la palabra Texas y un leopardo |
| C_ref_1d | Acercamiento de una funda de almohada con un león de Texas |
| C_ref_mrope | Acercamiento de una almohada con un logo de Texas |
| describir | Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS |

## VizWiz_val_00000203: «¿Está abierta la pantalla de la laptop?» (VizWiz: *yes*)

| Condición | Respuesta |
|---|---|
| A_1d | Laptop con pantalla encendida y teclado con luz de fondo |
| A_mrope | Laptop con pantalla encendida y teclado con luz de fondo |
| B_1d | Laptop con pantalla encendida y teclado, luz de fondo |
| B_mrope | Laptop con pantalla encendida y teclado, luz de fondo |
| C_ref_1d | Pantalla de laptop con una ventana de diálogo de escritorio |
| C_ref_mrope | Pantalla de laptop con una ventana de diálogo de escritorio |
| describir | Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones |

## VizWiz_val_00000302: «¿Qué playera es esta?» (VizWiz: *minnesota twins*)

| Condición | Respuesta |
|---|---|
| A_1d | T-shirt de un equipo de fútbol con el logo de Minnesota y el texto "91 Wins" |
| A_mrope | T-shirt con logotipo de un equipo de fútbol con el logotipo de Minnesota y el año 91 |
| B_1d | T-shirt con logotipo de un equipo de fútbol con el logotipo de Minnesota y el año 91 |
| B_mrope | T-shirt con logotipo de un equipo de fútbol con el logotipo de Minnesota y el año 91 |
| C_ref_1d | Taza de fútbol con letras en rojo y verde sobre un material blanco |
| C_ref_mrope | T-shirt con logotipo de Minnesota Twins de 91 |
| describir | T-shirt con un logotipo de un equipo de fútbol con el logotipo de la Minnesota Twins y el año 91 |

## VizWiz_val_00000547: «¿Qué tipo de teléfono es este?» (VizWiz: *blackberry*)

| Condición | Respuesta |
|---|---|
| A_1d | Tela de un teléfono antiguo con teclado de teclado |
| A_mrope | Tela de un teléfono negro con teclado de teclado |
| B_1d | Tela de un teléfono de bolsillo con teclado de teclado en un fondo naranja |
| B_mrope | Tela de un teléfono de bolsillo con teclado de teclado |
| C_ref_1d | Tela de un teléfono antiguo con teclado de teclado |
| C_ref_mrope | Tela de un teléfono antiguo con teclado de teclado |
| describir | Tela de un teléfono antiguo con teclado de teclado de la izquierda |

## VizWiz_val_00000096: «¿Esto tiene cafeína o es descafeinado?» (VizWiz: *caffeinated*)

| Condición | Respuesta |
|---|---|
| A_1d | Caja de Pepsi sobre el vientre de un hombre |
| A_mrope | Canasta de Pepsi sobre el vientre de un hombre |
| B_1d | Caja de Pepsi sobre el abdomen de un hombre |
| B_mrope | Canasta de Pepsi sobre el vientre de un hombre |
| C_ref_1d | Caneta de Pepsi sobre el abdomen de un hombre con pelo largo |
| C_ref_mrope | Caneta de Pepsi sobre el vientre de un hombre |
| describir | Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón |

## VizWiz_val_00002311: «¿De qué denominación es este billete?» (VizWiz: *20*)

| Condición | Respuesta |
|---|---|
| A_1d | Foto de un billete de 20 dólares |
| A_mrope | Foto de un billete de 20 dólares |
| B_1d | Foto de un billete de 20 dólares con fondo de terciopelo |
| B_mrope | Foto de un billete de 20 dólares |
| C_ref_1d | Billete de 20 dólares |
| C_ref_mrope | Billete de 20 dólares |
| describir | Foto de un número de dinero en blanco con verde |
