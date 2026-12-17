# 2.4c Variantes de cuantización del decoder (10 imágenes × 2 modos, greedy de 32 tokens, embeddings exactos)

| Variante | decoder.onnx_data (MB) | 32 tokens idénticos a PyTorch fp32 | top-1 del primer paso igual |
|---|---|---|---|
| q4 | 486 | 1/20 | 14/20 |
| q4_head8 | 617 | 0/20 | 16/20 |
| q8 | 874 | 16/20 | 20/20 |

## Textos distintos de PyTorch

### q4
- VizWiz_val_00000002/describir: PT «Foto de una hoja de papel con texto en español y un logo de una biblioteca» → «Foto de un libro con letras en blanco y negro»
- VizWiz_val_00000002/preguntar: PT «Foto de libro con texto en español» → «Foto de una hoja de papel con texto en español y letras en inglés»
- VizWiz_val_00000011/describir: PT «Acercamiento de un pañuelo de tela sobre una mesa de madera» → «Acercamiento de una toalla de baño sobre una mesa de madera»
- VizWiz_val_00000011/preguntar: PT «Acercamiento de un pañuelo de tela sobre una mesa de madera» → «Acercamiento de una toalla de baño sobre una mesa de madera»
- VizWiz_val_00000028/describir: PT «Personas en cocina con fondo de madera y un refrigerador blanco» → «Mujer con camisa rosa y pantalones de tela con estampado en un cuarto de baño con estanteros de madera»
- VizWiz_val_00000028/preguntar: PT «Mujer con camisa rosa y pantalones de pijama en cocina» → «Mujer con camisa rosa y pantalones de tela con estampado en un cuarto de baño con estanteros de madera»
- VizWiz_val_00000057/describir: PT «Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS» → «Acercamiento de una cama con almohada de color naranja con un león y la palabra TEXAS»
- VizWiz_val_00000057/preguntar: PT «Acercamiento de una cama con un almohadón de color naranja con la palabra Texas y un leopardo» → «Cuello de almohada con un león de Texas sobre una cama de un dormitorio»
- VizWiz_val_00000096/describir: PT «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón» → «Foto de un pepino con una lata de Pepsi sobre la piel de un hombre con pelo.»
- VizWiz_val_00000096/preguntar: PT «Caja de Pepsi sobre el vientre de un hombre» → «Caneta de Pepsi sobre el vientre de un hombre con pelo.»
- VizWiz_val_00000170/describir: PT «Fondo azul con líneas horizontales» → «Fondo de color azul con líneas horizontales»
- VizWiz_val_00000170/preguntar: PT «Imagen de fondo azul con líneas horizontales» → «Fondo de fondo azul con líneas horizontales»
- VizWiz_val_00000203/describir: PT «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones» → «Laptop con pantalla encendida y teclado con fondo de escritorio»
- VizWiz_val_00000302/describir: PT «T-shirt con un logotipo de un equipo de fútbol con el logotipo de la Minnesota Twins y el año 91» → «Taza de tela con un logo de un equipo de fútbol con letras en rojo y blanco»
- VizWiz_val_00000302/preguntar: PT «T-shirt de un equipo de fútbol con el logo de Minnesota y el texto "91 Wins"» → «Taza de tela con un logo de un equipo de fútbol de Minnesota 91»
- VizWiz_val_00000547/describir: PT «Tela de un teléfono antiguo con teclado de teclado de la izquierda» → «Tela de un teléfono antiguo con teclado de teclado con fondo de naranja»
- VizWiz_val_00000547/preguntar: PT «Tela de un teléfono antiguo con teclado de teclado» → «Tela de un teléfono de bolsillo negro con teclado de teclado»
- VizWiz_val_00002311/describir: PT «Foto de un número de dinero en blanco con verde» → «Fotografía de un número de 20 de un documento con fondo verde y blanco»
- VizWiz_val_00002311/preguntar: PT «Foto de un billete de 20 dólares» → «Foto de un billete de 20 dólares con fondo de color»

### q4_head8
- VizWiz_val_00000002/describir: PT «Foto de una hoja de papel con texto en español y un logo de una biblioteca» → «Foto de una hoja de papel con texto y un dibujo de un hombre con un perro»
- VizWiz_val_00000002/preguntar: PT «Foto de libro con texto en español» → «Foto de una hoja de papel con texto y fecha de fecha de fecha de fecha de fecha de fecha de fecha de fecha de fecha de fecha de fecha de fecha»
- VizWiz_val_00000011/describir: PT «Acercamiento de un pañuelo de tela sobre una mesa de madera» → «Acercamiento de una toalla de baño sobre una mesa de madera»
- VizWiz_val_00000011/preguntar: PT «Acercamiento de un pañuelo de tela sobre una mesa de madera» → «Acercamiento de una toalla de baño sobre una mesa de madera»
- VizWiz_val_00000028/describir: PT «Personas en cocina con fondo de madera y un refrigerador blanco» → «Mujer con camisa rosa y pantalones de tela con estampado en la cocina»
- VizWiz_val_00000028/preguntar: PT «Mujer con camisa rosa y pantalones de pijama en cocina» → «Mujer con camisa rosa y pantalones de tela con estampado en una cocina»
- VizWiz_val_00000057/describir: PT «Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS» → «Cuello de lomo de un almohadilla con la palabra Texas en blanco sobre fondo de color naranja sobre una cama con almohada blanca»
- VizWiz_val_00000057/preguntar: PT «Acercamiento de una cama con un almohadón de color naranja con la palabra Texas y un leopardo» → «Cuello de almohada con texto de Texas sobre una cama de un dormitorio»
- VizWiz_val_00000096/describir: PT «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón» → «Caja de Pepsi sobre el vientre de un hombre con pelo.»
- VizWiz_val_00000096/preguntar: PT «Caja de Pepsi sobre el vientre de un hombre» → «Caja de Pepsi sobre el vientre de un hombre con pelo.»
- VizWiz_val_00000170/describir: PT «Fondo azul con líneas horizontales» → «Fondo de color azul con líneas horizontales»
- VizWiz_val_00000170/preguntar: PT «Imagen de fondo azul con líneas horizontales» → «Fondo de un cuadro de pared con líneas horizontales en color azul»
- VizWiz_val_00000203/describir: PT «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones» → «Laptop con pantalla encendida y teclado con fondo de escritorio»
- VizWiz_val_00000203/preguntar: PT «Laptop con pantalla encendida y teclado con luz de fondo» → «Laptop con pantalla encendida y teclado de fondo»
- VizWiz_val_00000302/describir: PT «T-shirt con un logotipo de un equipo de fútbol con el logotipo de la Minnesota Twins y el año 91» → «Taza de tela con un logo de un equipo de fútbol con letras rojas y verdes»
- VizWiz_val_00000302/preguntar: PT «T-shirt de un equipo de fútbol con el logo de Minnesota y el texto "91 Wins"» → «T-shirt de un equipo de fútbol con letras en rojo y fondo verde»
- VizWiz_val_00000547/describir: PT «Tela de un teléfono antiguo con teclado de teclado de la izquierda» → «Tela de un teléfono de bolsillo con teclado de teclado»
- VizWiz_val_00000547/preguntar: PT «Tela de un teléfono antiguo con teclado de teclado» → «Tela de un teléfono de bolsillo negro con teclado de teclado»
- VizWiz_val_00002311/describir: PT «Foto de un número de dinero en blanco con verde» → «Foto de un número de 20 en una moneda con fondo verde y blanco»
- VizWiz_val_00002311/preguntar: PT «Foto de un billete de 20 dólares» → «Foto de un billete de 20 dólares con fondo de color»

### q8
- VizWiz_val_00000096/describir: PT «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón» → «Caja de Pepsi sobre el abdomen de un hombre con pelo y piel en tono marrón»
- VizWiz_val_00000096/preguntar: PT «Caja de Pepsi sobre el vientre de un hombre» → «Caja de Pepsi sobre el vientre de un hombre con pelo largo»
- VizWiz_val_00000203/describir: PT «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones» → «Laptop con pantalla encendida, teclado y escritorio con iconos de aplicaciones»
- VizWiz_val_00000302/preguntar: PT «T-shirt de un equipo de fútbol con el logo de Minnesota y el texto "91 Wins"» → «T-shirt con logotipo de Minnesota Twins de 91 y un logo de la MLB»

