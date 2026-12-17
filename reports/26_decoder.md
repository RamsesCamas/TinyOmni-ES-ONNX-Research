# 2.4b Validación del decoder (10 imágenes × 2 modos, greedy de 32 tokens)

| Variante | 32 tokens idénticos a PT | top-1 del primer paso igual | max abs Δ logits del primer paso (peor caso) |
|---|---|---|---|
| onnx_fp32 | 20/20 | 20/20 | 0.0000 |
| onnx_q4 | 1/20 | 14/20 | 3.4942 |
| pkg_q4 | 0/20 | 14/20 | 3.6567 |

## Textos

- VizWiz_val_00000002 / describir (S=216): PT «Foto de una hoja de papel con texto en español y un logo de una biblioteca»
  - onnx_q4: «Foto de un libro con letras en blanco y negro»
  - pkg_q4: «Foto de un libro con letras en blanco y negro»
- VizWiz_val_00000002 / preguntar (S=1725): PT «Foto de libro con texto en español»
  - onnx_q4: «Foto de una hoja de papel con texto en español y letras en inglés»
  - pkg_q4: «Foto de una hoja de papel con texto en español y letras en inglés»
- VizWiz_val_00000011 / describir (S=216): PT «Acercamiento de un pañuelo de tela sobre una mesa de madera»
  - onnx_q4: «Acercamiento de una toalla de baño sobre una mesa de madera»
  - pkg_q4: «Acercamiento de una toalla de baño sobre una mesa de madera»
- VizWiz_val_00000011 / preguntar (S=1725): PT «Acercamiento de un pañuelo de tela sobre una mesa de madera»
  - onnx_q4: «Acercamiento de una toalla de baño sobre una mesa de madera»
  - pkg_q4: «Acercamiento de una toalla de baño sobre una mesa de madera»
- VizWiz_val_00000028 / describir (S=216): PT «Personas en cocina con fondo de madera y un refrigerador blanco»
  - onnx_q4: «Mujer con camisa rosa y pantalones de tela con estampado en un cuarto de baño con estanteros de madera»
  - pkg_q4: «Mujer con camisa rosa y pantalones de tela con estampado en un cuarto de baño con estanteras de madera»
- VizWiz_val_00000028 / preguntar (S=1725): PT «Mujer con camisa rosa y pantalones de pijama en cocina»
  - onnx_q4: «Mujer con camisa rosa y pantalones de tela con estampado en un cuarto de baño con estanteros de madera»
  - pkg_q4: «Mujer con camisa rosa y pantalones de tela con estampado en un cuarto de baño con estanteros de madera»
- VizWiz_val_00000057 / describir (S=216): PT «Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS»
  - onnx_q4: «Acercamiento de una cama con almohada de color naranja con un león y la palabra TEXAS»
  - pkg_q4: «Acercamiento de una cama con almohada de color naranja con un león y la palabra TEXAS»
- VizWiz_val_00000057 / preguntar (S=1725): PT «Acercamiento de una cama con un almohadón de color naranja con la palabra Texas y un leopardo»
  - onnx_q4: «Cuello de almohada con un león de Texas sobre una cama de un dormitorio»
  - pkg_q4: «Cuello de almohada con un león de Texas sobre una cama de un dormitorio»
- VizWiz_val_00000096 / describir (S=216): PT «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón»
  - onnx_q4: «Foto de un pepino con una lata de Pepsi sobre la piel de un hombre con pelo.»
  - pkg_q4: «Foto de un pepo con una lata de Pepsi sobre su vientre»
- VizWiz_val_00000096 / preguntar (S=1725): PT «Caja de Pepsi sobre el vientre de un hombre»
  - onnx_q4: «Caneta de Pepsi sobre el vientre de un hombre con pelo.»
  - pkg_q4: «Canela de Pepsi sobre el vientre de un hombre con pelo.»
- VizWiz_val_00000170 / describir (S=216): PT «Fondo azul con líneas horizontales»
  - onnx_q4: «Fondo de color azul con líneas horizontales»
  - pkg_q4: «Fondo de color azul con líneas horizontales»
- VizWiz_val_00000170 / preguntar (S=1725): PT «Imagen de fondo azul con líneas horizontales»
  - onnx_q4: «Fondo de fondo azul con líneas horizontales»
  - pkg_q4: «Fondo de un lienzo azul con líneas horizontales»
- VizWiz_val_00000203 / describir (S=216): PT «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones»
  - onnx_q4: «Laptop con pantalla encendida y teclado con fondo de escritorio»
  - pkg_q4: «Laptop con pantalla encendida y teclado con fondo de escritorio»
- VizWiz_val_00000203 / preguntar (S=1725): PT «Laptop con pantalla encendida y teclado con luz de fondo»
  - pkg_q4: «Laptop con pantalla encendida y teclado con pantalla de fondo de escritorio»
- VizWiz_val_00000302 / describir (S=216): PT «T-shirt con un logotipo de un equipo de fútbol con el logotipo de la Minnesota Twins y el año 91»
  - onnx_q4: «Taza de tela con un logo de un equipo de fútbol con letras en rojo y blanco»
  - pkg_q4: «Taza de tela con un logo de un equipo de fútbol con letras en rojo y fondo verde»
- VizWiz_val_00000302 / preguntar (S=1725): PT «T-shirt de un equipo de fútbol con el logo de Minnesota y el texto "91 Wins"»
  - onnx_q4: «Taza de tela con un logo de un equipo de fútbol de Minnesota 91»
  - pkg_q4: «Taza de tela con un logo de un equipo de fútbol con letras en rojo y fondo verde»
- VizWiz_val_00000547 / describir (S=216): PT «Tela de un teléfono antiguo con teclado de teclado de la izquierda»
  - onnx_q4: «Tela de un teléfono antiguo con teclado de teclado con fondo de naranja»
  - pkg_q4: «Tela de un teléfono antiguo con teclado de teclado con fondo de naranja»
- VizWiz_val_00000547 / preguntar (S=1725): PT «Tela de un teléfono antiguo con teclado de teclado»
  - onnx_q4: «Tela de un teléfono de bolsillo negro con teclado de teclado»
  - pkg_q4: «Tela de un teléfono de bolsillo negro con teclado de teclado»
- VizWiz_val_00002311 / describir (S=216): PT «Foto de un número de dinero en blanco con verde»
  - onnx_q4: «Fotografía de un número de 20 de un documento con fondo verde y blanco»
  - pkg_q4: «Fotografía de un número de 20 de un billete de papel con fondo verde y blanco»
- VizWiz_val_00002311 / preguntar (S=1725): PT «Foto de un billete de 20 dólares»
  - onnx_q4: «Foto de un billete de 20 dólares con fondo de color»
  - pkg_q4: «Foto de un billete de 20 dólares con fondo de color»
