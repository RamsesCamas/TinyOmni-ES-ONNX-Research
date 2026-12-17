# 2.2b Variantes del ViT: calidad de las features y efecto en Describir

10 imágenes 448×448 (VizWiz-val); decoder PyTorch fp32; greedy de 32 tokens.

| Variante | Tamaño (MB) | Coseno medio | Coseno mínimo por token | 32 tokens idénticos a PyTorch |
|---|---|---|---|---|
| oc_fp32 | 402.5 | 1.0000 | 0.9975 | 9/10 |
| oc_fp16 | 205.0 | 1.0000 | 0.9971 | 9/10 |
| oc_q4 | 68.5 | 0.8879 | 0.4349 | 2/10 |
| my_q4 | 71.0 | 0.9156 | 0.4710 | 2/10 |
| my_w8 | 121.9 | 0.9988 | 0.6944 | 7/10 |

## Ejemplos

- **VizWiz_val_00000002**: torch «Foto de una hoja de papel con texto en español y un logo de una biblioteca»
  - oc_fp32: «Foto de una hoja de papel con texto en español y un logo de una biblioteca»
  - oc_fp16: «Foto de una hoja de papel con texto en español y un logo de una biblioteca»
  - oc_q4: «Acercamiento de libro de texto con foto de un hombre y un perro en la nieve»
  - my_q4: «Foto de libro con una foto de un perro y un gato en la calle»
  - my_w8: «Foto de una hoja de papel con texto en español y un logo de una biblioteca»
- **VizWiz_val_00000011**: torch «Acercamiento de un pañuelo de tela sobre una mesa de madera»
  - oc_fp32: «Acercamiento de un pañuelo de tela sobre una mesa de madera»
  - oc_fp16: «Acercamiento de un pañuelo de tela sobre una mesa de madera»
  - oc_q4: «Acercamiento de una toalla de baño sobre una mesa de madera»
  - my_q4: «Acercamiento de un pañuelo de tela sobre una mesa de madera»
  - my_w8: «Acercamiento de un pañuelo de tela sobre una mesa de madera»
- **VizWiz_val_00000028**: torch «Personas en cocina con fondo de madera y un refrigerador blanco»
  - oc_fp32: «Personas en cocina con fondo de madera y un refrigerador blanco»
  - oc_fp16: «Personas en cocina con fondo de madera y un refrigerador blanco»
  - oc_q4: «Personas en cocina con fondo de madera y un refrigerador blanco»
  - my_q4: «Personas en cocina con fondo de madera y un refrigerador blanco»
  - my_w8: «Personas en cocina con fondo de madera y un refrigerador»
- **VizWiz_val_00000057**: torch «Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS»
  - oc_fp32: «Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS»
  - oc_fp16: «Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS»
  - oc_q4: «Acercamiento de un almohadilla con un letrero de Texas sobre una cama»
  - my_q4: «Acercamiento de una cama con un pijama de color naranja con un leopardo y la palabra TEXAS»
  - my_w8: «Acercamiento de una cama con un almohadón de color naranja con un león y la palabra TEXAS»
- **VizWiz_val_00000096**: torch «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón»
  - oc_fp32: «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón»
  - oc_fp16: «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón»
  - oc_q4: «Caja de Pepsi sobre el abdomen de un hombre»
  - my_q4: «Caja de Pepsi sobre el abdomen de un hombre»
  - my_w8: «Caja de Pepsi sobre el vientre de un hombre con pelo y piel en tono marrón»
- **VizWiz_val_00000170**: torch «Fondo azul con líneas horizontales»
  - oc_fp32: «Fondo azul con líneas horizontales»
  - oc_fp16: «Fondo azul con líneas horizontales»
  - oc_q4: «Fondo de color azul con líneas horizontales»
  - my_q4: «Fondo de color azul con líneas horizontales»
  - my_w8: «Fondo azul con líneas horizontales»
- **VizWiz_val_00000203**: torch «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones»
  - oc_fp32: «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones»
  - oc_fp16: «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones»
  - oc_q4: «Laptop con pantalla encendida y teclado con fondo blanco»
  - my_q4: «Laptop con pantalla encendida y teclado, fondo oscuro»
  - my_w8: «Laptop con pantalla encendida, teclado y escritorio de escritorio con iconos de aplicaciones»
- **VizWiz_val_00000302**: torch «T-shirt con un logotipo de un equipo de fútbol con el logotipo de la Minnesota Twins y el año 91»
  - oc_fp32: «T-shirt con un logotipo de un equipo de fútbol con el logotipo de la Minnesota Twins y el año 91»
  - oc_fp16: «T-shirt con un logotipo de un equipo de fútbol con el logotipo de la Minnesota Twins y el año 91»
  - oc_q4: «Taza de cerveza con letras en rojo sobre un material blanco»
  - my_q4: «T-shirt con un logotipo de un equipo de fútbol con el texto "MINNESOTA" y "TWIN 91"»
  - my_w8: «T-shirt de un equipo de fútbol con letras en rojo y verde»
- **VizWiz_val_00000547**: torch «Tela de un teléfono antiguo con teclado de teclado de la izquierda»
  - oc_fp32: «Tela de un teléfono antiguo con teclado de teclado de la izquierda»
  - oc_fp16: «Tela de un teléfono antiguo con teclado de teclado de la izquierda»
  - oc_q4: «Tela de un teléfono antiguo con teclado de teclado de la izquierda»
  - my_q4: «Tela de un teléfono negro con teclado de teclado de la marca BlackBerry»
  - my_w8: «Tela de un teléfono antiguo con teclado de teclado de la izquierda»
- **VizWiz_val_00002311**: torch «Foto de un número de dinero en blanco con verde»
  - oc_fp32: «Foto de un número de dinero en blanco y verde»
  - oc_fp16: «Foto de un número de dinero en blanco y verde»
  - oc_q4: «Foto de un número de dinero en blanco y verde»
  - my_q4: «Foto de un número de dinero en blanco y verde»
  - my_w8: «Foto de un número de dinero en blanco y verde»
