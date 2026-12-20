# TinyOmni-ES · app Android

Proyecto de la pasantía: app Android (Kotlin + Jetpack Compose, `minSdk 29`) para TinyOmni-ES.

## Estado (semana 1, días 1–5)

- Proyecto base con un solo módulo `app`, CI de GitHub Actions (pendiente de subir a GitHub) y
  pantalla con `InferenceBackend` + `MockBackend`.
- Motor real en `inference/` con **ONNX Runtime Android 1.32.0** (CPU, q4, 4 hilos):
  - 4 sesiones desde disco (`image_encoder`, `audio_encoder`, `embed_tokens`, `decoder`) y
    `t_load_ms` al cargarlas.
  - Preproceso de imagen 448×448 NHWC (`ImagePreprocess`), WAV PCM16 mono 16 kHz rellenado a
    160 000 muestras (`AudioPcm`).
  - `embed_tokens`, ensamblado de la plantilla de `prompts.json` (`TinyOmniPrompts`), prefill por
    bloques de 256 y estados `present_*` reutilizados como `past_*` sin copiarlos (`TinyOmniEngine`).
  - Bucle greedy con `next_token`, freno de repeticiones 4-grama × 3, máximo 64 tokens, parada en
    los dos EOS y detokenizador byte-level con búfer UTF-8 (`Tokenizer`, `GreedyRules`).
  - `OnnxRuntimeBackend` implementa `InferenceBackend` leyendo foto y WAV de disco; la UI sigue
    usando `MockBackend` (el cableado a la UI es de los días 6–7).
- Pruebas:
  - 32 pruebas unitarias JVM (`testDebugUnitTest`).
  - Pruebas instrumentadas `androidTest` con el golden q4 en `app/src/androidTest/assets/golden/`:
    `GoldenParityTest` (paridad con teacher forcing, `tie_margin` 0.5, exige ≥ 4/5 casos),
    `DetokenizerDeviceTest` (11/11 casos de `detok_cases.json`) y `FotoRealDeviceTest`
    (`foto_laptop_2.jpg` + `pregunta_2.wav` de la cámara de la laptop en `assets/reales/`,
    preprocesados con `ImagePreprocess` y `AudioPcm`; en el emulador da el mismo texto que la PC
    en Describir y Preguntar).
  - Resultado en emulador Pixel_5 (Android 17, x86_64, 4 GB): **5/5 casos OK**, 82/82 pasos
    forzados, 4/5 generaciones idénticas (el caso `d2_almohada` es un casi empate permitido:
    margen 0.0507 < 0.5 y aceptado como `tie_accepted`), detokenizador 11/11 y foto real 2/2.
    Evidencia en `evidencias/semana1/`.

No incluye todavía cámara, micrófono, Room/DataStore, descarga del modelo, TTS ni accesibilidad
(días 6–15 del plan).

## Estructura

```
app/src/main/java/com/tinyomni/app/
├── data/         ModelStorage, Npy (lector .npy)
├── domain/       InferenceMode, InferenceRequest, InferenceResult
├── inference/    InferenceBackend, MockBackend, TinyOmniEngine, OnnxRuntimeBackend,
│                 TinyOmniPrompts, Tokenizer (Detokenizer + Utf8Stream), ImagePreprocess,
│                 AudioPcm, GreedyRules
└── ui/           MainActivity, MainViewModel (StateFlow), MainScreen y tema
app/src/test/           pruebas unitarias JVM y fixture de tokenizer
app/src/androidTest/    GoldenParityTest, DetokenizerDeviceTest, FotoRealDeviceTest,
                        golden q4 y foto real (assets)
evidencias/semana1/     salidas crudas de la corrida en emulador (logs y JSONL)
evidencias/semana1/capturas/  extractos legibles en PNG usados en el reporte de la semana
```

## Compilar y probar

Requisitos: JDK 17 o superior y Android SDK (platform 34).

```bash
./gradlew testDebugUnitTest                    # 32 pruebas unitarias JVM
./gradlew assembleDebug                        # APK debug en app/build/outputs/apk/debug/
./gradlew assembleDebugAndroidTest             # APK de pruebas instrumentadas
```

En Windows:

```powershell
.\gradlew.bat testDebugUnitTest
.\gradlew.bat assembleDebug
.\gradlew.bat assembleDebugAndroidTest
```

## Dónde van los archivos del modelo

No van dentro del APK. En desarrollo se copian a `getExternalFilesDir(null)/models`:

```
models/
├── prompts.json
├── tokenizer.json
└── q4/
    ├── image_encoder.onnx + .onnx_data
    ├── audio_encoder.onnx + .onnx_data
    ├── embed_tokens.onnx + .onnx_data
    └── decoder.onnx + .onnx_data
```

`ModelStorage` comprueba si una variante está completa.

## Pruebas instrumentadas (teléfono o emulador)

`GoldenParityTest` y `DetokenizerDeviceTest` leen los modelos de
`/sdcard/Android/data/com.tinyomni.app/files/models/` (externo de la app), no de los assets.
En el emulador Pixel_5 se copió q4 desde `/data/local/tmp/tinyomni/pkg/onnx/q4` y se pasaron
`prompts.json` y `tokenizer.json` con `adb push`; después hubo que ajustar el dueño de los
archivos al UID de la app (`adb root` + `chown -R <uid>:ext_data_rw .../models`) porque si no
la app no los veía bajo `/sdcard/Android/data/`.

```powershell
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell am instrument -w -r com.tinyomni.app.test/androidx.test.runner.AndroidJUnitRunner
```

`connectedDebugAndroidTest` de Gradle desinstala la app al terminar y borra `Android/data`, así
que en ese flujo habría que volver a copiar los modelos después de instalar. El resultado de
cada corrida se escribe también en `files/resultados/` del dispositivo
(`parity_q4_<fecha>.jsonl`, `detok_device_<fecha>.jsonl` y `fotos_reales_<fecha>.jsonl`).

## Próximos pasos (días 6–10)

1. Captura con CameraX y AudioRecord (16 kHz mono, máximo 10 s, relleno con ceros).
2. Flujo de un gesto en la UI y cableado de `OnnxRuntimeBackend` con progreso/cancelación.
3. Probar en un teléfono real las pruebas de `telefono.py` (`verificar`, `demo`, `paridad`,
   `medir`) que siguen pendientes porque `adb devices` sale vacío.
