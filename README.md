# TinyOmni-ES · app Android

Proyecto de la pasantía: app Android (Kotlin + Jetpack Compose, `minSdk 29`) para TinyOmni-ES.

## Estado (días 6–7: app con cámara y micrófono)

- La UI ya usa el motor real `OnnxRuntimeBackend` (q4, CPU, 4 hilos) en lugar de `MockBackend`.
- Cámara con **CameraX 1.4.1** (`capture/CameraCapture.kt`): preview en pantalla y captura JPEG a
  `files/capturas/foto_<fecha>.jpg`. La cámara se pausa mientras corre la inferencia para liberar
  CPU y memoria, y se reanuda al terminar.
- Micrófono con **AudioRecord** (`capture/AudioRecorder.kt`): PCM16 mono 16 kHz, tope de 10 s
  (160 000 muestras), guardado como WAV con cabecera de 44 bytes (`capture/WavWriter.kt`).
- Permisos `CAMERA` y `RECORD_AUDIO` declarados en el manifest y pedidos al abrir la app.
- Flujo en `MainScreen.kt`:
  - **Describir**: toma una foto y lanza la inferencia.
  - **Preguntar**: el primer toque empieza a grabar de inmediato (AudioRecord, doble vibración de
    aviso), el botón cambia a «Detener y preguntar» y el segundo toque detiene la grabación, toma
    la foto (para que coincida con lo que se muestra mientras se pregunta) y lanza la inferencia
    con foto + WAV.
  - **Cancelar** detiene la inferencia en curso. Los errores se muestran en pantalla.
- **Respuesta en vivo**: `InferenceBackend.run` recibe un callback `onTextDelta`; el motor emite el
  texto token a token, `MainViewModel` lo va acumulando en `response` y `MainScreen` muestra
  «Generando respuesta…» / «Respondiendo (modo)…» mientras llega. Al terminar se reemplaza por el
  texto final y, si se cancela, se borra lo parcial. La pantalla baja sola para seguir el texto.
- **Accesibilidad inicial** (`accessibility/`):
  - `ProcessingFeedback`: al empezar a procesar suena un tono corto y vibra una vez para avisar
    sin depender de la pantalla (requiere permiso `VIBRATE`). Además vibra dos veces al empezar a
    grabar y una vez al terminar, para saber cuándo hablar sin ver la pantalla.
  - `TtsSpeaker`: lee la respuesta en voz alta con el TTS de Android (`es-ES`, con idioma del
    sistema como respaldo). Si el teléfono no tiene voz disponible, la app sigue funcionando sin voz.
  - `SpeechChunker`: parte la respuesta en frases o trozos conforme llega y se los pasa al TTS,
    así la persona empieza a oírla antes de que el modelo termine; al final lee el resto. Si se
    cancela, se calla la voz.
- **Modelo incluido en el APK**: los archivos de q4 (`prompts.json`, `tokenizer.json` y los 4
  grafos con sus `.onnx_data`, ~883 MB) están en `app/src/main/assets/models/`. En el primer
  arranque `ModelInstaller` los copia solo a `getExternalFilesDir(null)/models` mostrando
  «Preparando el modelo…»; después `ModelStorage` comprueba que estén completos. La carpeta de
  assets no se sube a git (está en `.gitignore`) por el tamaño, pero sí va dentro del APK debug
  (que queda de ~1 GB).
- `OnnxRuntimeBackend` aplica la rotación EXIF del JPEG de CameraX y escribe en logcat
  `OnnxRuntimeBackend: run(...)` con el tiempo de carga, el tiempo de motor y el total.
- Pruebas: **43 pruebas unitarias JVM** (incluye `WavWriterTest`, cancelación, paso de rutas,
  respuesta parcial y `SpeechChunkerTest`). `MockBackend` y sus pruebas se conservan.
- Probado en el emulador Pixel_5 (x86_64, 4 GB, `-no-audio`):
  - Describir: carga 20 s + motor 11 s (total ~31 s) y respuesta correcta sobre la escena virtual.
  - Preguntar: WAV válido de 8,0 s (256 044 bytes) y respuesta en ~30 s con el modelo ya cargado.
  - El audio del emulador iba en silencio por `-no-audio`; falta probar voz real en teléfono.
  - Prueba de instalación limpia (`-wipe-data`) con el modelo dentro del APK: el primer arranque
    copió todo solo y Describir respondió y se leyó por TTS sin pasos manuales.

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
  - `OnnxRuntimeBackend` implementa `InferenceBackend` leyendo foto y WAV de disco.
- Pruebas:
  - 43 pruebas unitarias JVM en la fase de motor + captura + streaming + accesibilidad (antes 32).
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

No incluye todavía Room/DataStore, descarga remota del modelo (hoy va dentro del APK), etiquetas
para TalkBack ni descarga de voces del TTS (días 8–15 del plan).

## Estructura

```
app/src/main/java/com/tinyomni/app/
├── accessibility/ TtsSpeaker (voz), SpeechChunker (frases para TTS), ProcessingFeedback (tono + vibración)
├── capture/      CameraCapture (CameraBinder + preview), AudioRecorder, WavWriter
├── data/         ModelStorage, ModelInstaller (copia el modelo de assets), Npy (lector .npy)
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

## Uso de la app

1. Abrir la carpeta `tinyomni-app` en Android Studio, conectar el teléfono con depuración USB y
   pulsar **Run** (o instalar `app/build/outputs/apk/debug/app-debug.apk`). El APK ya trae el modelo
   dentro: no hay que copiar archivos con `adb` ni tocar el modelo.
2. En el primer arranque la app muestra «Preparando el modelo (solo la primera vez)…» y copia
   ~883 MB a su carpeta (dejar ~2 GB libres en el teléfono). Tarda unos segundos y solo pasa una vez.
3. Conceder permisos de cámara y micrófono (la app los pide al abrir; también se pueden dar con
   `adb shell pm grant com.tinyomni.app android.permission.CAMERA` y
   `adb shell pm grant com.tinyomni.app android.permission.RECORD_AUDIO`).
4. **Describir**: toca una vez; toma la foto. Suena un aviso y vibra, la respuesta se muestra
   mientras se genera y se va leyendo en voz alta por frases.
5. **Preguntar**: primer toque = empieza a grabar (doble vibración; hablar cuando aparezca
   «Grabando…»); segundo toque («Detener y preguntar») = fin de grabación (vibración corta), toma
   la foto y lanza la inferencia con foto y audio, también con respuesta en vivo y leída por TTS.
6. Las capturas quedan en la carpeta privada `files/capturas/` de la app
   (`foto_*.jpg` y `pregunta_*.wav`); se pueden listar con
   `adb shell run-as com.tinyomni.app ls -la files/capturas`.
7. Tiempos de inferencia en logcat:
   `adb logcat -s OnnxRuntimeBackend:I`.
8. Voz y aviso de procesando:
   `adb logcat -s TtsSpeaker:V ProcessingFeedback:V`.

## Compilar y probar

Requisitos: JDK 17 o superior y Android SDK (platform 34).

```bash
./gradlew testDebugUnitTest                    # 43 pruebas unitarias JVM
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

El modelo q4 va dentro del proyecto en `app/src/main/assets/models/` (carpeta ignorada por git
porque pesa ~883 MB; se copia desde `TinyOmni-ES_pasantia_Santaella/modelo`):

```
app/src/main/assets/models/
├── prompts.json
├── tokenizer.json
└── q4/
    ├── image_encoder.onnx + .onnx_data
    ├── audio_encoder.onnx + .onnx_data
    ├── embed_tokens.onnx + .onnx_data
    └── decoder.onnx + .onnx_data
```

Al compilar, esos archivos quedan dentro del APK sin comprimir (`noCompress` para `.onnx` y
`.onnx_data`). En el primer arranque `ModelInstaller` los copia a `getExternalFilesDir(null)/models`
y deja el marcador `.model_ready`; `ModelStorage` comprueba que la variante esté completa. Si la
copia se corta, al siguiente arranque se repite. Para desarrollo también se pueden seguir poniendo
a mano en `Android/data/com.tinyomni.app/files/models/`.

## Pruebas instrumentadas (teléfono o emulador)

`GoldenParityTest` y `DetokenizerDeviceTest` leen los modelos de
`/sdcard/Android/data/com.tinyomni.app/files/models/` (externo de la app), no de los assets.
En un dispositivo o emulador recién instalado basta abrir la app una vez para que `ModelInstaller`
los copie ahí. La copia manual anterior era desde `/data/local/tmp/tinyomni/pkg/onnx/q4` con
`prompts.json` y `tokenizer.json` por `adb push`, ajustando el dueño al UID de la app (`adb root` +
`chown -R <uid>:ext_data_rw .../models`) si no los veía bajo `/sdcard/Android/data/`.

```powershell
adb install -r app/build/outputs/apk/debug/app-debug.apk
adb install -r app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk
adb shell am instrument -w -r com.tinyomni.app.test/androidx.test.runner.AndroidJUnitRunner
```

`connectedDebugAndroidTest` de Gradle desinstala la app al terminar y borra `Android/data`, así
que en ese flujo habría que volver a copiar los modelos después de instalar. El resultado de
cada corrida se escribe también en `files/resultados/` del dispositivo
(`parity_q4_<fecha>.jsonl`, `detok_device_<fecha>.jsonl` y `fotos_reales_<fecha>.jsonl`).

## Próximos pasos (días 8–15)

1. Probar en un teléfono real: cámara, micrófono con voz real, TTS en español y aviso de
   vibración; medir latencias con `telefono.py` (`verificar`, `demo`, `paridad`, `medir`), que
   siguen pendientes porque `adb devices` no veía ningún teléfono.
2. Mejorar accesibilidad (etiquetas para TalkBack, ajustar volumen/velocidad de voz).
3. Añadir historial/Room y, más adelante, descarga del modelo para no cargar ~883 MB en el APK.
