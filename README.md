# TinyOmni-ES · app Android

Proyecto de la pasantía: app Android (Kotlin + Jetpack Compose, `minSdk 29`) para TinyOmni-ES.

## Estado (día 1)

- Proyecto base con un solo módulo `app`.
- Paquetes `ui`, `domain`, `data` e `inference`.
- `InferenceBackend` + `MockBackend`: la app arranca y responde con textos fijos y demoras
  simuladas, sin cargar ningún modelo.
- Flujo de GitHub Actions (`.github/workflows/ci.yml`): compila el APK debug y corre las
  pruebas unitarias en cada pull request.

Todavía no incluye ONNX Runtime ni la cámara; eso corresponde a los días siguientes del plan.

## Estructura

```
app/src/main/java/com/tinyomni/app/
├── data/         ModelStorage: rutas de los archivos del modelo en el teléfono
├── domain/       InferenceMode, InferenceRequest, InferenceResult
├── inference/    InferenceBackend (interfaz) y MockBackend
└── ui/           MainActivity, MainViewModel (StateFlow), MainScreen y tema
```

## Compilar y probar

Requisitos: JDK 17 o superior y Android SDK (platform 34).

```bash
./gradlew testDebugUnitTest     # pruebas unitarias
./gradlew assembleDebug         # APK debug en app/build/outputs/apk/debug/
```

En Windows:

```powershell
.\gradlew.bat testDebugUnitTest
.\gradlew.bat assembleDebug
```

## Dónde van los archivos del modelo

No van dentro del APK. En desarrollo se copian a `getExternalFilesDir("models")`:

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

`ModelStorage` ya sabe comprobar si una variante está completa.

## Próximos pasos

1. Integrar `onnxruntime-android` y crear las 4 sesiones desde disco (día 2).
2. Correr `image_encoder` y `audio_encoder` con las entradas golden (día 2).
3. `embed_tokens`, ensamblado y bucle de decodificación (días 3 y 4).
