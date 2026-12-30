package com.tinyomni.app

import android.os.Bundle
import androidx.test.runner.AndroidJUnitRunner

/**
 * Runner de las pruebas instrumentadas. Se ejecuta antes de `TinyOmniApplication.onCreate`
 * y le avisa que no precargue el motor ONNX: las pruebas de paridad y de foto real crean su
 * propio `TinyOmniEngine`, y precargar aquí duplicaría ~1 GB de memoria y competiría por CPU.
 */
class TinyOmniTestRunner : AndroidJUnitRunner() {
    override fun onCreate(arguments: Bundle?) {
        System.setProperty(TinyOmniApplication.SKIP_PRELOAD_PROPERTY, "true")
        super.onCreate(arguments)
    }
}
