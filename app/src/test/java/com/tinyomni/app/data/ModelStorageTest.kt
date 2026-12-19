package com.tinyomni.app.data

import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File

class ModelStorageTest {

    @get:Rule
    val temp = TemporaryFolder()

    @Test
    fun no_esta_listo_si_faltan_archivos() {
        val modelsDir = temp.newFolder("models")
        val storage = ModelStorage(modelsDir)

        assertFalse(storage.isVariantReady("q4"))
    }

    @Test
    fun esta_listo_con_los_4_grafos_sus_pesos_y_los_json() {
        val modelsDir = temp.newFolder("models")
        val storage = ModelStorage(modelsDir)
        val q4 = storage.variantDir("q4").apply { mkdirs() }

        ModelStorage.GRAPH_FILES.forEach { File(q4, it).writeText("x") }
        storage.promptsFile().writeText("{}")
        storage.tokenizerFile().writeText("{}")

        assertTrue(storage.isVariantReady("q4"))
        assertFalse(storage.isVariantReady("q8"))
    }
}
