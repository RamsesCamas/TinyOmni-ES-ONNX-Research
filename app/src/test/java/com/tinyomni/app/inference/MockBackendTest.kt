package com.tinyomni.app.inference

import com.tinyomni.app.domain.InferenceMode
import com.tinyomni.app.domain.InferenceRequest
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.test.runTest
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class MockBackendTest {

    private val backend = MockBackend(describeDelayMs = 100, askDelayMs = 200)

    @Test
    fun describir_devuelve_la_respuesta_fija() = runTest {
        val result = backend.run(InferenceRequest(mode = InferenceMode.DESCRIBIR))

        assertTrue(result.isMock)
        assertEquals(MockBackend.RESPUESTA_DESCRIBIR, result.text)
    }

    @Test
    fun preguntar_devuelve_la_respuesta_fija() = runTest {
        val result = backend.run(InferenceRequest(mode = InferenceMode.PREGUNTAR))

        assertTrue(result.isMock)
        assertEquals(MockBackend.RESPUESTA_PREGUNTAR, result.text)
        assertFalse(result.text.isBlank())
    }
}
