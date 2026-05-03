package com.example.parakeet06bv3

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import java.nio.FloatBuffer
import java.nio.LongBuffer
import java.util.Collections

class SileroVadDetector(context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession

    // Silero VAD v4 상태 텐서 (RNN 내부 상태 유지용)
    private var hTensor: OnnxTensor? = null
    private var cTensor: OnnxTensor? = null

    private val srTensor: OnnxTensor

    init {
        val bytes = context.assets.open("silero_vad_v4.onnx").readBytes()
        session = env.createSession(bytes, OrtSession.SessionOptions())
        // [수정된 부분] 16000Hz 설정을 int64 (Long) 타입으로 주입
        val srBuffer = LongBuffer.wrap(longArrayOf(16000L))
        srTensor = OnnxTensor.createTensor(env, srBuffer, longArrayOf(1))

        resetStates()
    }

    fun resetStates() {
        hTensor?.close()
        cTensor?.close()
        val zeroState = FloatArray(2 * 1 * 64) { 0f }
        val stateBuffer = FloatBuffer.wrap(zeroState)
        hTensor = OnnxTensor.createTensor(env, stateBuffer, longArrayOf(2, 1, 64))
        cTensor = OnnxTensor.createTensor(env, stateBuffer, longArrayOf(2, 1, 64))
    }

    fun analyze(audioChunk: FloatArray): Float {
        // VAD v4는 16kHz에서 512, 1024, 1536 크기만 지원함.
        require(audioChunk.size == 512 || audioChunk.size == 1024 || audioChunk.size == 1536) {
            "Invalid VAD chunk size"
        }

        val inputBuffer = FloatBuffer.wrap(audioChunk)
        val inputTensor = OnnxTensor.createTensor(env, inputBuffer, longArrayOf(1, audioChunk.size.toLong()))

        val inputs = mapOf(
            "input" to inputTensor,
            "sr" to srTensor,
            "h" to hTensor,
            "c" to cTensor
        )

        return try {
            val result = session.run(inputs)

            // 결과 확률값 추출
            val outputTensor = result[0] as OnnxTensor
            val probability = (outputTensor.value as Array<FloatArray>)[0][0]

            // 상태 업데이트 (다음 청크 분석을 위해)
            val newHTensor = result[1] as OnnxTensor
            val newCTensor = result[2] as OnnxTensor

            hTensor?.close()
            cTensor?.close()

            hTensor = OnnxTensor.createTensor(env, newHTensor.floatBuffer, longArrayOf(2, 1, 64))
            cTensor = OnnxTensor.createTensor(env, newCTensor.floatBuffer, longArrayOf(2, 1, 64))

            result.close()
            probability
        } finally {
            inputTensor.close()
        }
    }

    fun close() {
        srTensor.close()
        hTensor?.close()
        cTensor?.close()
        session.close()
        env.close()
    }
}