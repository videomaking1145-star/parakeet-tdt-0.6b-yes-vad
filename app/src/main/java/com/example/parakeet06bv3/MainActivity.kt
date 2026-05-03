package com.example.parakeet06bv3

import android.Manifest
import android.annotation.SuppressLint
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Bundle
import android.util.Log
import android.view.View
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import com.example.parakeet06bv3.databinding.ActivityMainBinding
import com.google.mlkit.common.model.DownloadConditions
import com.google.mlkit.nl.translate.TranslateLanguage
import com.google.mlkit.nl.translate.Translation
import com.google.mlkit.nl.translate.Translator
import com.google.mlkit.nl.translate.TranslatorOptions
import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.withContext
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.logging.HttpLoggingInterceptor
import okhttp3.sse.EventSource
import okhttp3.sse.EventSourceListener
import okhttp3.sse.EventSources
import org.json.JSONObject
import java.nio.FloatBuffer
import java.util.concurrent.TimeUnit
import kotlin.math.abs

class MainActivity : AppCompatActivity() {

    private val binding by lazy { ActivityMainBinding.inflate(layoutInflater) }
    private lateinit var permissionManager: PermissionManager

    private val TAG = "MLKIT_DEBUG"

    // --- 통신 설정 (SSE) ---
    // 타임아웃을 0으로 설정하여 스트리밍 연결이 끊기지 않도록 유지
    private val client = OkHttpClient.Builder()
        .readTimeout(0, TimeUnit.MILLISECONDS)
        .addInterceptor(HttpLoggingInterceptor().apply {
            level = HttpLoggingInterceptor.Level.BODY // 모든 통신 내용을 Logcat에 찍음
        })
        .build()

    // Ngrok URL (수시로 바뀔 수 있으니 상단에 배치)
    private val BACKEND_URL = "https://amends-divinely-cauterize.ngrok-free.dev/t_stream"
    private var vadDetector: SileroVadDetector? = null
    // STT (Parakeet-TDT) 관련 변수
    private var recognizer: OfflineRecognizer? = null
    private var audioRecord: AudioRecord? = null
    private var recordingJob: Job? = null
    private var currentRecognitionJob: Job? = null

    private val sampleRate = 16000
    private val threshold = 0.1f
    //private val chunkSize = (sampleRate * 0.14).toInt()
    private val chunkSize = 1536 // Silero VAD v4 요구 규격과 1:1 매칭 (96ms)

    // ML Kit 번역 관련 변수
    private var translator: Translator? = null
    private var isTranslatorReady = false
    private var isSttReady = false

    // RecyclerView 및 상태 관리
    private val translationList = mutableListOf<TranslationItem>()
    private lateinit var adapter: TranslationAdapter
    private var currentPartialEng = ""

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(binding.root)
        permissionManager = PermissionManager(this)

        setupRecyclerView()
        setupButtons()

        binding.progressBar.visibility = View.VISIBLE
        updateStatusUI()

        checkAndInit()
    }

    private fun setupRecyclerView() {
        adapter = TranslationAdapter(translationList)
        binding.recyclerView.layoutManager = LinearLayoutManager(this)
        binding.recyclerView.adapter = adapter
    }

    private fun setupButtons() {
        binding.btnStart.setOnClickListener {
            if (permissionManager.hasAudioPermission()) {
                startListening()
                Log.d(TAG, "setupButtons: "+"클릭됨")
            } else {
                permissionManager.requestAudioPermission()
                Log.d(TAG, "setupButtons: 퍼미션 이슈")
            }
        }

        binding.btnPause.setOnClickListener {
            stopListening()
            binding.tvStatus.text = "일시 정지됨"
            binding.btnStart.text = "다시 시작"
        }

        binding.btnStop.setOnClickListener {
            stopListening()
            binding.tvStatus.text = "정지됨 (대기 중)"
            binding.btnStart.text = "시작"
            currentPartialEng = ""
            adapter.clearItems()
        }

        binding.move.setOnClickListener {
            finish()
        }
    }

    private fun updateStatusUI(errorMsg: String? = null) {
        runOnUiThread {
            if (errorMsg != null) {
                binding.tvStatus.text = "❌ 에러 발생: $errorMsg"
                return@runOnUiThread
            }
            val sttStatus = if (isSttReady) "✅ 완료" else "⏳ 대기/로드 중..."
            val transStatus = if (isTranslatorReady) "✅ 완료" else "⏳ 다운로드/대기 중..."
            binding.tvStatus.text = "시스템 초기화 중...\nSTT: $sttStatus\nML Kit: $transStatus"
        }
    }

    private fun checkAndInit() {
        Log.d(TAG, "초기화 시퀀스 시작")
        initMlKitTranslator()
        if (permissionManager.hasAudioPermission()) {
            initSherpaOnnx()
            vadDetector = SileroVadDetector(this)
        } else {
            permissionManager.requestAudioPermission()
        }
    }

    private fun initMlKitTranslator() {
        val options = TranslatorOptions.Builder()
            .setSourceLanguage(TranslateLanguage.ENGLISH)
            .setTargetLanguage(TranslateLanguage.KOREAN)
            .build()

        translator = Translation.getClient(options)
        val conditions = DownloadConditions.Builder().build()

        translator?.downloadModelIfNeeded(conditions)
            ?.addOnSuccessListener {
                isTranslatorReady = true
                checkDependenciesReady()
                updateStatusUI()
            }
            ?.addOnFailureListener { e -> updateStatusUI("ML Kit 에러: ${e.message}") }
    }

    private fun initSherpaOnnx() {
        lifecycleScope.launch(Dispatchers.IO) {
            try {
                val config = OfflineRecognizerConfig(
                    modelConfig = OfflineModelConfig(
                        transducer = OfflineTransducerModelConfig(
                            encoder = "parakeet-tdt-0.6b-int8/encoder.int8.onnx",
                            decoder = "parakeet-tdt-0.6b-int8/decoder.int8.onnx",
                            joiner = "parakeet-tdt-0.6b-int8/joiner.int8.onnx"
                        ),
                        tokens = "parakeet-tdt-0.6b-int8/tokens.txt",
                        modelType = "nemo_transducer",
                        provider = "cpu",
                        numThreads = 1
                    ),
                    decodingMethod = "greedy_search"
                )
                recognizer = OfflineRecognizer(assets, config)
                withContext(Dispatchers.Main) {
                    isSttReady = true
                    checkDependenciesReady()
                    updateStatusUI()
                }
            } catch (e: Exception) {
                withContext(Dispatchers.Main) { updateStatusUI("STT 로드 에러: ${e.message}") }
            }
        }
    }

    private fun checkDependenciesReady() {
        if (isSttReady && isTranslatorReady) {
            binding.progressBar.visibility = View.GONE
            binding.tvStatus.text = "🎙️ 모델 로드 완료! [시작] 버튼을 눌러주세요."
        }
    }

    @SuppressLint("MissingPermission")
    private fun startListening() {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) return
        if (recognizer == null || translator == null || vadDetector == null){
            Log.d(TAG, "startListening: 어딘가 무네있어")
            return
        }

        binding.btnStart.text = "듣는 중..."
        binding.tvStatus.text = "마이크 작동 중 (VAD 감시 모드)"

        vadDetector?.resetStates()

        audioRecord = AudioRecord(
            MediaRecorder.AudioSource.MIC, sampleRate, AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
            // 버퍼 오버런 방지를 위해 내부 버퍼를 충분히 확보 (최소 버퍼의 4배)
            AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT) * 4
        )
        audioRecord?.startRecording()

        recordingJob = lifecycleScope.launch(Dispatchers.IO) {
            val buffer = ShortArray(chunkSize)

            // 프리롤 버퍼 (과거 프레임 보존용). 5프레임 = 480ms.
            // 초반 묵음에서 'I' 같은 약한 발음이 나왔을 때 유실을 막기 위함.
            val HISTORY_SIZE = 5
            val historyQueue = ArrayDeque<FloatArray>(HISTORY_SIZE)

            val recordedFrames = mutableListOf<FloatArray>()

            var isSpeaking = false
            var silenceStartTime = 0L
            val VAD_THRESHOLD = 0.5f // 50% 확률
            val SILENCE_DURATION_MS = 200L

            val ignoredWords = listOf("hmm", "mhm", "um", "uh", "ah", "oh", "hmm.", "mhm.")

            // CPU 과부하 방지를 위한 STT 스로틀링 타이머
            var lastPartialTime = System.currentTimeMillis()

            while (isActive) {
                val readResult = audioRecord?.read(buffer, 0, buffer.size) ?: 0
                if (readResult <= 0) continue

                // 16-bit PCM -> Float 정규화 (-1.0 ~ 1.0)
                val floatArray = FloatArray(readResult) { buffer[it] / 32768.0f }

                // VAD 추론 (항상 1536 크기 보장)
                if (floatArray.size != 1536) continue
                val vadProb = vadDetector?.analyze(floatArray) ?: 0f

                if (vadProb >= VAD_THRESHOLD) {
                    // [상태: 음성 감지]
                    if (!isSpeaking) {
                        isSpeaking = true
                        Log.d(TAG, "[VAD] 발화 트리거. 프리롤 데이터(${historyQueue.size}프레임) 병합.")

                        // 발화가 감지된 순간, 보류해두었던 과거 프레임을 모두 쏟아넣어 앞부분 잘림 방지
                        recordedFrames.addAll(historyQueue)
                        historyQueue.clear()
                    }

                    recordedFrames.add(floatArray)
                    silenceStartTime = 0L // 묵음 타이머 초기화

                    // Partial STT 처리 (96ms마다 호출하면 CPU가 터지므로 300ms 주기로 스로틀링)
                    val currentTime = System.currentTimeMillis()
                    if (currentTime - lastPartialTime > 130L && currentRecognitionJob?.isActive != true) {
                        lastPartialTime = currentTime
                        val currentAudioChunk = recordedFrames.flatMap { it.asIterable() }.toFloatArray()

                        currentRecognitionJob = launch(Dispatchers.Default) {
                            val partialText = recognizeAudio(currentAudioChunk, "PARTIAL")
                            if (!isActive) return@launch
                            val cleanPartial = partialText.trim()

                            if (cleanPartial.isNotBlank() && cleanPartial.lowercase() !in ignoredWords && cleanPartial.length > 1) {
                                if (cleanPartial != currentPartialEng) {
                                    currentPartialEng = cleanPartial
                                    translator?.translate(cleanPartial)?.addOnSuccessListener { translatedText ->
                                        runOnUiThread {
                                            adapter.updatePartial(cleanPartial, translatedText)
                                            binding.recyclerView.scrollToPosition(adapter.itemCount - 1)
                                        }
                                    }
                                }
                            }
                        }
                    }

                } else {
                    // [상태: 묵음 또는 소음]
                    if (isSpeaking) {
                        // 발화 중 묵음 감지 시: 꼬리음(Trailing consonants) 보존을 위해 현재 프레임 추가
                        recordedFrames.add(floatArray)

                        val currentTime = System.currentTimeMillis()
                        if (silenceStartTime == 0L) silenceStartTime = currentTime
                        val silencePassed = currentTime - silenceStartTime

                        // 지정된 묵음 시간(220ms) 초과 시 문장 종료
                        if (silencePassed >= SILENCE_DURATION_MS) {
                            Log.d(TAG, "[VAD] 묵음 ${silencePassed}ms 지속. 문장 종료 컷.")
                            isSpeaking = false
                            silenceStartTime = 0L

                            val finalAudioChunk = recordedFrames.flatMap { it.asIterable() }.toFloatArray()
                            recordedFrames.clear()

                            // 다음 문장을 위해 VAD 내부 상태 초기화 필수
                            vadDetector?.resetStates()
                            currentRecognitionJob?.cancel()

                            currentRecognitionJob = launch(Dispatchers.Default) {
                                val finalText = recognizeAudio(finalAudioChunk, "FINAL", silencePassed)
                                if (!isActive) return@launch
                                val cleanFinal = finalText.trim()

                                if (cleanFinal.isNotBlank() && cleanFinal.lowercase() !in ignoredWords && cleanFinal.length > 1) {
                                    runOnUiThread {
                                        adapter.finalizeLastItem(cleanFinal, "번역 중...")
                                        val itemIndex = adapter.itemCount - 1
                                        binding.recyclerView.scrollToPosition(itemIndex)
                                        currentPartialEng = ""
                                        streamTranslation(cleanFinal, itemIndex)
                                    }
                                }
                            }
                        }
                    } else {
                        // 발화 중이 아닐 때: 폐기하지 않고 히스토리 큐에 최신 데이터 유지 (FIFO)
                        if (historyQueue.size >= HISTORY_SIZE) {
                            historyQueue.removeFirst()
                        }
                        historyQueue.addLast(floatArray)
                    }
                }
            }
        }
    }

    // --- 핵심: SSE 스트리밍 통신 로직 ---
    private fun streamTranslation(query: String, itemIndex: Int) {
        Log.d(TAG, "📡 백엔드 POST 요청 발사: $query (Index: $itemIndex)")

        val json = JSONObject().apply { put("q", query) }.toString()
        val requestBody = json.toRequestBody("application/json".toMediaType())

        val request = Request.Builder()
            .url(BACKEND_URL)
            .addHeader("ngrok-skip-browser-warning", "69420") // 게이트웨이 통과
            .addHeader("Accept", "text/event-stream")
            .post(requestBody) // 👈 피터가 말한대로 확실하게 POST 방식!
            .build()
        val eventSourceListener = object : EventSourceListener() {
            var streamResult = ""

            // 1. 단어가 떨어질 때마다 호출 (0.1초 간격)
            override fun onEvent(eventSource: EventSource, id: String?, type: String?, data: String) {
                try {
                    val token = JSONObject(data).getString("t")
                    streamResult += token

                    runOnUiThread {
                        // 리스트 직접 조작 X, 어댑터의 스트리밍 전용 함수 호출 O
                        adapter.updateStreamingText(itemIndex, streamResult)
                        binding.recyclerView.scrollToPosition(itemIndex)
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "SSE 파싱 에러", e)
                }
            }

            // 2. 백엔드에서 번역을 완전히 마치고 연결을 끊었을 때 호출
            override fun onClosed(eventSource: EventSource) {
                Log.d(TAG, "SSE 스트리밍 완료")
                runOnUiThread {
                    adapter.finishStreaming(itemIndex)
                }
            }

            // 3. 네트워크 등 에러 발생 시
            override fun onFailure(eventSource: EventSource, t: Throwable?, response: okhttp3.Response?) {
                Log.e(TAG, "SSE 통신 실패", t)
                runOnUiThread {
                    if (streamResult.isEmpty()) {
                        adapter.updateStreamingText(itemIndex, "번역 실패 (네트워크 오류)")
                    }
                    adapter.finishStreaming(itemIndex)
                }
            }
        }

        // SSE 이벤트 구독 시작
        EventSources.createFactory(client).newEventSource(request, eventSourceListener)
    }

    private fun recognizeAudio(audio: FloatArray, type: String, silenceDuration: Long = 0L): String {
        val stream = recognizer!!.createStream()
        stream.acceptWaveform(audio, sampleRate)
        recognizer!!.decode(stream)
        val resultText = recognizer!!.getResult(stream).text
        stream.release()
        return resultText
    }

    private fun stopListening() {
        recordingJob?.cancel()
        currentRecognitionJob?.cancel()
        audioRecord?.stop()
        audioRecord?.release()
        audioRecord = null
    }

    override fun onDestroy() {
        super.onDestroy()
        stopListening()
        recognizer?.release()
        translator?.close()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<out String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        if (requestCode == PermissionManager.REQUEST_CODE && grantResults.firstOrNull() == PackageManager.PERMISSION_GRANTED) {
            initSherpaOnnx()
        }
    }
}