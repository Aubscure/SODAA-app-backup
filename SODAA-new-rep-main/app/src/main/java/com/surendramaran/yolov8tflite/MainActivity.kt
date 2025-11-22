package com.surendramaran.yolov8tflite

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Matrix
import android.graphics.PorterDuff
import android.media.Image
import android.os.Bundle
import android.os.Vibrator
import android.os.VibratorManager
import android.os.Build
import android.os.VibrationEffect
import android.os.VibrationAttributes
import android.util.Log
import android.util.Size
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.camera.core.AspectRatio
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import com.surendramaran.yolov8tflite.Constants.LABELS_PATH
import com.surendramaran.yolov8tflite.Constants.MODEL_PATH
import com.surendramaran.yolov8tflite.computeDepthAccuracy
import yolov8tflite.R
import yolov8tflite.databinding.ActivityMainBinding
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import android.speech.tts.TextToSpeech
import android.speech.tts.TextToSpeech.OnInitListener
import android.util.DisplayMetrics
import android.view.View
import android.view.WindowManager
import android.view.animation.AlphaAnimation
import androidx.camera.core.ImageProxy
import androidx.lifecycle.lifecycleScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.async
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.flow.consumeAsFlow
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.Locale

private const val DEPTH_SCALE_FACTOR = 0.0025f

class MainActivity : AppCompatActivity(), Detector.DetectorListener {
    private lateinit var binding: ActivityMainBinding
    private val isFrontCamera = false

    private var ttsReady = false
    private var detectorReady = false
    private var depthReady = false
    private var cameraReady = false

    private val DEPTH_MODEL_PATH = "Midas-V2_w8a8.tflite"

    private var preview: Preview? = null
    private var imageAnalyzer: ImageAnalysis? = null
    private var camera: Camera? = null
    private var cameraProvider: ProcessCameraProvider? = null
    private var detector: Detector? = null
    private var depthEstimator: DepthEstimator? = null
    // Darkness detection state
    private val DARKNESS_THRESHOLD = 5 // consecutive frames
    private val DARKNESS_WARNING_COOLDOWN_MS = 5000L
    private val DARKNESS_BRIGHTNESS_THRESHOLD = 15.0f
    private var darknessCounter = 0
    private var lastDarknessWarning: Long = 0L
    private var lastBrightness: Float = 255f
    private var isDarknessActive = false

    private lateinit var cameraExecutor: ExecutorService
    private lateinit var detectionExecutor: ExecutorService
    private lateinit var depthExecutor: ExecutorService
    private lateinit var tts: TextToSpeech

    private var bitmapBuffer: Bitmap? = null
    private var depthMap: Array<FloatArray>? = null

    private var frameStep = 0;
    private val totalPipelineSteps = 3;

    private lateinit var loadingOverlay: View

    private var depthFrameCounter = 0
    private val DEPTH_SKIP_INTERVAL = 1 // Safe default, adjust as needed

    // HUD/debug metrics
    private var lastDetectionInferenceTime: Long = 0L
    private var lastDepthInferenceTime: Long = 0L
    private var lastLagMs: Long = 0L
    private var frameTimestampMs: Long = 0L
    private var depthSourceTimestampMs: Long = 0L
    private var lastDetectionFrameTimestampMs: Long = 0L

    // Wall detection
    private var wallDetectionCounter  = 0
    private val WALL_PERSISTENCE_FRAMES = 2  // require detection across N frames
    private val WALL_STD_THRESHOLD_M = 0.40f  // max allowed depth std-dev (meters) for a planar wall
    private val WALL_MIN_VALID_RATIO = 0.50f  // fraction of pixels in central strip that must be valid
    private val WALL_MAX_DISTANCE_M = 5.0f  // ignore really far surfaces
    private val WALL_MIN_DISTANCE_M = 0.4f  // ignore extremely close noise

    // Vibration
    private var vibrator: Vibrator? = null
    private val VIBRATION_COOLDOWN_MS = 1000L
    private var lastVibrationTime: Long = 0L

    // Data class for region analysis
    private data class RegionAnalysis(
        val leftOccupied: Boolean,
        val centerOccupied: Boolean,
        val rightOccupied: Boolean,
        val aboveOccupied: Boolean,
        val belowOccupied: Boolean
    )
    private fun getDistanceDescription(meters: Float): String {
        return when {
            meters >= 2.5f -> "more than 2 meters ahead"
            else -> String.format("%.1f meters ahead", meters)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        loadingOverlay = binding.loadingOverlay

        // Initialize vibrator (use VibratorManager on Android 12L/13+ for better compatibility)
        vibrator = try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                val vm = getSystemService(VIBRATOR_MANAGER_SERVICE) as VibratorManager
                vm.defaultVibrator
            } else {
                @Suppress("DEPRECATION")
                getSystemService(VIBRATOR_SERVICE) as Vibrator
            }
        } catch (_: Exception) { null }

        cameraExecutor = Executors.newSingleThreadExecutor()
        detectionExecutor = Executors.newSingleThreadExecutor()
        depthExecutor = Executors.newSingleThreadExecutor()

        cameraExecutor.execute {
            // Initialize TTS
            tts = TextToSpeech(this, OnInitListener { status ->
                if (status == TextToSpeech.SUCCESS) {
                    tts.language = Locale.US // Set the language for TTS
                    tts.setOnUtteranceProgressListener(object : android.speech.tts.UtteranceProgressListener() {
                        override fun onStart(utteranceId: String?) {
                            isSpeaking = true
                        }
                        override fun onDone(utteranceId: String?) {
                            isSpeaking = false
                            lastSpokenTime = System.currentTimeMillis()
                            runOnUiThread {
                                speechQueue.removeFirstOrNull()?.let { next ->
                                    speakGuidance(next)
                                }
                            }
                        }
                        override fun onError(utteranceId: String?) {
                            isSpeaking = false
                        }
                    })
                    ttsReady = true
                    checkAllReady()
                    // Flush any queued speech
                    runOnUiThread {
                        speechQueue.removeFirstOrNull()?.let { next ->
                            speakGuidance(next)
                        }
                    }
                }
            })

            detector = Detector(baseContext, MODEL_PATH, LABELS_PATH, this) {
                toast(it)
            }
            detectorReady = true
            checkAllReady()

            depthEstimator = DepthEstimator(baseContext, DEPTH_MODEL_PATH)
            depthReady = true
            checkAllReady()
        }

        // Initialize demo ground truth boxes for IoU testing
        initializeDemoGroundTruthBoxes()

        if (allPermissionsGranted()) {
            startCamera()
        } else {
            // Defer permission request to onResume so the dialog appears as an overlay
        }
    }

    private fun startCamera() {
        val cameraProviderFuture = ProcessCameraProvider.getInstance(this)
        cameraProviderFuture.addListener({
            cameraProvider = cameraProviderFuture.get()
            bindCameraUseCases()
        }, ContextCompat.getMainExecutor(this))
    }

    private fun bindCameraUseCases() {
        val cameraProvider = cameraProvider ?: throw IllegalStateException("Camera initialization failed.")

        val metrics = DisplayMetrics().also { binding.viewFinder.display.getRealMetrics(it) }
        val width = metrics.widthPixels
        val height = metrics.heightPixels

        if (bitmapBuffer == null || bitmapBuffer?.width != width || bitmapBuffer?.height != height) {
            bitmapBuffer = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
        }

        val rotation = binding.viewFinder.display.rotation

        val cameraSelector = CameraSelector
            .Builder()
            .requireLensFacing(CameraSelector.LENS_FACING_BACK)
            .build()

        val screenWidth = binding.viewFinder.width
        val screenHeight = binding.viewFinder.height

        preview = Preview.Builder()
            .setTargetResolution(Size(width, height))
//            .setTargetResolution(analysisSize)  // Based on the throttle
            .setTargetRotation(rotation)
            .build()

        imageAnalyzer = ImageAnalysis.Builder()
            .setTargetResolution(Size(screenWidth, screenHeight))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .setTargetRotation(binding.viewFinder.display.rotation)
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_RGBA_8888)
            .build()

        imageAnalyzer?.setAnalyzer(cameraExecutor) { imageProxy ->
            // Record a frame timestamp in ms for consistent lag computation
            frameTimestampMs = System.currentTimeMillis()
            // 1) Ensure buffer is initialized and matches frame size
            if (bitmapBuffer == null ||
                bitmapBuffer!!.width  != imageProxy.width ||
                bitmapBuffer!!.height != imageProxy.height) {
                bitmapBuffer = Bitmap.createBitmap(
                    imageProxy.width,
                    imageProxy.height,
                    Bitmap.Config.ARGB_8888
                )
            }

            val bmp = bitmapBuffer!!
//            if (bmp.width  != imageProxy.width ||
//                bmp.height != imageProxy.height) {
//                // Re-create if resolution changed
//                bitmapBuffer = Bitmap.createBitmap(
//                    imageProxy.width,
//                    imageProxy.height,
//                    Bitmap.Config.ARGB_8888
//                )
//            }

            // 2) Copy raw camera bytes into the reused bitmap
            imageProxy.planes[0].buffer.rewind()  // reset position
            bmp.copyPixelsFromBuffer(imageProxy.planes[0].buffer)

            // 3) Rotate/mirror into a new Bitmap only if needed by your model
            val matrix = Matrix().apply {
                postRotate(imageProxy.imageInfo.rotationDegrees.toFloat())
                if (isFrontCamera) postScale(-1f, 1f, bmp.width / 2f, bmp.height / 2f)
            }
            val rotatedBitmap = Bitmap.createBitmap(bmp, 0, 0, bmp.width, bmp.height, matrix, true)

            // detector?.detect(rotatedBitmap, screenWidth, screenHeight)
//            detectionExecutor.execute {
//                detector?.detect(rotatedBitmap, screenWidth, screenHeight)
//            }
//
//            depthExecutor.execute {
//                val depthResult = depthEstimator?.estimateDepth(rotatedBitmap)
//                runOnUiThread {
//                    depthResult?.let { result ->
//                        result.depthBitmap?.let { bitmap ->
//                            binding.depthView.setImageBitmap(bitmap)
//                            binding.overlay.setDepthMap(result.rawDepthArray)
//                            depthMap = result.rawDepthArray
//                        }
//                    }
//                }
//            }

            // Implementing a pipeline
            when (frameStep % totalPipelineSteps) {
                0 -> {
                    detectionExecutor.execute {
                        lastDetectionFrameTimestampMs = frameTimestampMs
                        // Check darkness every detection-step frame
                        try {
                            checkDarkness(rotatedBitmap)
                        } catch (e: Exception) {
                            Log.w("DARKNESS_DEBUG", "checkDarkness failed", e)
                        }
                        detector?.detect(rotatedBitmap, screenWidth, screenHeight);
                    }
                }
                1 -> {
                    if (depthFrameCounter % DEPTH_SKIP_INTERVAL == 0) {
                        depthExecutor.execute {
                            val startTime = System.currentTimeMillis()
                            val sourceTs = frameTimestampMs
                            val depthResult = depthEstimator?.estimateDepth(rotatedBitmap)
                            val elapsed = System.currentTimeMillis() - startTime
                            val depthTimestamp = System.currentTimeMillis()
                            val lag = depthTimestamp - frameTimestampMs
                            // Use timing details if available
                            lastDepthInferenceTime = elapsed
                            latestDepthTimings = PipelineTimings(
                                preMs = 0L,
                                inferMs = elapsed,
                                postMs = 0L
                            )
                            lastLagMs = lag
                            runOnUiThread {
                                val raw = depthResult?.rawDepthArray
                                if (raw != null) {
                                    binding.overlay.setDepthMap(raw)
                                    depthMap = raw
                                    depthSourceTimestampMs = sourceTs
                                    
                                    // Compute depth accuracy metrics for demonstration
                                    latestDepthAccuracy = computeDepthAccuracyMetrics(raw)
                                }
                                updateHud()
                            }
                            Log.d("DEPTH_DEBUG", "Depth inference: ${elapsed}ms, lag from frame: ${lag}ms")
                        }
                    }
                    depthFrameCounter++
                }
                2 -> {
                    // Reserved step - no-op. speech is controlled directly in onDetect/onEmptyDetect
                }
            }
            frameStep++
            imageProxy.close()
        }

        cameraProvider.unbindAll()

        try {
            camera = cameraProvider.bindToLifecycle(
                this,
                cameraSelector,
                preview,
                imageAnalyzer
            )

            preview?.surfaceProvider = binding.viewFinder.surfaceProvider
            cameraReady = true
            checkAllReady()
        } catch (exc: Exception) {
            Log.e(TAG, "Use case binding failed", exc)
        }
    }

    private fun allPermissionsGranted() = REQUIRED_PERMISSIONS.all {
        ContextCompat.checkSelfPermission(baseContext, it) == PackageManager.PERMISSION_GRANTED
    }

    private val requestPermissionLauncher = registerForActivityResult(
        ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        if (permissions[Manifest.permission.CAMERA] == true) {
            startCamera()
        } else {
            Toast.makeText(this, "You need to allow permission to use the app", Toast.LENGTH_LONG).show()
            finish()
        }
    }

    private fun speakGuidance(guidance: String, objectId: String? = null) {
        val now = System.currentTimeMillis()
        // Per-object cooldown
        // If darkness is active, mute non-darkness guidance
        if (isDarknessActive && objectId != "darkness") return
        // Per-object cooldown (darkness bypasses per-object cooldown)
        if (objectId != null && objectId != "darkness") {
            val lastObjectSpoken = spokenObjectTimestamps[objectId] ?: 0
            if (now - lastObjectSpoken < OBJECT_ALERT_COOLDOWN_MS) return
            spokenObjectTimestamps[objectId] = now
        }
        // Global cooldown and queue
        if (!ttsReady) {
            // TTS not ready, queue the guidance
            if (!speechQueue.contains(guidance)) {
                speechQueue.addLast(guidance)
            }
            return
        }
        // Darkness guidance should interrupt and be immediate
        if (objectId == "darkness") {
            lastSpokenTime = now
            isSpeaking = true
            tts.speak(guidance, TextToSpeech.QUEUE_FLUSH, null, "DARKNESS")
            return
        }
        if (isSpeaking || now - lastSpokenTime < SPEECH_COOLDOWN_MS) {
            if (!speechQueue.contains(guidance)) {
                speechQueue.addLast(guidance)
            }
            return
        }
        isSpeaking = true
        lastSpokenTime = now
        tts.speak(guidance, TextToSpeech.QUEUE_FLUSH, null, "GUIDANCE")
    }

    private fun toast(message: String) {
        runOnUiThread {
            Toast.makeText(baseContext, message, Toast.LENGTH_LONG).show()
        }
    }

    private fun checkAllReady() {
        if (ttsReady && detectorReady && depthReady && cameraReady) {
            runOnUiThread {
                loadingOverlay.visibility = View.GONE // Hide loading spinner/overlay
                // Display which delegate type is being used
                val delegateType = DelegateManager.getSelectedDelegateType()
                val delegateMessage = "System ready! Using ${delegateType?.name ?: "Unknown"} delegate for both detection and depth estimation"
                toast(delegateMessage)
            }
        }
    }

    override fun onDestroy() {
        super.onDestroy()
        if (::tts.isInitialized) {
            try { tts.shutdown() } catch (e: Exception) { /* ignore */ }
        }
        detector?.close()
        depthEstimator?.close()
        DelegateManager.cleanup()
        cameraExecutor.shutdown()
        detectionExecutor.shutdown()
        depthExecutor.shutdown()
    }

    override fun onResume() {
        super.onResume()
        if (allPermissionsGranted()) {
            startCamera()
        } else {
            requestPermissionLauncher.launch(REQUIRED_PERMISSIONS)
        }
    }

    companion object {
        private const val TAG = "Camera"
        private const val REQUEST_CODE_PERMISSIONS = 10
        private val REQUIRED_PERMISSIONS = mutableListOf(
            Manifest.permission.CAMERA
        ).toTypedArray()
    }

    // New fields to store latest timings/metrics
    private var latestDepthTimings: PipelineTimings? = null
    private var latestDetectorTimings: PipelineTimings? = null
    private var latestDepthAccuracy: DepthAccuracyMetrics? = null
    private var latestDetectorMetrics: DetectorMetrics? = null
    private var latestIoUStatistics: IoUCalculator.IoUStatistics? = null
    private var groundTruthBoxes = listOf<BoundingBox>() // Demo ground truth boxes
    private var perClassSummaryForHud: String = ""

    override fun onEmptyDetect() {
        runOnUiThread {
            binding.overlay.clear()
            val wallDistance = detectWallFromDepth(depthMap)
            if (wallDistance != null) {
                wallDetectionCounter = (wallDetectionCounter + 1).coerceAtMost(WALL_PERSISTENCE_FRAMES)
            } else {
                wallDetectionCounter = (wallDetectionCounter - 1).coerceAtLeast(0)
            }

            if (wallDetectionCounter >= WALL_PERSISTENCE_FRAMES) {
                val guidance = "Wall ahead ${String.format(Locale.US, "%.1f meters", wallDistance)}"
                if (!isDarknessActive) {
                    speakGuidance(guidance)
                }
            } else {
                if (!isDarknessActive) {
                    speakGuidance("Path clear, move forward")
                }
            }
        }
    }

    // Updated signature to receive timings from Detector
    override fun onDetect(boundingBoxes: List<BoundingBox>, timings: PipelineTimings) {
        runOnUiThread {
            // Record detection timings
            lastDetectionInferenceTime = timings.totalMs
            latestDetectorTimings = timings
            
            // Calculate IoU statistics if ground truth boxes are available
            if (groundTruthBoxes.isNotEmpty()) {
                Log.d("IOU_DEBUG", "Total detections: ${boundingBoxes.size}")
                Log.d("IOU_DEBUG", "Total GT boxes: ${groundTruthBoxes.size}")
                
                // Log what classes are being detected
                boundingBoxes.forEach { box ->
                    Log.d("IOU_DEBUG", "Detected: ${box.clsName} (confidence: ${box.cnf}) at (${box.x1}, ${box.y1}) to (${box.x2}, ${box.y2})")
                }
                
                // Calculate IoU with class-aware matching for better accuracy
                val classAwareStats = IoUCalculator.calculateIoUStatisticsByClass(boundingBoxes, groundTruthBoxes)
                
                if (classAwareStats.isNotEmpty()) {
                    // Use the best class match (highest count)
                    val bestClass = classAwareStats.maxByOrNull { it.value.count }
                    latestIoUStatistics = bestClass?.value
                    
                    if (latestIoUStatistics != null) {
                        val stats = latestIoUStatistics!!
                        val quality = IoUCalculator.assessIoUQuality(stats.meanIoU)
                        
                        Log.d(
                            "IOU_STATS",
                            "${bestClass!!.key} → Mean=${"%.3f".format(stats.meanIoU)} Max=${"%.3f".format(stats.maxIoU)} Median=${"%.3f".format(stats.medianIoU)} Count=${stats.count}"
                        )
                        Log.d(
                            "IOU_QUALITY",
                            "${bestClass.key} IoU Quality: $quality (${"%.3f".format(stats.meanIoU)})"
                        )
                        
                        // Store IoU summary for HUD
                        perClassSummaryForHud = "${bestClass.key} IoU=${"%.3f".format(stats.meanIoU)} Count=${stats.count}"
                    }
                } else {
                    // Fallback to overall IoU calculation
                    latestIoUStatistics = IoUCalculator.calculateIoUStatistics(boundingBoxes, groundTruthBoxes)
                    
                    if (latestIoUStatistics != null && latestIoUStatistics!!.count > 0) {
                        val stats = latestIoUStatistics!!
                        val quality = IoUCalculator.assessIoUQuality(stats.meanIoU)
                        
                        Log.d(
                            "IOU_STATS",
                            "Overall → Mean=${"%.3f".format(stats.meanIoU)} Max=${"%.3f".format(stats.maxIoU)} Median=${"%.3f".format(stats.medianIoU)} Count=${stats.count}"
                        )
                        Log.d(
                            "IOU_QUALITY",
                            "Overall IoU Quality: $quality (${"%.3f".format(stats.meanIoU)})"
                        )
                        
                        perClassSummaryForHud = "IoU Mean=${"%.3f".format(stats.meanIoU)} Count=${stats.count}"
                    } else {
                        Log.d("IOU_DEBUG", "No valid IoU calculations")
                        latestIoUStatistics = null
                        perClassSummaryForHud = ""
                    }
                }
            } else {
                Log.d("IOU_DEBUG", "No ground truth boxes available")
            }
            
            updateHud()

            // Filter boxes by distance (0.5m to 5.0m)
            val filteredBoxes = boundingBoxes
            binding.overlay.apply {
                setResults(filteredBoxes)
                setGroundTruthBoxes(groundTruthBoxes)
                invalidate()
            }

            if (filteredBoxes.isNotEmpty()) {
                val regionAnalysis = analyzeRegions(filteredBoxes)
                val guidance = generateNavigationGuidance(
                    regionAnalysis.leftOccupied,
                    regionAnalysis.centerOccupied,
                    regionAnalysis.rightOccupied,
                    regionAnalysis.aboveOccupied,
                    regionAnalysis.belowOccupied,
                    filteredBoxes
                )

                // SCRP: Safety Governor override before TTS
                val scrpGuidance = runScrp(filteredBoxes)
                val finalGuidance = scrpGuidance ?: guidance

                // Object persistence check
                val shouldSpeak = filteredBoxes.any { box ->
                    val objectId = box.clsName // Use class+region as ID, or add more info if needed
                    val centerX = (box.x1 + box.x2) / 2f
                    val centerY = (box.y1 + box.y2) / 2f
                    val depth = depthMap?.let { depthArray ->
                        val x = (centerX * (depthArray[0].size - 1)).toInt()
                        val y = (centerY * (depthArray.size - 1)).toInt()
                        if (y in depthArray.indices && x in depthArray[0].indices) {
                            RawDepth(depthArray[y][x]).toMeters()
                        } else null
                    }

                    val track = objectHistory[objectId]
                    val moved = track == null ||
                        (Math.abs(centerX - track.lastX) > MOVEMENT_THRESHOLD) ||
                        (Math.abs(centerY - track.lastY) > MOVEMENT_THRESHOLD) ||
                        (depth != null && track.lastDepth != null && Math.abs(depth - track.lastDepth!!) > DEPTH_THRESHOLD) ||
                        (frameStep - track.lastFrame > OBJECT_PERSISTENCE_FRAMES)

                    // Update history
                    objectHistory[objectId] = ObjectTrack(
                        id = objectId,
                        lastFrame = frameStep,
                        lastX = centerX,
                        lastY = centerY,
                        lastDepth = depth
                    )

                    moved
                }

                // Only speak if guidance is not null, different, and object is new/moved
                if (finalGuidance != null && shouldSpeak && !isDarknessActive) {
                    val primaryObjectId = filteredBoxes.firstOrNull()?.clsName ?: "general"
                    speakGuidance(finalGuidance, primaryObjectId)
                }
            } else {
                // SCRP Condition 2 on YOLO silence: check critical proximity independently
                val critical = getGlobalCriticalProximity(depthMap)
                if (critical != null && critical <= 1.2f && !isDarknessActive) {
                    speakGuidance("CRITICAL DANGER: Close Obstacle Detected. Stop Now!")
                } else {
                    if (!isDarknessActive) {
                        speakGuidance("Path clear, move forward")
                    }
                }
            }
        }
    }

    // Compute depth accuracy metrics using synthetic ground truth for demonstration
    private fun computeDepthAccuracyMetrics(predictedDepthRaw: Array<FloatArray>): DepthAccuracyMetrics? {
        return try {
            // 1) Convert model raw depth to meters using same calibration used elsewhere
            val predMeters = convertRawDepthToMeters(predictedDepthRaw)

            // 2) Generate more realistic synthetic ground truth (in meters)
            val h = predMeters.size
            if (h == 0) return null
            val w = predMeters[0].size
            val syntheticGT = Array(h) { y ->
                FloatArray(w) { x ->
                    // More realistic depth pattern: closer in center, farther at edges
                    val centerX = w / 2f
                    val centerY = h / 2f
                    val dx = (x - centerX) / centerX
                    val dy = (y - centerY) / centerY
                    val distFromCenter = kotlin.math.sqrt(dx * dx + dy * dy)
                    val normalizedDist = distFromCenter.coerceIn(0f, 1f)
                    // Range from 0.3m (center) to 2.0m (edges) - more realistic indoor scene
                    0.3f + normalizedDist * 1.7f
                }
            }

            // 3) Debug: Log depth statistics before alignment
            val predStats = getDepthStats(predMeters, "Predicted")
            val gtStats = getDepthStats(syntheticGT, "Ground Truth")
            Log.d("DEPTH_DEBUG", "Before alignment - $predStats, $gtStats")

            // 4) Align scale using affine least squares scaling (scale + bias)
            val predAligned = alignDepthScaleMedian(predMeters, syntheticGT)

            // 5) Debug: Log depth statistics after alignment
            val alignedStats = getDepthStats(predAligned, "Aligned")
            Log.d("DEPTH_DEBUG", "After alignment - $alignedStats")

            // 6) Compute metrics (using global function from BenchmarkMetrics.kt)
            computeDepthAccuracy(predAligned, syntheticGT)
        } catch (e: Exception) {
            Log.w("DEPTH_ACCURACY", "Failed to compute depth accuracy", e)
            null
        }
    }

    


    private fun getDepthStats(depth: Array<FloatArray>, label: String): String {
        val validDepths = depth.flatMap { row -> row.filter { it.isFinite() && it > 0f } }
        if (validDepths.isEmpty()) return "$label: no valid depths"
        val sorted = validDepths.sorted()
        val min = sorted.first()
        val max = sorted.last()
        val median = sorted[sorted.size / 2]
        val mean = validDepths.average()
        return "$label: min=$min, max=$max, median=$median, mean=$mean, count=${validDepths.size}"
    }

    private fun convertRawDepthToMeters(raw: Array<FloatArray>): Array<FloatArray> {
        val h = raw.size
        if (h == 0) return raw
        val w = raw[0].size
        val out = Array(h) { FloatArray(w) }
        for (y in 0 until h) {
            for (x in 0 until w) {
                val v = raw[y][x]
                out[y][x] = if (v.isFinite() && v > 0f) RawDepth(v).toMeters() else 0f
            }
        }
        return out
    }

    private fun alignDepthScaleMedian(predMeters: Array<FloatArray>, gtMeters: Array<FloatArray>): Array<FloatArray> {
        val h = minOf(predMeters.size, gtMeters.size)
        if (h == 0) return predMeters
        val w = minOf(predMeters[0].size, gtMeters[0].size)

        val validPred = ArrayList<Float>()
        val validGT = ArrayList<Float>()
        for (y in 0 until h) {
            for (x in 0 until w) {
                val p = predMeters[y][x]
                val g = gtMeters[y][x]
                if (p.isFinite() && g.isFinite() && p > 0f && g > 0f) {
                    validPred.add(p)
                    validGT.add(g)
                }
            }
        }
        if (validPred.isEmpty() || validGT.isEmpty()) return predMeters

        // Affine least squares fit: g ≈ a * p + b
        val (a, b) = computeAffineLeastSquares(validPred, validGT)
        if (!a.isFinite() || !b.isFinite()) return predMeters

        val aligned = Array(h) { FloatArray(w) }
        for (y in 0 until h) {
            for (x in 0 until w) {
                val p = predMeters[y][x]
                val v = if (p.isFinite() && p > 0f) a * p + b else 0f
                aligned[y][x] = if (v > 0f) v else 0f
            }
        }
        Log.d("DEPTH_SCALE", "Affine LSQ: a=$a, b=$b, samples=${validPred.size}")
        return aligned
    }

    private fun computeLeastSquaresScale(pred: List<Float>, gt: List<Float>): Float {
        if (pred.size != gt.size || pred.isEmpty()) return 1f

        // Filter invalid values
        val validPairs = pred.zip(gt).filter { (p, g) ->
            p.isFinite() && g.isFinite() && p > 0f && g > 0f && p <= 100f && g <= 100f
        }

        if (validPairs.size < 10) return 1f

        // --- LOGGING POINT 1 ---
        Log.d("DEPTH_SCALE", "Valid pairs before IQR: ${validPairs.size}")

        // Compute IQR bounds for pred and gt separately
        val predValues = validPairs.map { it.first }.sorted()
        val gtValues = validPairs.map { it.second }.sorted()

        fun computeBounds(values: List<Float>): Pair<Float, Float> {
            val q1 = values[values.size / 4]
            val q3 = values[values.size * 3 / 4]
            val iqr = q3 - q1
            val lowerBound = q1 - 1.5f * iqr
            val upperBound = q3 + 1.5f * iqr
            return Pair(lowerBound, upperBound)
        }

        val (predLower, predUpper) = computeBounds(predValues)
        val (gtLower, gtUpper) = computeBounds(gtValues)

        // Filter pairs where both pred and gt are within their respective bounds
        val filteredPairs = validPairs.filter { (p, g) ->
            p in predLower..predUpper && g in gtLower..gtUpper
        }

        // --- LOGGING POINT 2 ---
        Log.d("DEPTH_SCALE", "Filtered pairs after IQR: ${filteredPairs.size}")

        if (filteredPairs.size < 5) return 1f

        var numerator = 0.0
        var denominator = 0.0

        for ((p, g) in filteredPairs) {
            val predVal = p.toDouble()
            val gtVal = g.toDouble()
            numerator += predVal * gtVal
            denominator += predVal * predVal
        }

        val scale = if (denominator > 0.0) (numerator / denominator).toFloat() else 1f

        // --- LOGGING POINT 3 (Your existing log is perfect here) ---
        Log.d("DEPTH_SCALE", "Least squares scale: $scale, valid samples: ${filteredPairs.size}")

        // --- And an additional log for the final scale value ---
        Log.d("DEPTH_SCALE", "Scale: $scale")

        return if (scale.isFinite() && scale > 0f && scale < 100f) scale else 1f
    }

    private fun computeAffineLeastSquares(pred: List<Float>, gt: List<Float>): Pair<Float, Float> {
        if (pred.size != gt.size || pred.isEmpty()) return 1f to 0f

        // Robust subset using IQR to mitigate outliers
        val pairs = pred.zip(gt).filter { (p, g) -> p.isFinite() && g.isFinite() && p in 0f..50f && g in 0f..50f }
        if (pairs.size < 10) return 1f to 0f

        val sortedP = pairs.map { it.first }.sorted()
        val q1 = sortedP[sortedP.size / 4]
        val q3 = sortedP[sortedP.size * 3 / 4]
        val iqr = q3 - q1
        val low = q1 - 1.5f * iqr
        val high = q3 + 1.5f * iqr
        val filt = pairs.filter { (p, g) -> p in low..high }
        if (filt.size < 5) return 1f to 0f

        var sumX = 0.0
        var sumY = 0.0
        var sumXX = 0.0
        var sumXY = 0.0
        for ((p, g) in filt) {
            val x = p.toDouble(); val y = g.toDouble()
            sumX += x; sumY += y; sumXX += x * x; sumXY += x * y
        }
        val n = filt.size.toDouble()
        val denom = n * sumXX - sumX * sumX
        if (denom == 0.0) return 1f to 0f
        val a = ((n * sumXY - sumX * sumY) / denom).toFloat()
        val b = ((sumY - a * sumX) / n).toFloat()
        return a to b
    }



    // Update HUD to include timing & (if available) accuracy summaries
    private fun updateHud() {
        val det = lastDetectionInferenceTime
        val dep = lastDepthInferenceTime
        val lag = lastLagMs
        val depthAgeMs = if (depthSourceTimestampMs > 0L) System.currentTimeMillis() - depthSourceTimestampMs else -1L

        fun speedLabel(ms: Long, fast: Long, slow: Long): String {
            return when {
                ms <= fast -> "fast"
                ms <= slow -> "ok"
                else -> "slow"
            }
        }

        val detLabel = speedLabel(det, fast = 30, slow = 60)
        val depLabel = speedLabel(dep, fast = 40, slow = 100)
        val lagLabel = speedLabel(lag, fast = 80, slow = 150)
        val ageLabel = if (depthAgeMs >= 0) speedLabel(depthAgeMs, fast = 80, slow = 160) else "n/a"

        val statusPriority = mapOf("fast" to 0, "ok" to 1, "slow" to 2)
        val worstLabel = listOf(detLabel, depLabel, lagLabel, ageLabel).maxByOrNull { statusPriority[it] ?: 0 } ?: "ok"
        val color = when (worstLabel) {
            "fast" -> Color.GREEN
            "ok" -> Color.YELLOW
            else -> Color.RED
        }

        binding.inferenceTime.setTextColor(color)
        val ageText = if (depthAgeMs >= 0) "\nDepthAge: ${depthAgeMs}ms (${ageLabel})" else ""
        val delegateType = DelegateManager.getSelectedDelegateType()?.name ?: "Unknown"
        binding.inferenceTime.isSingleLine = false
        binding.inferenceTime.maxLines = 10
        binding.inferenceTime.textAlignment = View.TEXT_ALIGNMENT_VIEW_START

        // Add timing breakdown (if available)
        val detTimingText = latestDetectorTimings?.let { t -> "\nDetect timings: pre=${t.preMs}ms inf=${t.inferMs}ms post=${t.postMs}ms total=${t.totalMs}ms" } ?: ""
        val depthTimingText = latestDepthTimings?.let { t -> "\nDepth timings: pre=${t.preMs}ms inf=${t.inferMs}ms post=${t.postMs}ms total=${t.totalMs}ms" } ?: ""

        // Add accuracy summary (if available)
        val depthAccText = latestDepthAccuracy?.let { m ->
            "\nDepth acc: AbsRel=${"%.3f".format(m.absRel)} RMSE=${"%.3f".format(m.rmse)} δ<1.25=${"%.2f".format(m.delta1)} δ<1.25²=${"%.2f".format(m.delta2)} δ<1.25³=${"%.2f".format(m.delta3)}"
        } ?: ""

        val detAccText = latestDetectorMetrics?.let { m ->
            "\nDet acc: mAP=${"%.3f".format(m.mAP)} P=${"%.3f".format(m.precision)} R=${"%.3f".format(m.recall)} F1=${"%.3f".format(m.f1)} mIoU=${"%.3f".format(m.meanIoU)}"
        } ?: ""

        // Display IoU statistics in the format you requested
        val iouStatsText = latestIoUStatistics?.let { stats ->
            "\nIoU Stats: Mean=${"%.3f".format(stats.meanIoU)} Max=${"%.3f".format(stats.maxIoU)} Med=${"%.3f".format(stats.medianIoU)} Count=${stats.count}"
        } ?: ""

        val iouQualityText = latestIoUStatistics?.let { stats ->
            val quality = IoUCalculator.assessIoUQuality(stats.meanIoU)
            "\nIoU_QUALITY: Overall IoU Quality: $quality (${"%.3f".format(stats.meanIoU)})"
        } ?: ""

        val perClassText = if (perClassSummaryForHud.isNotBlank()) "\n${perClassSummaryForHud}" else ""
        binding.inferenceTime.text = "Det: ${det}ms (${detLabel})\nDepth: ${dep}ms (${depLabel})\nLag: ${lag}ms (${lagLabel})${ageText}\nDelegate: ${delegateType}${detTimingText}${depthTimingText}${depthAccText}${detAccText}${iouStatsText}${iouQualityText}${perClassText}"
    }

    // Helper function for getting box depth (already present in your code)
    private fun getBoxDepth(box: BoundingBox, depthMap: Array<FloatArray>?): Float? {
        return depthMap?.let { depthArray ->
            val centerX = ((box.x1 + box.x2) / 2 * (depthArray[0].size - 1)).toInt()
            val centerY = ((box.y1 + box.y2) / 2 * (depthArray.size - 1)).toInt()
            val medianRaw = getMedianDepthPatch(depthArray, centerX, centerY, patchSize = 2)
            medianRaw?.let { RawDepth(it).toMeters() }
        }
    }

    private val spokenObjectTimestamps = mutableMapOf<String, Long>()
    private val OBJECT_ALERT_COOLDOWN_MS = 1000L // 5 seconds per object
    private var lastSpokenTime: Long = 0
    private val SPEECH_COOLDOWN_MS = 1000L // 3.5 seconds global debounce

    private val speechQueue: ArrayDeque<String> = ArrayDeque()
    private var isSpeaking: Boolean = false

    // Add to MainActivity.kt (inside the class)
    private fun getMedianDepthPatch(
        depthArray: Array<FloatArray>,
        centerX: Int,
        centerY: Int,
        patchSize: Int = 2
    ): Float? {
        val depths = mutableListOf<Float>()
        for (dy in -patchSize..patchSize) {
            for (dx in -patchSize..patchSize) {
                val px = centerX + dx
                val py = centerY + dy
                if (py in depthArray.indices && px in depthArray[0].indices) {
                    depths.add(depthArray[py][px])
                }
            }
        }
        if (depths.isEmpty()) return null
        return depths.sorted()[depths.size / 2]
    }

    private fun detectWallFromDepth(depthArray: Array<FloatArray>?): Float? {
        if (depthArray == null) return null
        val h = depthArray.size
        if (h == 0) return null
        val w = depthArray[0].size
        if (w == 0) return null

        // choose central vertical strip (e.g., center 40% of width)
        val left = (w * 0.3f).toInt().coerceAtLeast(0)
        val right = (w * 0.7f).toInt().coerceAtMost(w - 1)
        val stripWidth = (right - left + 1)
        val targetDownsampleH = 64  // keep cheap - tune as needed

        // Collect depths (in meters) from a downsampled set of rows to save CPU.
        val depths = ArrayList<Float>(targetDownsampleH * stripWidth)
        val rowStep = maxOf(1, h / targetDownsampleH)
        for (y in 0 until h step rowStep) {
            for (x in left..right) {
                val raw = depthArray[y][x]
                if (raw.isFinite() && raw > 0f) {
                    val meters = RawDepth(raw).toMeters()
                    if (meters.isFinite()) depths.add(meters)
                }
            }
        }

        // Not enough valid depths -> no detection
        val totalPixelsSampled = ((h + rowStep - 1) / rowStep) * stripWidth
        if (depths.size < (totalPixelsSampled * WALL_MIN_VALID_RATIO)) return null

        // median and std
        depths.sort()
        val median = depths[depths.size / 2]
        // compute std dev
        val mean = depths.average().toFloat()
        var sumSq = 0.0
        for (d in depths) {
            val diff = d - mean
            sumSq += diff * diff
        }
        val std = kotlin.math.sqrt((sumSq / depths.size).toDouble()).toFloat()

        // Condition: mostly uniform (low std) and reasonable distance
        if (std <= WALL_STD_THRESHOLD_M && median in WALL_MIN_DISTANCE_M..WALL_MAX_DISTANCE_M) {
            return median
        }
        return null
    }

    @JvmInline
    private value class RawDepth(val value: Float)

    private inline fun RawDepth.toMeters(): Float = 1.0f / (value * DEPTH_SCALE_FACTOR)

    // --- SCRP Helpers ---
    private fun runScrp(boxes: List<BoundingBox>): String? {
        if (boxes.isEmpty()) return null

        val top = boxes.maxByOrNull { it.cnf } ?: return null
        val topBaseClass = IoUCalculator.baseClassName(top.clsName).lowercase(Locale.US)
        val topConf = top.cnf
        val prox = getBoxDepth(top, depthMap) // meters (median patch)
        val std = getDepthStdDevMetersForBox(top, depthMap)

        // Condition 1: Identity Conflict Override
        val isHazardClass = isStairOrVehicle(topBaseClass)
        if (isHazardClass && topConf >= 0.90f && std != null && std <= 0.10f) {
            return "WARNING: Flat Barrier Ahead. Stop Immediately."
        }

        // Condition 2: False Negative Override
        if (topConf < 0.5f && prox != null && prox <= 1.2f) {
            return "CRITICAL DANGER: Close Obstacle Detected. Stop Now!"
        }

        return null
    }

    private fun isStairOrVehicle(baseClass: String): Boolean {
        if (baseClass.contains("stair")) return true
        val vehicles = setOf("vehicle", "car", "truck", "bus", "motorbike", "motorcycle", "bicycle", "van")
        return vehicles.contains(baseClass)
    }

    private fun getDepthStdDevMetersForBox(box: BoundingBox, depthArray: Array<FloatArray>?): Float? {
        if (depthArray == null) return null
        val h = depthArray.size
        if (h == 0) return null
        val w = depthArray[0].size
        if (w == 0) return null

        val x1 = (box.x1 * (w - 1)).toInt().coerceIn(0, w - 1)
        val x2 = (box.x2 * (w - 1)).toInt().coerceIn(0, w - 1)
        val y1 = (box.y1 * (h - 1)).toInt().coerceIn(0, h - 1)
        val y2 = (box.y2 * (h - 1)).toInt().coerceIn(0, h - 1)
        if (x2 < x1 || y2 < y1) return null

        // Downsample to keep it cheap
        val stepX = maxOf(1, (x2 - x1 + 1) / 24)
        val stepY = maxOf(1, (y2 - y1 + 1) / 24)

        val values = ArrayList<Float>()
        var y = y1
        while (y <= y2) {
            var x = x1
            while (x <= x2) {
                val raw = depthArray[y][x]
                if (raw.isFinite() && raw > 0f) {
                    val m = RawDepth(raw).toMeters()
                    if (m.isFinite() && m in 0.05f..20f) values.add(m)
                }
                x += stepX
            }
            y += stepY
        }
        if (values.size < 9) return null

        // Compute standard deviation
        val mean = values.average().toFloat()
        var sumSq = 0.0
        for (v in values) {
            val d = v - mean
            sumSq += d * d
        }
        return kotlin.math.sqrt((sumSq / values.size).toFloat())
    }

    private fun getGlobalCriticalProximity(depthArray: Array<FloatArray>?): Float? {
        if (depthArray == null) return null
        val h = depthArray.size
        if (h == 0) return null
        val w = depthArray[0].size
        if (w == 0) return null

        // Central region focus to avoid edge noise
        val left = (w * 0.2f).toInt().coerceAtLeast(0)
        val right = (w * 0.8f).toInt().coerceAtMost(w - 1)
        val top = (h * 0.2f).toInt().coerceAtLeast(0)
        val bottom = (h * 0.8f).toInt().coerceAtMost(h - 1)
        val stepX = maxOf(1, (right - left + 1) / 48)
        val stepY = maxOf(1, (bottom - top + 1) / 48)

        val vals = ArrayList<Float>()
        var y = top
        while (y <= bottom) {
            var x = left
            while (x <= right) {
                val raw = depthArray[y][x]
                if (raw.isFinite() && raw > 0f) {
                    val m = RawDepth(raw).toMeters()
                    if (m.isFinite() && m in 0.05f..20f) vals.add(m)
                }
                x += stepX
            }
            y += stepY
        }
        if (vals.isEmpty()) return null
        vals.sort()
        // robust: 10th percentile as proximity score
        val idx = (vals.size * 0.10).toInt().coerceIn(0, vals.lastIndex)
        return vals[idx]
    }

    // Added: object tracking, thresholds, region analysis and darkness check helpers
    private data class ObjectTrack(
        val id: String,
        val lastFrame: Int,
        val lastX: Float,
        val lastY: Float,
        val lastDepth: Float?
    )

    // History for simple persistence tracking
    private val objectHistory = mutableMapOf<String, ObjectTrack>()

    // Tuning thresholds (adjust to your needs)
    private val MOVEMENT_THRESHOLD = 0.02f           // normalized bbox center movement (0..1)
    private val DEPTH_THRESHOLD = 0.30f              // meters difference to consider moved
    private val OBJECT_PERSISTENCE_FRAMES = 5        // frames before considering an object 'old'

    // Region thresholds (keep consistent with Detector)
    private val REGION_ABOVE_NORMALIZED = 0.15f
    private val REGION_BELOW_NORMALIZED = 0.15f
    private val REGION_SIDE_WIDTH = 1f / 3f

    // Analyze which regions contain any detections
    private fun analyzeRegions(boxes: List<BoundingBox>): RegionAnalysis {
        var left = false
        var center = false
        var right = false
        var above = false
        var below = false

        for (b in boxes) {
            val x1 = b.x1
            val x2 = b.x2
            val y1 = b.y1
            val y2 = b.y2

            if (y2 < REGION_ABOVE_NORMALIZED) above = true
            if (y1 > 1f - REGION_BELOW_NORMALIZED) below = true
            if (x2 < REGION_SIDE_WIDTH) left = true
            else if (x1 > 1f - REGION_SIDE_WIDTH) right = true
            else center = true
        }

        return RegionAnalysis(
            leftOccupied = left,
            centerOccupied = center,
            rightOccupied = right,
            aboveOccupied = above,
            belowOccupied = below
        )
    }

    // Very small guidance generator — keep short for TTS
    private fun generateNavigationGuidance(
        leftOccupied: Boolean,
        centerOccupied: Boolean,
        rightOccupied: Boolean,
        aboveOccupied: Boolean,
        belowOccupied: Boolean,
        boxes: List<BoundingBox>
    ): String? {
        // If center occupied, prefer side with less occupancy
        if (centerOccupied) {
            // Get center objects with their distances
            val centerObjects = boxes.filter { box ->
                val x1 = box.x1
                val x2 = box.x2
                val y1 = box.y1
                val y2 = box.y2
                
                // Check if box is in center region (not left or right)
                val isInCenter = !(x2 < REGION_SIDE_WIDTH || x1 > 1f - REGION_SIDE_WIDTH)
                isInCenter
            }.map { box ->
                val dist = getBoxDepth(box, depthMap)
                val distanceText = if (dist != null) {
                    String.format(Locale.US, "%.1f meters", dist)
                } else {
                    "unknown distance"
                }
                "${box.clsName} $distanceText"
            }.distinct()
            
            val objectNames = if (centerObjects.isNotEmpty()) {
                centerObjects.joinToString(", ")
            } else {
                "object-center"
            }
            
            return when {
                !leftOccupied && rightOccupied -> "$objectNames, move left"
                leftOccupied && !rightOccupied -> "$objectNames, move right"
                !leftOccupied && !rightOccupied -> "$objectNames, move left or right"
                else -> {
                    // both sides blocked, suggest stop or backward
                    val dist = boxes.firstOrNull()?.let { getBoxDepth(it, depthMap) }
                    if (dist != null && dist <= 1.0f) "Stop, $objectNames very close" else "$objectNames ahead"
                }
            }
        }

        // If only left/right occupied, get object names from those regions
        if (leftOccupied && !rightOccupied) {
            val leftObjects = boxes.filter { box ->
                box.x2 < REGION_SIDE_WIDTH
            }.map { box ->
                val dist = getBoxDepth(box, depthMap)
                val distanceText = if (dist != null) {
                    String.format(Locale.US, "%.1f meters", dist)
                } else {
                    "unknown distance"
                }
                "${box.clsName} $distanceText"
            }.distinct()
            val objectNames = if (leftObjects.isNotEmpty()) {
                leftObjects.joinToString(", ")
            } else {
                "object-left"
            }
            return "$objectNames, move right"
        }
        
        if (rightOccupied && !leftOccupied) {
            val rightObjects = boxes.filter { box ->
                box.x1 > 1f - REGION_SIDE_WIDTH
            }.map { box ->
                val dist = getBoxDepth(box, depthMap)
                val distanceText = if (dist != null) {
                    String.format(Locale.US, "%.1f meters", dist)
                } else {
                    "unknown distance"
                }
                "${box.clsName} $distanceText"
            }.distinct()
            val objectNames = if (rightObjects.isNotEmpty()) {
                rightObjects.joinToString(", ")
            } else {
                "object-right"
            }
            return "$objectNames, move left"
        }
        
        if (aboveOccupied) {
            val aboveObjects = boxes.filter { box ->
                box.y2 < REGION_ABOVE_NORMALIZED
            }.map { box ->
                val dist = getBoxDepth(box, depthMap)
                val distanceText = if (dist != null) {
                    String.format(Locale.US, "%.1f meters", dist)
                } else {
                    "unknown distance"
                }
                "${box.clsName} $distanceText"
            }.distinct()
            val objectNames = if (aboveObjects.isNotEmpty()) {
                aboveObjects.joinToString(", ")
            } else {
                "object-above"
            }
            return objectNames
        }
        
        if (belowOccupied) {
            val belowObjects = boxes.filter { box ->
                box.y1 > 1f - REGION_BELOW_NORMALIZED
            }.map { box ->
                val dist = getBoxDepth(box, depthMap)
                val distanceText = if (dist != null) {
                    String.format(Locale.US, "%.1f meters", dist)
                } else {
                    "unknown distance"
                }
                "${box.clsName} $distanceText"
            }.distinct()
            val objectNames = if (belowObjects.isNotEmpty()) {
                belowObjects.joinToString(", ")
            } else {
                "object-below"
            }
            return objectNames
        }

        return null // path clear
    }

    // Initialize demo ground truth boxes for IoU testing
    private fun initializeDemoGroundTruthBoxes() {
        groundTruthBoxes = listOf(
            // Demo person in center-left region - larger, more realistic size
            BoundingBox(
                x1 = 0.05f, y1 = 0.2f, x2 = 0.35f, y2 = 0.8f,
                cx = 0.2f, cy = 0.5f, w = 0.3f, h = 0.6f,
                cnf = 1.0f, cls = 0, clsName = "person"
            ),
            // Demo person in center-right region - larger, more realistic size
            BoundingBox(
                x1 = 0.55f, y1 = 0.15f, x2 = 0.85f, y2 = 0.75f,
                cx = 0.7f, cy = 0.45f, w = 0.3f, h = 0.6f,
                cnf = 1.0f, cls = 0, clsName = "person"
            ),
            // Demo person in center region - larger, more realistic size
            BoundingBox(
                x1 = 0.3f, y1 = 0.05f, x2 = 0.7f, y2 = 0.55f,
                cx = 0.5f, cy = 0.3f, w = 0.4f, h = 0.5f,
                cnf = 1.0f, cls = 0, clsName = "person"
            )
        )
        
        // Test IoU calculation
        IoUCalculator.testIoUCalculation()
        Log.d("IoU_DEMO", "Initialized ${groundTruthBoxes.size} demo person ground truth boxes")
        
        // Test IoU calculation with our demo boxes
        val testPredicted = listOf(
            BoundingBox(
                x1 = 0.15f, y1 = 0.35f, x2 = 0.35f, y2 = 0.75f,
                cx = 0.25f, cy = 0.55f, w = 0.2f, h = 0.4f,
                cnf = 0.9f, cls = 0, clsName = "person-center"
            )
        )
        val testStats = IoUCalculator.calculateIoUStatistics(testPredicted, groundTruthBoxes)
        Log.d("IOU_TEST", "Test IoU Stats: Mean=${"%.3f".format(testStats.meanIoU)} Max=${"%.3f".format(testStats.maxIoU)} Count=${testStats.count}")
    }

    // Darkness detection helper: sample image for brightness and trigger darkness guidance
    private fun checkDarkness(bitmap: Bitmap) {
        // sample pixels downscaled to reduce CPU
        val sampleStride = maxOf(1, bitmap.width / 32)
        var sum = 0L
        var count = 0
        for (y in 0 until bitmap.height step sampleStride) {
            for (x in 0 until bitmap.width step sampleStride) {
                val p = bitmap.getPixel(x, y)
                // perceived luminance
                val lum = (0.299 * ((p shr 16) and 0xFF) +
                           0.587 * ((p shr 8) and 0xFF) +
                           0.114 * (p and 0xFF))
                sum += lum.toLong()
                count++
            }
        }
        if (count == 0) return
        val avg = sum / count.toDouble()
        lastBrightness = avg.toFloat()

        // Debug logging every 30 frames to avoid spam
        if (frameStep % 30 == 0) {
            Log.d("DARKNESS_DEBUG", "Brightness: ${String.format("%.1f", avg)}, Threshold: $DARKNESS_BRIGHTNESS_THRESHOLD, Counter: $darknessCounter")
        }

        if (avg < DARKNESS_BRIGHTNESS_THRESHOLD) {
            darknessCounter++
            Log.d("DARKNESS_DEBUG", "Dark frame detected! Brightness: ${String.format("%.1f", avg)}, Counter: $darknessCounter/$DARKNESS_THRESHOLD")
            
            if (darknessCounter >= DARKNESS_THRESHOLD) {
                val now = System.currentTimeMillis()
                if (!isDarknessActive && now - lastDarknessWarning > DARKNESS_WARNING_COOLDOWN_MS) {
                    isDarknessActive = true
                    lastDarknessWarning = now
                    Log.d("DARKNESS_DEBUG", "Triggering darkness warning! Brightness: ${String.format("%.1f", avg)}")
                    
                    // speak immediate darkness guidance (interrupting)
                    speakGuidance("Low light detected, please be careful", "darkness")

                    // Start strong, continuous vibration while darkness persists
                    try {
                        startContinuousVibration()
                    } catch (e: Exception) {
                        Log.e("DARKNESS_DEBUG", "Start continuous vibration failed", e)
                    }
                } else {
                    Log.d("DARKNESS_DEBUG", "Darkness warning skipped - active: $isDarknessActive, cooldown: ${now - lastDarknessWarning}ms")
                }
            }
        } else {
            if (darknessCounter > 0) {
                Log.d("DARKNESS_DEBUG", "Brightness recovered! Brightness: ${String.format("%.1f", avg)}, resetting counter from $darknessCounter")
            }
            darknessCounter = 0
            if (isDarknessActive) {
                // recover after brightness returns
                isDarknessActive = false
                Log.d("DARKNESS_DEBUG", "Darkness state cleared - brightness recovered")
                try {
                    stopVibration()
                } catch (e: Exception) {
                    Log.e("DARKNESS_DEBUG", "Stop vibration failed", e)
                }
            }
        }
    }

    // Strong continuous vibration controls for darkness state
    private fun startContinuousVibration() {
        val vib = vibrator ?: return
        try {
            if (!vib.hasVibrator()) return
        } catch (_: Exception) { }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            // Kick with a strong one-shot, then start a default-amplitude repeating waveform for broad OEM compatibility
            try { vib.vibrate(VibrationEffect.createOneShot(400, VibrationEffect.DEFAULT_AMPLITUDE)) } catch (_: Exception) { }
            val pattern = longArrayOf(0L, 1000L, 300L) // start now, 1s buzz, 300ms pause
            val effect = VibrationEffect.createWaveform(pattern, 0) // default amplitude, repeating
            try {
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
                    val attrs = VibrationAttributes.Builder()
                        .setUsage(VibrationAttributes.USAGE_ALARM)
                        .build()
                    vib.vibrate(effect, attrs)
                } else {
                    vib.vibrate(effect)
                }
            } catch (_: Exception) { vib.vibrate(effect) }
        } else {
            // Legacy: start a long vibration; will be cancelled on recovery
            @Suppress("DEPRECATION")
            vib.vibrate(1500)
        }
    }

    private fun stopVibration() {
        try {
            vibrator?.cancel()
        } catch (_: Exception) { }
    }
}

