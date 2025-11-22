package com.surendramaran.yolov8tflite

import android.util.Log
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.gpu.CompatibilityList
import org.tensorflow.lite.gpu.GpuDelegate

/**
 * Simple delegate manager: Standalone GPU -> CPU
 */
object DelegateManager {

    enum class DelegateType { GPU, CPU }

    private var selectedDelegate: DelegateType = DelegateType.CPU
    private var gpuDelegate: GpuDelegate? = null

    /**
     * Returns Interpreter.Options with the best delegate already added.
     * Priority: Standalone GPU (CompatibilityList) -> plain GpuDelegate -> CPU.
     */
    fun selectDelegate(messageCallback: (String) -> Unit): Interpreter.Options {
        val options = Interpreter.Options()

        // Try CompatibilityList first (best device options)
        try {
            val compatList = CompatibilityList()
            if (compatList.isDelegateSupportedOnThisDevice) {
                try {
                    val delegateOptions = compatList.bestOptionsForThisDevice
                    gpuDelegate = GpuDelegate(delegateOptions)
                    options.addDelegate(gpuDelegate)
                    selectedDelegate = DelegateType.GPU
                    messageCallback("Using Standalone GPU delegate (CompatibilityList)")
                    Log.d("DelegateManager", "Standalone GPU delegate selected (CompatibilityList).")
                    return options
                } catch (e: Exception) {
                    Log.w("DelegateManager", "CompatibilityList GPU create failed: ${e.message}")
                    // fall through to plain GpuDelegate attempt
                }
            } else {
                Log.d("DelegateManager", "CompatibilityList reports GPU not supported on this device.")
            }
        } catch (e: Exception) {
            Log.d("DelegateManager", "CompatibilityList check failed: ${e.message}")
        }

        // Try plain GpuDelegate as fallback
        try {
            gpuDelegate = GpuDelegate()
            options.addDelegate(gpuDelegate)
            selectedDelegate = DelegateType.GPU
            messageCallback("Using Standalone GPU delegate (fallback)")
            Log.d("DelegateManager", "Standalone GPU delegate selected (fallback).")
            return options
        } catch (e: Exception) {
            Log.w("DelegateManager", "Plain GpuDelegate creation failed: ${e.message}")
        }

        // Fall back to CPU
        options.setNumThreads(4)
        selectedDelegate = DelegateType.CPU
        messageCallback("Using CPU")
        Log.d("DelegateManager", "Falling back to CPU.")
        return options
    }

    fun getSelectedDelegateType(): DelegateType = selectedDelegate

    fun cleanup() {
        try { gpuDelegate?.close() } catch (_: Exception) {}
        gpuDelegate = null
        selectedDelegate = DelegateType.CPU
        Log.d("DelegateManager", "Cleanup delegates.")
    }
}
