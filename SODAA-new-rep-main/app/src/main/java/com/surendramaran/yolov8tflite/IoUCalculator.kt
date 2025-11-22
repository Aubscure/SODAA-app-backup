package com.surendramaran.yolov8tflite

import android.util.Log
import kotlin.math.max
import kotlin.math.min

/**
 * Comprehensive IoU (Intersection over Union) calculator for object detection
 * Supports multiple IoU calculation methods and metrics
 */
object IoUCalculator {
    
    /**
     * Standard IoU calculation between two bounding boxes
     * Formula: IoU = Area of Intersection / Area of Union
     */
    fun computeIoU(boxA: BoundingBox, boxB: BoundingBox): Float {
        // Calculate intersection coordinates
        val xLeft = maxOf(boxA.x1, boxB.x1)
        val yTop = maxOf(boxA.y1, boxB.y1)
        val xRight = minOf(boxA.x2, boxB.x2)
        val yBottom = minOf(boxA.y2, boxB.y2)

        // Calculate intersection dimensions
        val intersectionWidth = maxOf(0f, xRight - xLeft)
        val intersectionHeight = maxOf(0f, yBottom - yTop)
        val intersectionArea = intersectionWidth * intersectionHeight

        // Calculate individual box areas
        val areaA = (boxA.x2 - boxA.x1) * (boxA.y2 - boxA.y1)
        val areaB = (boxB.x2 - boxB.x1) * (boxB.y2 - boxB.y1)
        
        // Calculate union area
        val unionArea = areaA + areaB - intersectionArea

        return if (unionArea > 0f) intersectionArea / unionArea else 0f
    }

    /**
     * Alternative IoU calculation using width/height properties
     * This matches the existing implementation in Detector.kt
     */
    fun computeIoUWithDimensions(boxA: BoundingBox, boxB: BoundingBox): Float {
        val x1 = maxOf(boxA.x1, boxB.x1)
        val y1 = maxOf(boxA.y1, boxB.y1)
        val x2 = minOf(boxA.x2, boxB.x2)
        val y2 = minOf(boxA.y2, boxB.y2)
        val intersectionArea = maxOf(0F, x2 - x1) * maxOf(0F, y2 - y1)
        val box1Area = boxA.w * boxA.h
        val box2Area = boxB.w * boxB.h
        return intersectionArea / (box1Area + box2Area - intersectionArea)
    }

    /**
     * Calculate IoU between predicted box and ground truth box
     * Returns detailed IoU metrics
     */
    data class IoUMetrics(
        val iou: Float,
        val intersectionArea: Float,
        val unionArea: Float,
        val boxAArea: Float,
        val boxBArea: Float,
        val overlapRatio: Float // intersection / min(boxA, boxB)
    )

    fun computeDetailedIoU(boxA: BoundingBox, boxB: BoundingBox): IoUMetrics {
        val xLeft = maxOf(boxA.x1, boxB.x1)
        val yTop = maxOf(boxA.y1, boxB.y1)
        val xRight = minOf(boxA.x2, boxB.x2)
        val yBottom = minOf(boxA.y2, boxB.y2)

        val intersectionWidth = maxOf(0f, xRight - xLeft)
        val intersectionHeight = maxOf(0f, yBottom - yTop)
        val intersectionArea = intersectionWidth * intersectionHeight

        val areaA = (boxA.x2 - boxA.x1) * (boxA.y2 - boxA.y1)
        val areaB = (boxB.x2 - boxB.x1) * (boxB.y2 - boxB.y1)
        val unionArea = areaA + areaB - intersectionArea

        val iou = if (unionArea > 0f) intersectionArea / unionArea else 0f
        val overlapRatio = if (min(areaA, areaB) > 0f) intersectionArea / min(areaA, areaB) else 0f

        return IoUMetrics(
            iou = iou,
            intersectionArea = intersectionArea,
            unionArea = unionArea,
            boxAArea = areaA,
            boxBArea = areaB,
            overlapRatio = overlapRatio
        )
    }

    /**
     * Calculate average IoU for a list of predicted boxes against ground truth
     */
    fun calculateAverageIoU(predictedBoxes: List<BoundingBox>, groundTruthBoxes: List<BoundingBox>): Float {
        if (predictedBoxes.isEmpty() || groundTruthBoxes.isEmpty()) return 0f

        var totalIoU = 0f
        var matchedPairs = 0

        for (predBox in predictedBoxes) {
            var bestIoU = 0f
            for (gtBox in groundTruthBoxes) {
                val iou = computeIoU(predBox, gtBox)
                if (iou > bestIoU) {
                    bestIoU = iou
                }
            }
            totalIoU += bestIoU
            matchedPairs++
        }

        return if (matchedPairs > 0) totalIoU / matchedPairs else 0f
    }

    /**
     * Calculate IoU statistics for multiple boxes
     */
    data class IoUStatistics(
        val meanIoU: Float,
        val maxIoU: Float,
        val minIoU: Float,
        val medianIoU: Float,
        val count: Int
    )

    fun calculateIoUStatistics(predictedBoxes: List<BoundingBox>, groundTruthBoxes: List<BoundingBox>): IoUStatistics {
        if (predictedBoxes.isEmpty() || groundTruthBoxes.isEmpty()) {
            return IoUStatistics(0f, 0f, 0f, 0f, 0)
        }

        val iouValues = mutableListOf<Float>()

        for (predBox in predictedBoxes) {
            var bestIoU = 0f
            for (gtBox in groundTruthBoxes) {
                val iou = computeIoU(predBox, gtBox)
                if (iou > bestIoU) {
                    bestIoU = iou
                }
            }
            iouValues.add(bestIoU)
        }

        val sortedIoUs = iouValues.sorted()
        val meanIoU = iouValues.average().toFloat()
        val maxIoU = iouValues.maxOrNull() ?: 0f
        val minIoU = iouValues.minOrNull() ?: 0f
        val medianIoU = if (sortedIoUs.size % 2 == 0) {
            (sortedIoUs[sortedIoUs.size / 2 - 1] + sortedIoUs[sortedIoUs.size / 2]) / 2f
        } else {
            sortedIoUs[sortedIoUs.size / 2]
        }

        return IoUStatistics(meanIoU, maxIoU, minIoU, medianIoU, iouValues.size)
    }

    /**
     * Return the base class name (strip any region suffix like "-left", "-center", etc.)
     */
    fun baseClassName(clsName: String): String {
        return clsName.substringBefore('-')
    }

    /**
     * Calculate IoU statistics per base class name.
     * Only matches predictions and GTs of the same base class.
     */
    fun calculateIoUStatisticsByClass(
        predictedBoxes: List<BoundingBox>,
        groundTruthBoxes: List<BoundingBox>
    ): Map<String, IoUStatistics> {
        if (predictedBoxes.isEmpty() || groundTruthBoxes.isEmpty()) return emptyMap()

        val predsByBase = predictedBoxes.groupBy { baseClassName(it.clsName) }
        val gtsByBase = groundTruthBoxes.groupBy { baseClassName(it.clsName) }

        val result = mutableMapOf<String, IoUStatistics>()
        for ((base, preds) in predsByBase) {
            val gts = gtsByBase[base] ?: emptyList()
            if (gts.isEmpty()) continue
            val stats = calculateIoUStatistics(preds, gts)
            result[base] = stats
        }
        return result
    }

    /**
     * Demo function to test IoU calculation with sample boxes
     */
    fun testIoUCalculation() {
        // Sample ground truth box
        val gtBox = BoundingBox(
            x1 = 0.2f, y1 = 0.2f, x2 = 0.4f, y2 = 0.4f,
            cx = 0.3f, cy = 0.3f, w = 0.2f, h = 0.2f,
            cnf = 1.0f, cls = 0, clsName = "person"
        )

        // Sample predicted box with partial overlap
        val predBox = BoundingBox(
            x1 = 0.3f, y1 = 0.3f, x2 = 0.5f, y2 = 0.5f,
            cx = 0.4f, cy = 0.4f, w = 0.2f, h = 0.2f,
            cnf = 0.8f, cls = 0, clsName = "person"
        )

        val iou = computeIoU(gtBox, predBox)
        val detailedMetrics = computeDetailedIoU(gtBox, predBox)

        Log.d("IoU_TEST", "Ground Truth Box: (${gtBox.x1}, ${gtBox.y1}) to (${gtBox.x2}, ${gtBox.y2})")
        Log.d("IoU_TEST", "Predicted Box: (${predBox.x1}, ${predBox.y1}) to (${predBox.x2}, ${predBox.y2})")
        Log.d("IoU_TEST", "IoU = $iou")
        Log.d("IoU_TEST", "Detailed Metrics: $detailedMetrics")
        Log.d("IoU_TEST", "YOLOv8n typical IoU range: 0.50 - 0.65")
    }

    /**
     * Quality assessment based on IoU value
     */
    fun assessIoUQuality(iou: Float): String {
        return when {
            iou >= 0.7f -> "Excellent (≥0.7)"
            iou >= 0.5f -> "Good (≥0.5)"
            iou >= 0.3f -> "Fair (≥0.3)"
            iou >= 0.1f -> "Poor (≥0.1)"
            else -> "Very Poor (<0.1)"
        }
    }

    /**
     * Get color based on IoU quality
     */
    fun getIoUQualityColor(iou: Float): Int {
        return when {
            iou >= 0.7f -> android.graphics.Color.GREEN
            iou >= 0.5f -> android.graphics.Color.YELLOW
            iou >= 0.3f -> android.graphics.Color.rgb(255, 165, 0) // Orange
            else -> android.graphics.Color.RED
        }
    }
}
