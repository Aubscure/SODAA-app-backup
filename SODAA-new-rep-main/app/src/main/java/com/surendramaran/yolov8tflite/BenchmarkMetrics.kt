package com.surendramaran.yolov8tflite

import kotlin.math.max
import kotlin.math.pow
import kotlin.math.sqrt

data class PipelineTimings(
    val preMs: Long = 0L,
    val inferMs: Long = 0L,
    val postMs: Long = 0L
) {
    val totalMs: Long get() = preMs + inferMs + postMs
}

data class DepthAccuracyMetrics(
    val absRel: Float,
    val rmse: Float,
    val delta1: Float,
    val delta2: Float,
    val delta3: Float,
    val validPixels: Int
)

data class DetectorMetrics(
    val mAP: Float,
    val precision: Float,
    val recall: Float,
    val f1: Float,
    val meanIoU: Float
)

// Depth accuracy calculation (common MiDaS-style metrics)
fun computeDepthAccuracy(pred: Array<FloatArray>, gt: Array<FloatArray>): DepthAccuracyMetrics {
    val h = minOf(pred.size, gt.size)
    if (h == 0) return DepthAccuracyMetrics(0f, 0f, 0f, 0f, 0f, 0)
    val w = minOf(pred[0].size, gt[0].size)

    var absRelSum = 0.0
    var sqSum = 0.0
    var valid = 0
    var delta1Count = 0
    var delta2Count = 0
    var delta3Count = 0

    for (y in 0 until h) {
        for (x in 0 until w) {
            val p = pred[y][x]
            val g = gt[y][x]
            
            // Improved invalid pixel masking - more strict validation
            if (!p.isFinite() || !g.isFinite() || 
                p <= 0f || g <= 0f || 
                p > 100f || g > 100f) { // Reasonable depth range check
                continue
            }
            
            valid++
            val absRel = kotlin.math.abs(g - p) / g
            absRelSum += absRel
            val diff = (g - p).toDouble()
            sqSum += diff * diff
            val ratio = max(p / g, g / p)
            if (ratio < 1.25f) delta1Count++
            if (ratio < 1.25f * 1.25f) delta2Count++
            if (ratio < 1.25f * 1.25f * 1.25f) delta3Count++
        }
    }

    if (valid == 0) return DepthAccuracyMetrics(0f, 0f, 0f, 0f, 0f, 0)

    val absRelAvg = (absRelSum / valid).toFloat()
    val rmse = sqrt((sqSum / valid)).toFloat()
    val d1 = delta1Count.toFloat() / valid
    val d2 = delta2Count.toFloat() / valid
    val d3 = delta3Count.toFloat() / valid

    return DepthAccuracyMetrics(absRelAvg, rmse, d1, d2, d3, valid)
}

// Detector helpers (IoU and a simple mAP/AP calculation at IoU=0.5)
fun iou(boxA: BoundingBox, boxB: BoundingBox): Float {
    val x1 = maxOf(boxA.x1, boxB.x1)
    val y1 = maxOf(boxA.y1, boxB.y1)
    val x2 = minOf(boxA.x2, boxB.x2)
    val y2 = minOf(boxA.y2, boxB.y2)
    val interW = maxOf(0f, x2 - x1)
    val interH = maxOf(0f, y2 - y1)
    val inter = interW * interH
    val areaA = (boxA.x2 - boxA.x1) * (boxA.y2 - boxA.y1)
    val areaB = (boxB.x2 - boxB.x1) * (boxB.y2 - boxB.y1)
    val union = areaA + areaB - inter
    return if (union <= 0f) 0f else inter / union
}

// Compute AP for a single class at a single IoU threshold (0.5 default)
fun averagePrecisionForClass(
    preds: List<BoundingBox>,
    gts: List<BoundingBox>,
    iouThreshold: Float = 0.5f,
    classNamePrefix: String? = null
): Float {
    if (gts.isEmpty()) return 0f
    // filter preds by class prefix if provided (you use labels like "person-left")
    val filteredPreds = if (classNamePrefix == null) preds else preds.filter { it.clsName.startsWith(classNamePrefix) }
    val sorted = filteredPreds.sortedByDescending { it.cnf }
    val detected = BooleanArray(gts.size) { false }

    val precisions = mutableListOf<Float>()
    val recalls = mutableListOf<Float>()

    var tp = 0
    var fp = 0
    for ((i, p) in sorted.withIndex()) {
        var matched = -1
        for ((j, gt) in gts.withIndex()) {
            if (detected[j]) continue
            if (gt.cls != p.cls) continue
            val score = iou(p, gt)
            if (score >= iouThreshold) {
                matched = j
                break
            }
        }
        if (matched >= 0) {
            tp++; detected[matched] = true
        } else {
            fp++
        }
        val prec = tp.toFloat() / (tp + fp).toFloat()
        val rec = tp.toFloat() / gts.size.toFloat()
        precisions.add(prec)
        recalls.add(rec)
    }

    // integrate precision-recall curve (simple numeric integration)
    var ap = 0.0f
    var prevRec = 0.0f
    for (k in precisions.indices) {
        val r = recalls[k]
        val p = precisions[k]
        ap += p * (r - prevRec)
        prevRec = r
    }
    return ap
}

// Compute simple mAP across classes (given list of predictions and ground truths for same image set)
fun computeMAP(
    predsByImage: List<List<BoundingBox>>,
    gtsByImage: List<List<BoundingBox>>,
    iouThreshold: Float = 0.5f
): Float {
    // collect per-class GT and preds across dataset
    val classes = mutableSetOf<Int>()
    for (g in gtsByImage) for (b in g) classes.add(b.cls)
    if (classes.isEmpty()) return 0f
    var sumAP = 0f
    var cnt = 0
    for (cls in classes) {
        val allPreds = mutableListOf<BoundingBox>()
        val allGts = mutableListOf<BoundingBox>()
        for (i in predsByImage.indices) {
            allPreds.addAll(predsByImage[i].filter { it.cls == cls })
            allGts.addAll(gtsByImage[i].filter { it.cls == cls })
        }
        val ap = averagePrecisionForClass(allPreds, allGts, iouThreshold)
        sumAP += ap
        cnt++
    }
    return if (cnt == 0) 0f else sumAP / cnt
}

// Simple aggregated precision/recall/F1 and mean IoU at IoU threshold across dataset
fun computeDetectorSummary(
    predsByImage: List<List<BoundingBox>>,
    gtsByImage: List<List<BoundingBox>>,
    iouThreshold: Float = 0.5f
): DetectorMetrics {
    var totalTP = 0
    var totalFP = 0
    var totalFN = 0
    var iouSum = 0.0
    var matchedCount = 0

    for (i in predsByImage.indices) {
        val preds = predsByImage[i].sortedByDescending { it.cnf }.toMutableList()
        val gts = gtsByImage[i].toMutableList()
        val matchedGts = BooleanArray(gts.size) { false }

        for (p in preds) {
            var bestIoU = 0f
            var bestIdx = -1
            for (j in gts.indices) {
                if (matchedGts[j]) continue
                if (gts[j].cls != p.cls) continue
                val score = iou(p, gts[j])
                if (score > bestIoU) {
                    bestIoU = score
                    bestIdx = j
                }
            }
            if (bestIdx >= 0 && bestIoU >= iouThreshold) {
                totalTP++
                matchedGts[bestIdx] = true
                iouSum += bestIoU
                matchedCount++
            } else {
                totalFP++
            }
        }
        // remaining unmatched GTs are false negatives
        val fn = matchedGts.count { !it }
        totalFN += fn
    }

    val precision = if (totalTP + totalFP == 0) 0f else totalTP.toFloat() / (totalTP + totalFP).toFloat()
    val recall = if (totalTP + totalFN == 0) 0f else totalTP.toFloat() / (totalTP + totalFN).toFloat()
    val f1 = if (precision + recall == 0f) 0f else 2f * precision * recall / (precision + recall)
    val meanIoU = if (matchedCount == 0) 0f else (iouSum / matchedCount).toFloat()

    // mAP requires passing whole dataset; simplest fallback: compute per-image mAP and average
    val mAP = computeMAP(predsByImage, gtsByImage, iouThreshold)

    return DetectorMetrics(mAP, precision, recall, f1, meanIoU)
}