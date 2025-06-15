package org.voice.changer.engine

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder

private fun product(dims: IntArray): Int = dims.fold(1) { a, b -> a * b }
private fun LongArray.toDims(): LongArray = this

/**
 * An ORT session whose recurrent state lives in Kotlin arrays.
 *
 * Each graph declares its conv/attention history as extra inputs and mirrors
 * them as `*_next` outputs, so a chunk's result depends only on the previous
 * chunk. Keeping the state outside ORT avoids IO-binding complexity and lets
 * one session serve both file conversion and live microphone use.
 */
class StatefulSession(
    private val env: OrtEnvironment,
    private val session: OrtSession,
    private val states: List<StateSpec>,
    val inputs: List<GraphBuilder.IoSpec>,
    val outputs: List<GraphBuilder.IoSpec>,
) {
    private val state = HashMap<String, FloatArray>()

    init {
        for (s in states) state[s.input] = FloatArray(product(s.dims)) { s.init }
    }

    fun reset() {
        for (s in states) state[s.input]!!.fill(s.init)
    }

    private class Slot(val buffer: FloatBuffer, val tensor: OnnxTensor)
    private val slots = HashMap<String, Slot>()
    private val feedMap = HashMap<String, OnnxTensor>()
    private val pinned = HashMap<String, OnnxTensor>()
    private val out = HashMap<String, FloatArray>()

    private fun slot(spec: GraphBuilder.IoSpec): Slot {
        val buffer = ByteBuffer.allocateDirect(product(spec.dims) * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer()
        return Slot(buffer, OnnxTensor.createTensor(env, buffer, spec.dims.map { it.toLong() }.toLongArray()))
    }

    fun run(feeds: Map<String, FloatArray>): Map<String, FloatArray> {
        for (spec in inputs) {
            val arr = feeds[spec.name] ?: state[spec.name] ?: error("missing input ${spec.name}")
            val s = slots.getOrPut(spec.name) { slot(spec) }
            require(arr.size == s.buffer.capacity())
            s.buffer.clear()
            s.buffer.put(arr)
            s.buffer.rewind()
            feedMap[spec.name] = s.tensor
        }
        // Fixed-shape outputs are written directly into reusable native buffers.
        for (spec in outputs) {
            val s = slots.getOrPut("out:" + spec.name) { slot(spec) }
            pinned[spec.name] = s.tensor
        }
        session.run(feedMap, pinned).use {
            for (spec in outputs) {
                val s = slots.getValue("out:" + spec.name)
                val arr = out.getOrPut(spec.name) { FloatArray(product(spec.dims)) }
                s.buffer.rewind()
                s.buffer.get(arr)
            }
        }
        for (s in states) {
            val next = out[s.output] ?: continue
            System.arraycopy(next, 0, state[s.input]!!, 0, next.size)
        }
        return out
    }

    fun close() {
        slots.values.forEach { it.tensor.close() }
        slots.clear()
        feedMap.clear()
        pinned.clear()
        out.clear()
        session.close()
    }
}
