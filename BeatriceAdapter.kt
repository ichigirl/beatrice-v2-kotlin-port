package org.voice.changer.engine
import android.content.Context
import android.content.SharedPreferences
import org.voice.changer.hook.StreamResampler
import org.voice.changer.audio.RnNoise
import java.io.File
class BeatriceAdapter(context: Context, private val settings: SharedPreferences, rate: Int) : AutoCloseable {
    companion object { init { System.loadLibrary("voracle_beatrice") } }
    private external fun create(path: String, formant: Int, vq: Int): Long
    private external fun destroy(p: Long)
    private external fun convert(p: Long, input: FloatArray, output: FloatArray, pitch: Int): Int
    private val input = StreamResampler(48000,16000)
    private var output = StreamResampler(24000,rate)
    private val pre = RnNoise(16000)
    private val post = RnNoise(24000)
    private val frame = FloatArray(160)
    private val converted = FloatArray(240)
    private var filled = 0
    private var handle = 0L
    private var calls=0
    private val times=LongArray(4)
    init {
        val dir = File(context.filesDir,"fortune25k")
        dir.mkdirs()
        for (name in context.assets.list("fortune25k").orEmpty()) {
            val file = File(dir,name)
            if (!file.exists()) context.assets.open("fortune25k/$name").use { src ->
                val tmp = File(dir,"$name.tmp")
                tmp.outputStream().use { src.copyTo(it) }
                check(tmp.renameTo(file))
            }
        }
        val formant = (4 + kotlin.math.round(settings.getInt("beatriceFormant",0)/5.0).toInt()).coerceIn(0,8)
        handle = create(dir.absolutePath,formant,settings.getInt("beatriceVq",0).coerceIn(0,8))
        check(handle != 0L) { "Native Beatrice model load failed" }
    }
    fun setRate(rate: Int) { output = StreamResampler(24000,rate) }
    fun push(pcm: FloatArray): FloatArray {
        var t=System.nanoTime()
        val samples = input.process(pcm)
        times[0]+=System.nanoTime()-t
        val result = FloatArray(((filled+samples.size)/160)*240)
        var at = 0
        val pitch = settings.getInt("beatricePitch",7).coerceIn(-12,12)
        val preEnabled = settings.getBoolean("beatricePre",false)
        val postEnabled = settings.getBoolean("beatricePost",true)
        for (v in samples) {
            frame[filled++] = v
            if (filled == 160) {
                t=System.nanoTime()
                pre.process(frame,preEnabled)
                times[2]+=System.nanoTime()-t
                t=System.nanoTime()
                check(convert(handle,frame,converted,pitch)==0) { "Native Beatrice inference failed" }
                times[1]+=System.nanoTime()-t
                t=System.nanoTime()
                post.process(converted,postEnabled)
                times[2]+=System.nanoTime()-t
                converted.copyInto(result,at)
                at += 240
                filled = 0
            }
        }
        t=System.nanoTime()
        val out=output.process(result)
        times[3]+=System.nanoTime()-t
        if(++calls%50==0) { android.util.Log.i("Voracle", "Native profile ms/s input=${times[0]/1000000} model=${times[1]/1000000} noise=${times[2]/1000000} output=${times[3]/1000000}"); times.fill(0) }
        return out
    }
    override fun close() { if(handle!=0L) { destroy(handle); handle=0 }; pre.close(); post.close() }
}
