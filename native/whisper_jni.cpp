// JNI bridge between Kotlin (WhisperBridge.kt) and whisper.cpp
#include <jni.h>
#include <android/log.h>
#include <atomic>
#include <string>
#include <vector>
#include "whisper.h"

#define TAG "VexoraWhisper"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, TAG, __VA_ARGS__)

static std::atomic<bool> g_cancel{false};

struct ProgressCtx {
    JNIEnv*   env;
    jobject   cb;
    jmethodID mid;
    int       last;
};

static void on_progress(struct whisper_context*, struct whisper_state*, int progress, void* ud) {
    auto* p = static_cast<ProgressCtx*>(ud);
    if (p && p->cb && p->mid && progress != p->last) {
        p->last = progress;
        p->env->CallVoidMethod(p->cb, p->mid, static_cast<jint>(progress));
    }
}

static bool on_abort(void*) { return g_cancel.load(); }

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_haseeb_vexora_WhisperBridge_nativeInit(JNIEnv* env, jclass, jstring modelPath) {
    const char* path = env->GetStringUTFChars(modelPath, nullptr);
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context* ctx = whisper_init_from_file_with_params(path, cp);
    env->ReleaseStringUTFChars(modelPath, path);
    if (!ctx) LOGE("could not load model");
    return reinterpret_cast<jlong>(ctx);
}

JNIEXPORT void JNICALL
Java_com_haseeb_vexora_WhisperBridge_nativeFree(JNIEnv*, jclass, jlong ptr) {
    if (ptr != 0) whisper_free(reinterpret_cast<whisper_context*>(ptr));
}

JNIEXPORT void JNICALL
Java_com_haseeb_vexora_WhisperBridge_nativeCancel(JNIEnv*, jclass) {
    g_cancel.store(true);
}

/**
 * Returns UTF-8 bytes of lines "startMs \t endMs \t text \n", one line per WORD
 * (max_len = 1 + split_on_word). Bytes (not a jstring) because word pieces of
 * Urdu/Arabic text can end in the middle of a UTF-8 character, which NewStringUTF
 * would reject. Kotlin decodes them safely.
 * Returns null when cancelled or on failure.
 */
JNIEXPORT jbyteArray JNICALL
Java_com_haseeb_vexora_WhisperBridge_nativeTranscribe(
        JNIEnv* env, jclass, jlong ptr, jfloatArray samples, jstring language,
        jboolean translate, jint threads, jobject progressCb) {

    auto* ctx = reinterpret_cast<whisper_context*>(ptr);
    if (!ctx) return nullptr;
    g_cancel.store(false);

    const jsize n = env->GetArrayLength(samples);
    jfloat* data = env->GetFloatArrayElements(samples, nullptr);
    const char* lang = env->GetStringUTFChars(language, nullptr);
    std::string langStr(lang);
    env->ReleaseStringUTFChars(language, lang);

    whisper_full_params wp = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    wp.print_realtime   = false;
    wp.print_progress   = false;
    wp.print_timestamps = false;
    wp.print_special    = false;
    wp.translate        = translate == JNI_TRUE;
    wp.language         = langStr.c_str();      // "auto" = detect
    wp.n_threads        = threads;
    wp.no_context       = true;
    wp.single_segment   = false;
    // word-level timestamps: every segment becomes one word
    wp.token_timestamps = true;
    wp.max_len          = 1;
    wp.split_on_word    = true;

    ProgressCtx pc{env, progressCb, nullptr, -1};
    if (progressCb) {
        jclass cls = env->GetObjectClass(progressCb);
        pc.mid = env->GetMethodID(cls, "onProgress", "(I)V");
    }
    wp.progress_callback           = on_progress;
    wp.progress_callback_user_data = &pc;
    wp.abort_callback              = on_abort;
    wp.abort_callback_user_data    = nullptr;

    LOGI("transcribing %d samples, lang=%s, threads=%d", (int) n, langStr.c_str(), (int) threads);
    const int rc = whisper_full(ctx, wp, data, n);
    env->ReleaseFloatArrayElements(samples, data, JNI_ABORT);

    if (rc != 0 || g_cancel.load()) {
        LOGI("transcription stopped, rc=%d cancelled=%d", rc, (int) g_cancel.load());
        return nullptr;
    }

    std::string out;
    const int segs = whisper_full_n_segments(ctx);
    for (int i = 0; i < segs; i++) {
        const int64_t t0 = whisper_full_get_segment_t0(ctx, i) * 10;   // 10 ms units → ms
        const int64_t t1 = whisper_full_get_segment_t1(ctx, i) * 10;
        std::string text = whisper_full_get_segment_text(ctx, i);
        for (auto& ch : text) if (ch == '\t' || ch == '\n' || ch == '\r') ch = ' ';
        out += std::to_string(t0) + "\t" + std::to_string(t1) + "\t" + text + "\n";
    }

    jbyteArray arr = env->NewByteArray(static_cast<jsize>(out.size()));
    env->SetByteArrayRegion(arr, 0, static_cast<jsize>(out.size()),
                            reinterpret_cast<const jbyte*>(out.data()));
    return arr;
}

} // extern "C"
