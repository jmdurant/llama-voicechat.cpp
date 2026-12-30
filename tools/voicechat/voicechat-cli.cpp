// NemotronLabs VoiceChat: speech in, speech and text out.
//
// VoiceChat is a duplex speech-to-speech model, not a captioner. Its LLM runs at
// a fixed 12.5 Hz and consumes one embedding per 80 ms frame:
//
//     input[t] = embed_tokens(text_out[t-1]) + perception(audio)[t]
//                + 2.0 * embed_tokens(function_out[t-1])
//
// so the audio embeddings are ADDED to the token embeddings, not appended as
// extra positions. That is why llama-mtmd-cli cannot drive this model, and why
// this tool exists.
//
// The text channel is mostly the pad token; a real word only appears on the
// frames where the model decides to speak.
//
// There is only one timeline. A conversation is not a list of prompts to replay,
// it is that timeline continuing: the state after the model's answer is the state
// the next question starts from, so chat history costs nothing and is not
// reconstructed anywhere. --serve keeps the process alive and turns that timeline
// into a session; the one-shot mode below is the same session run once.
//
// Usage:
//   llama-voicechat -m stt-llm.gguf --mmproj perception.gguf --audio in.wav
//   llama-voicechat -m stt-llm.gguf --mmproj perception.gguf --serve

#include "arg.h"
#include "common.h"
#include "log.h"
#include "sampling.h"
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "voicechat-tts.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

using json = nlohmann::ordered_json;

// Reads single rows out of a tensor that is still on disk.
//
// llama.cpp keeps no public handle on token_embd.weight, and this model needs
// exactly one row of it per frame, so the row is read and dequantized on demand.
// One Q4_0 row of 4480 is 2520 bytes.
struct embd_row_reader {
    FILE *      f      = nullptr;
    size_t      base   = 0;      // file offset of row 0
    size_t      row_sz = 0;      // bytes per row
    int64_t     n_embd = 0;
    int64_t     n_vocab = 0;
    ggml_type   type   = GGML_TYPE_F32;
    std::vector<uint8_t> buf;

    bool open(const std::string & fname, const char * tensor_name) {
        gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
        gguf_context * gctx = gguf_init_from_file(fname.c_str(), gp);
        if (!gctx) {
            LOG_ERR("%s: cannot read %s as gguf\n", __func__, fname.c_str());
            return false;
        }

        const int64_t id = gguf_find_tensor(gctx, tensor_name);
        if (id < 0) {
            LOG_ERR("%s: %s has no tensor %s\n", __func__, fname.c_str(), tensor_name);
            gguf_free(gctx);
            return false;
        }

        const int64_t * ne = gguf_get_tensor_ne(gctx, id);
        type    = gguf_get_tensor_type(gctx, id);
        n_embd  = ne[0];
        n_vocab = ne[1];
        row_sz  = gguf_get_tensor_size(gctx, id) / n_vocab;
        base    = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, id);
        gguf_free(gctx);

        if (!ggml_get_type_traits(type)->to_float) {
            LOG_ERR("%s: %s is %s, which cannot be dequantized\n",
                    __func__, tensor_name, ggml_type_name(type));
            return false;
        }

        f = fopen(fname.c_str(), "rb");
        if (!f) {
            LOG_ERR("%s: cannot open %s\n", __func__, fname.c_str());
            return false;
        }
        buf.resize(row_sz);
        return true;
    }

    static constexpr size_t CACHE_SIZE = 8;
    struct cache_entry {
        llama_token id = -1;
        std::vector<float> vals;
    };
    cache_entry cache[CACHE_SIZE];
    size_t cache_next = 0;

    // appends n_embd floats for token `id` into out
    bool row(llama_token id, float * out) {
        if (id < 0 || id >= n_vocab) {
            return false;
        }
        for (size_t i = 0; i < CACHE_SIZE; ++i) {
            if (cache[i].id == id) {
                memcpy(out, cache[i].vals.data(), (size_t) n_embd * sizeof(float));
                return true;
            }
        }
        if (fseek(f, (long long) (base + (size_t) id * row_sz), SEEK_SET) != 0) {
            return false;
        }
        if (fread(buf.data(), 1, row_sz, f) != row_sz) {
            return false;
        }
        ggml_get_type_traits(type)->to_float(buf.data(), out, n_embd);
        auto & slot = cache[cache_next++ % CACHE_SIZE];
        slot.id = id;
        slot.vals.assign(out, out + n_embd);
        return true;
    }

    ~embd_row_reader() {
        if (f) {
            fclose(f);
        }
    }
};

// The duplex model's second output projection, from the side gguf the stage 1
// converter writes next to the model. Its channel carries the turn-taking /
// tool-call tokens (sotc/eotc/eotr) and pad everywhere else, and the sampled
// token is embedded into the next frame's input sum. Feeding that channel back
// is what keeps the LLM in distribution on long inputs.
struct function_head {
    gguf_context * gctx  = nullptr;
    ggml_context * ctx_w = nullptr;   // tensor data
    ggml_context * ctx_g = nullptr;   // io tensors + graph
    ggml_cgraph  * gf    = nullptr;
    ggml_tensor  * inp   = nullptr;
    ggml_tensor  * out   = nullptr;
    ggml_cplan     plan  = {};
    std::vector<uint8_t> work;

    float w_text = 1.0f, w_audio = 1.0f, w_func = 1.0f;
    llama_token tok_sotc = -1, tok_eotc = -1, tok_eotr = -1;
    int64_t n_vocab = 0;

    static float kv_f32(gguf_context * g, const char * k, float def) {
        const int64_t i = gguf_find_key(g, k);
        return i < 0 ? def : gguf_get_val_f32(g, i);
    }
    static llama_token kv_tok(gguf_context * g, const char * k) {
        const int64_t i = gguf_find_key(g, k);
        return i < 0 ? -1 : (llama_token) gguf_get_val_u32(g, i);
    }

    bool open(const std::string & fname, int64_t n_embd, int n_threads) {
        FILE * probe = fopen(fname.c_str(), "rb");
        if (!probe) {
            return false;
        }
        fclose(probe);

        gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &ctx_w };
        gctx = gguf_init_from_file(fname.c_str(), gp);
        if (!gctx) {
            LOG_ERR("%s: cannot read %s as gguf\n", __func__, fname.c_str());
            return false;
        }

        ggml_tensor * W = ggml_get_tensor(ctx_w, "function_head.weight");
        if (!W || W->ne[0] != n_embd) {
            LOG_ERR("%s: %s has no function_head.weight of width %" PRId64 "\n",
                    __func__, fname.c_str(), n_embd);
            return false;
        }
        n_vocab = W->ne[1];

        w_text   = kv_f32(gctx, "voicechat.fusion.text_weight",     1.0f);
        w_audio  = kv_f32(gctx, "voicechat.fusion.audio_weight",    1.0f);
        w_func   = kv_f32(gctx, "voicechat.fusion.function_weight", 1.0f);
        tok_sotc = kv_tok(gctx, "voicechat.function.sotc_token_id");
        tok_eotc = kv_tok(gctx, "voicechat.function.eotc_token_id");
        tok_eotr = kv_tok(gctx, "voicechat.function.eotr_token_id");

        ggml_init_params ip = {
            /*.mem_size   =*/ (size_t) (n_embd + n_vocab) * sizeof(float) +
                              8 * ggml_tensor_overhead() + ggml_graph_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ false,
        };
        ctx_g = ggml_init(ip);
        inp = ggml_new_tensor_1d(ctx_g, GGML_TYPE_F32, n_embd);
        out = ggml_mul_mat(ctx_g, W, inp);
        gf  = ggml_new_graph(ctx_g);
        ggml_build_forward_expand(gf, out);

        plan = ggml_graph_plan(gf, n_threads, nullptr);
        if (plan.work_size > 0) {
            work.resize(plan.work_size);
            plan.work_data = work.data();
        }
        return true;
    }

    // greedy, as in the reference: the function channel is never temperature-sampled
    llama_token sample(const float * h) {
        memcpy(inp->data, h, ggml_nbytes(inp));
        ggml_graph_compute(gf, &plan);
        const float * logits = (const float *) out->data;
        int64_t best = 0;
        for (int64_t i = 1; i < n_vocab; ++i) {
            if (logits[i] > logits[best]) {
                best = i;
            }
        }
        return (llama_token) best;
    }

    ~function_head() {
        if (ctx_g) { ggml_free(ctx_g); }
        if (ctx_w) { ggml_free(ctx_w); }
        if (gctx)  { gguf_free(gctx); }
    }
};

// true if the last period*repeats sampled tokens are `repeats` back-to-back
// copies of a period-token cluster. A degenerate loop (the model repeating a
// short phrase forever) never produces sustained pad, so the quiet check
// alone cannot catch it.
static bool tail_is_repeating(const std::vector<llama_token> & hist, int period, int repeats) {
    const size_t n = (size_t) period * repeats;
    if (hist.size() < n) {
        return false;
    }
    for (size_t i = hist.size() - n; i + period < hist.size(); ++i) {
        if (hist[i] != hist[i + period]) {
            return false;
        }
    }
    return true;
}

// True when every token of the last `period` is a digit (spoken or numeric) or a
// separator, with at least one digit. Phone numbers and codes repeat digits.
static bool tail_is_digits(llama_context * lctx, const std::vector<llama_token> & hist, int period) {
    static const char * words[] = { "zero", "oh", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine" };
    bool any_digit = false;
    for (size_t i = hist.size() - period; i < hist.size(); ++i) {
        std::string s;
        for (char c : common_token_to_piece(lctx, hist[i])) {
            if (c != ' ' && c != ',' && c != '-' && c != '.') {
                s += (char) tolower((unsigned char) c);
            }
        }
        if (s.empty()) {
            continue;
        }
        bool digit = std::all_of(s.begin(), s.end(), [](char c) { return c >= '0' && c <= '9'; });
        for (const char * w : words) {
            digit = digit || s == w;
        }
        if (!digit) {
            return false;
        }
        any_digit = true;
    }
    return any_digit;
}

static bool read_file(const char * path, std::string & out) {
    FILE * f = fopen(path, "rb");
    if (!f) {
        LOG_ERR("cannot open %s\n", path);
        return false;
    }
    char buf[4096];
    size_t n;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
        out.append(buf, n);
    }
    fclose(f);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r')) {
        out.pop_back();
    }
    return true;
}

// ------------------------------------------------------------------- events
//
// One sink for everything the loop produces. In one-shot mode the text channel
// goes to stdout raw and the rest through the logger, as it always did; in
// --serve every event becomes one JSON line on stdout. Nothing else may touch
// stdout there, which the logger already respects: LOG() writes stdout, every
// LOG_INF/WRN/ERR writes stderr, and serve mode never calls LOG().

struct vc_events {
    bool as_json = false;

    void emit(const json & j) const {
        if (!as_json) {
            return;
        }
        // a token piece can end mid utf-8 character; replace it, do not throw
        const std::string s = j.dump(-1, ' ', false, json::error_handler_t::replace);
        fwrite(s.data(), 1, s.size(), stdout);
        fputc('\n', stdout);
        fflush(stdout);
    }

    void text_delta(const std::string & piece) const {
        if (as_json) {
            emit(json{{"kind", "assistant_text_delta"}, {"delta", piece}});
        } else {
            LOG("%s", piece.c_str());
            fflush(stdout);
        }
    }

    void func_delta(const std::string & piece) const {
        emit(json{{"kind", "function_delta"}, {"delta", piece}});
    }

    void progress(int t, const char * phase, int left) const {
        emit(json{{"kind", "progress"}, {"t", t}, {"phase", phase}, {"left", left}});
    }

    void error(const std::string & msg) const {
        if (as_json) {
            emit(json{{"kind", "error"}, {"message", msg}});
        } else {
            LOG_ERR("%s\n", msg.c_str());
        }
    }
};

// ------------------------------------------------------------------ session
//
// The duplex timeline plus everything that hangs off it. Constructed once; a
// turn is audio pushed onto the end of it, so turn N sees turns 1..N-1 in the
// state, not in a prompt.

struct vc_tts_pacing {
    std::deque<llama_token> queue;
    int quiet = 0;
    int released = 0;
    int voiced = 0;
    int wait = 0;
    int first_token = -1;
};

struct vc_checkpoint {
    int t = -1;
    llama_token prev = 0;
    llama_token fprev = 0;
    std::vector<uint8_t> llm_state;
    common_sampler_ptr sampler;
    voicechat_tts_state tts_state;
    vc_tts_pacing tts_pacing;
};

struct vc_tool_reply {
    std::string text;
    // -1 = infer from text, 0 = explicit ok, 1 = explicit error
    int is_error = -1;
    bool stop_tools = false;
};

struct vc_session {
    common_init_result_ptr llama_init;
    mtmd::context_ptr      ctx_mtmd;
    embd_row_reader        embd;
    function_head          fhead;
    common_sampler *       smpl = nullptr;
    voicechat_tts *        tts  = nullptr;
    llama_batch            batch{};
    bool                   batch_alive = false;

    llama_model *       model = nullptr;
    llama_context *     lctx  = nullptr;
    const llama_vocab * vocab = nullptr;
    int  n_embd    = 0;
    bool has_fhead = false;

    llama_token tok_pad = 0;
    llama_token tok_bos = 0;
    llama_token tok_eos = 0;

    // how the tts is (re)built on reset
    std::string model_path;
    std::string fhead_path;
    std::string tts_path;
    std::string tts_device;                  // ggml backend name, empty = auto
    std::string system_cache_dir;            // optional disk cache for system prompt state
    int         tts_threads   = 4;
    uint32_t    tts_seed      = 42;

    // knobs
    int   n_extra_max    = 625;   // ~50 s of decoding past the audio, worst case
    int   n_quiet_frames = 10;    // ~0.8 s of consecutive pad ends the extension
    int   n_drain_max    = 375;   // ~30 s of tts drain, worst case
    int   n_drain_quiet  = 15;    // consecutive silent frames that end the turn
    int   n_drain_min    = 25;    // ~2 s before the quiet check is believed at all
    int   n_eos_settle   = 8;     // silent frames before an eos may reach the tts
    float silence_cos    = 0.99f;
    int   n_frames_max   = 2250;  // hard cap on the timeline; sizes the tts cache
    int   tts_frames_cap = 0;     // optional explicit tts kv cache frame cap
    int   tts_cap        = 0;     // frames the tts kv cache can hold, set by init_tts
    int   cache_type_k   = GGML_TYPE_F16;
    int   cache_type_v   = GGML_TYPE_F16;

    // A degenerate model does not only stutter single words: with a persona
    // prompt it will happily loop a whole paragraph. Three copies is the bar for
    // a short cluster, where a repeat can still be real speech; past a phrase's
    // worth of tokens, two back-to-back copies are already a loop.
    int n_rep_period_max = 48;
    static int n_rep_repeats(int period) { return period <= 8 ? 3 : 2; }
    // a digit-only cluster is a loop only past this many tokens, longer than any phone number
    int n_rep_digits = 12;
    double max_audio_seconds = 60.0;

    // running state: this is the conversation
    int         t        = 0;   // next frame position on the timeline
    llama_token prev     = 0;   // text channel token of frame t-1
    llama_token fprev    = 0;   // function channel token of frame t-1
    int         n_turns  = 0;
    uint64_t    n_tool_calls = 0;
    bool        sys_done = false;
    vc_checkpoint sys_cp;

    // last frame's output, set by step()
    llama_token last_text = 0;
    llama_token last_func = 0;

    vc_tts_pacing tts_pacing;
    int   n_eos_hold_max = 375;  // frames eos may sit queued before it goes out
    // VC_PACE_DUMP=1: one line per speech frame, see tts_feed()
    bool  pace_dump      = getenv("VC_PACE_DUMP") != nullptr;

    std::vector<float> frow, srow, aud;

    // VC_DUMP=1: one diagnostic line per frame, see step()
    bool dump = getenv("VC_DUMP") != nullptr;

    // VC_NO_BARGE=1: the agent may not open a turn while the user's audio
    // is still playing; set per frame by run_turn
    bool no_barge  = getenv("VC_NO_BARGE") != nullptr;
    bool hold_bos  = false;
    // VC_QUIET=N: override n_quiet_frames, the pad streak that ends a turn
    int  quiet_env = getenv("VC_QUIET") ? atoi(getenv("VC_QUIET")) : 0;
    // VC_FORCE_BOS=1: with the barge-in guard on, open the agent's turn on the
    // first frame past the audio, the reference's force_bos_positions
    bool force_bos = getenv("VC_FORCE_BOS") != nullptr;
    bool want_bos  = false;
    // VC_TTS_SKIP_LISTEN=1: do not step the tts on silent frames while the user
    // talks, so listening time does not use up the speech cache
    bool skip_listen = getenv("VC_TTS_SKIP_LISTEN") != nullptr;
    bool listening   = false;
    // A realtime caller must not sit in silence while the model retries bad
    // tool arguments forever. After this many consecutive error responses,
    // ignore further function-channel calls for the rest of the turn so the
    // text/speech channel can ask the caller for the missing information.
    int n_tool_errors_max = getenv("VC_MAX_TOOL_ERRORS")
        ? std::max(1, atoi(getenv("VC_MAX_TOOL_ERRORS"))) : 2;
    // Duplex inference may emit a call before the caller's final audio frames.
    // When those frames resume after EOTR they can spuriously trigger another
    // call. One round can already contain parallel calls, so direct-tool voice
    // sessions default to one completed round per caller turn. Brokered setups
    // may raise this (for example, catalog search followed by execution).
    int n_tool_rounds_max = getenv("VC_MAX_TOOL_ROUNDS")
        ? std::max(1, atoi(getenv("VC_MAX_TOOL_ROUNDS"))) : 1;

    vc_events ev;

    // state before the running turn, for cancel and failure rollback
    vc_checkpoint turn_cp;
    bool          has_turn_cp = false;

    // Asked for a tool result the moment the function channel closes a call. The
    // string is spliced into the function channel as-is (wrapped in
    // <TOOL_RESPONSE>[...]</TOOL_RESPONSE> if it is bare); empty means "no
    // answer", and the model carries on without one.
    std::function<vc_tool_reply(uint64_t)> on_tool_call;
    std::function<bool(int)> is_cancelled;

    bool init(common_params & params, const std::string & tts_gguf, const std::string & tts_dev);
    bool init_tts();
    void teardown();
    void reset();
    bool save_checkpoint(vc_checkpoint & cp);
    bool restore_checkpoint(const vc_checkpoint & cp);
    bool rollback_turn();
    bool checkpoint_system();
    bool reset_system();
    std::string system_cache_path(const std::string & prompt) const;
    bool load_system_cache(const std::string & path);
    bool save_system_cache(const std::string & path) const;

    bool tts_feed(llama_token tok, vc_tts_pacing & pacing);
    bool step(const float * a, bool conditioning, llama_token force_func, bool feed_tts);
    bool run_system(const std::string & prompt);
    bool run_context(const std::string & text);
    bool run_turn(const std::string & wav_path, const std::string & out_wav, int stream_frames, int initial_stream_frames, json & result);
};

bool vc_session::init(common_params & params, const std::string & tts_gguf, const std::string & tts_dev) {
    llama_init = common_init_from_params(params);
    model = llama_init->model();
    lctx  = llama_init->context();
    if (!model || !lctx) {
        return false;
    }
    vocab   = llama_model_get_vocab(model);
    n_embd  = llama_model_n_embd(model);
    tok_pad = llama_vocab_pad(vocab);
    tok_bos = llama_vocab_bos(vocab);
    tok_eos = llama_vocab_eos(vocab);

    mtmd_context_params mparams = mtmd_context_params_default();
    mparams.use_gpu   = params.mmproj_use_gpu;
    mparams.n_threads = params.cpuparams.n_threads;

    ctx_mtmd.reset(mtmd_init_from_file(params.mmproj.path.c_str(), model, mparams));
    if (!ctx_mtmd) {
        LOG_ERR("failed to load %s\n", params.mmproj.path.c_str());
        return false;
    }
    if (!mtmd_support_audio(ctx_mtmd.get())) {
        LOG_ERR("%s is not an audio projector\n", params.mmproj.path.c_str());
        return false;
    }

    model_path = params.model.path;
    if (!embd.open(params.model.path, "token_embd.weight")) {
        return false;
    }
    if (embd.n_embd != n_embd) {
        LOG_ERR("token_embd.weight is %" PRId64 " wide, the model says %d\n", embd.n_embd, n_embd);
        return false;
    }

    // the stage 1 converter writes the turn-taking head next to the model
    {
        std::string fh_path = params.model.path;
        const std::string suffix = ".gguf";
        if (fh_path.size() > suffix.size() &&
            fh_path.compare(fh_path.size() - suffix.size(), suffix.size(), suffix) == 0) {
            fh_path.resize(fh_path.size() - suffix.size());
        }
        fh_path += "-function-head.gguf";

        has_fhead = fhead.open(fh_path, n_embd, params.cpuparams.n_threads);
        if (has_fhead) {
            fhead_path = fh_path;
            LOG_INF("function head: %s (fusion weights text %.1f audio %.1f function %.1f)\n",
                    fh_path.c_str(), fhead.w_text, fhead.w_audio, fhead.w_func);
            // the head runs on the hidden state, so ask for embeddings too
            llama_set_embeddings(lctx, true);
        } else {
            LOG_WRN("no function head at %s, running without the function channel; "
                    "long inputs may degenerate\n", fh_path.c_str());
        }
    }

    const int n_ctx = (int) llama_n_ctx(lctx);
    if (n_frames_max > n_ctx) {
        LOG_WRN("the session is capped at %d frames but the context is %d; lowering the cap\n",
                n_frames_max, n_ctx);
        n_frames_max = n_ctx;
    }

    smpl = common_sampler_init(model, params.sampling);

    batch = llama_batch_init(1, n_embd, 1);
    batch_alive        = true;
    batch.n_tokens     = 1;
    batch.n_seq_id[0]  = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0]    = true;

    frow.resize(n_embd);
    srow.resize(n_embd);

    tts_path    = tts_gguf;
    tts_device  = tts_dev;
    // no --tts-device: sit on the same card the llm was pinned to, so a box with
    // two GPUs does not silently split the model across both
    if (tts_device.empty() && !params.devices.empty() && params.devices[0]) {
        tts_device = ggml_backend_dev_name(params.devices[0]);
    }
    tts_threads  = params.cpuparams.n_threads;
    tts_seed     = params.sampling.seed == LLAMA_DEFAULT_SEED ? 42 : (uint32_t) params.sampling.seed;
    cache_type_k = (int) params.cache_type_k;
    cache_type_v = (int) params.cache_type_v;
    if (!tts_path.empty() && !init_tts()) {
        return false;
    }

    prev  = tok_bos;   // the text channel starts from bos
    fprev = tok_pad;   // the function channel starts from pad
    return true;
}

bool vc_session::init_tts() {
    tts_cap = tts_frames_cap > 0 ? tts_frames_cap : n_frames_max + 2 * n_drain_max;
    tts = voicechat_tts_init(tts_path.c_str(), tts_device.c_str(), tts_threads, tts_cap, tts_seed);
    return tts != nullptr;
}

void vc_session::teardown() {
    if (tts) {
        voicechat_tts_free(tts);
        tts = nullptr;
    }
    if (smpl) {
        common_sampler_free(smpl);
        smpl = nullptr;
    }
    if (batch_alive) {
        llama_batch_free(batch);
        batch_alive = false;
    }
}

// Drop the conversation. The tts keeps no reusable prefix - its cache is the
// speech history and its warmup is the speaker prompt - so it is rebuilt.
void vc_session::reset() {
    llama_memory_clear(llama_get_memory(lctx), true);
    common_sampler_reset(smpl);
    t        = 0;
    prev     = tok_bos;
    fprev    = tok_pad;
    n_turns  = 0;
    sys_done = false;
    sys_cp   = {};
    tts_pacing = {};
    if (tts) {
        voicechat_tts_free(tts);
        tts = nullptr;
        init_tts();
    }
}

bool vc_session::save_checkpoint(vc_checkpoint & cp) {
    const size_t size = llama_state_seq_get_size(lctx, 0);
    if (size == 0) {
        return false;
    }
    cp.llm_state.resize(size);
    if (llama_state_seq_get_data(lctx, cp.llm_state.data(), cp.llm_state.size(), 0) != size) {
        cp.llm_state.clear();
        return false;
    }
    cp.t          = t;
    cp.prev       = prev;
    cp.fprev      = fprev;
    cp.tts_pacing = tts_pacing;
    if (tts) {
        cp.tts_state = voicechat_tts_get_state(tts);
    }
    return true;
}

bool vc_session::restore_checkpoint(const vc_checkpoint & cp) {
    if (cp.t < 0 || cp.llm_state.empty()) {
        return false;
    }
    if (tts && !voicechat_tts_restore_state(tts, cp.tts_state)) {
        return false;
    }
    llama_memory_clear(llama_get_memory(lctx), true);
    if (llama_state_seq_set_data(lctx, cp.llm_state.data(), cp.llm_state.size(), 0) != cp.llm_state.size()) {
        return false;
    }
    if (cp.sampler) {
        common_sampler_copy(cp.sampler.get(), smpl);
    } else {
        common_sampler_reset(smpl);
    }
    t          = cp.t;
    prev       = cp.prev;
    fprev      = cp.fprev;
    last_text  = tok_pad;
    last_func  = tok_pad;
    tts_pacing = cp.tts_pacing;
    return true;
}

// Decode can change the model state before either frame counter advances.
bool vc_session::rollback_turn() {
    if (!has_turn_cp) {
        return true;
    }
    has_turn_cp = false;
    listening = hold_bos = want_bos = false;
    return restore_checkpoint(turn_cp);
}

bool vc_session::checkpoint_system() {
    const int64_t t0 = ggml_time_ms();
    if (!save_checkpoint(sys_cp)) {
        return false;
    }
    sys_cp.tts_pacing = {};
    LOG_INF("system checkpoint: %.1f MiB in %" PRId64 " ms\n", sys_cp.llm_state.size() / 1048576.0, ggml_time_ms() - t0);
    return true;
}

bool vc_session::reset_system() {
    if (!sys_done || sys_cp.t < 0) {
        return false;
    }
    const int64_t t0 = ggml_time_ms();
    if (!restore_checkpoint(sys_cp)) {
        return false;
    }
    n_turns = 0;
    LOG_INF("system checkpoint restored in %" PRId64 " ms\n", ggml_time_ms() - t0);
    return true;
}

// The text channel on its way to the speech channel.
//
// The two do not run at the same speed. The llm writes a whole sentence in a
// few frames and closes it with eos; the tts reads that sentence out at
// speaking rate and keeps going on pad alone, so it is still talking long after
// the eos frame went past. eos forces the codec back to silence
// (force_silence_on_eos), so handing it over on the frame the llm produced it
// throws away every word the tts has not spoken yet - which is what ate "How
// can I help you today?" out of a two sentence greeting.
//
// eos is the only token the queue ever holds. Everything else goes straight
// through on the frame it arrives, which is what the reference does: the
// duplex loop hands gen_text[:, t] to the speech decoder one to one, and the
// text channel legitimately runs tens of tokens ahead of the voice. That lead
// is the model's working buffer, not a fault.
//
// Do not throttle the release to the speaking rate. Spacing words out with pad
// frames destroys the speech: a sentence handed over at one token per frame
// comes back verbatim through whisper, and the same sentence metered out at
// one word per three frames comes back as mush that only rhymes with the text
// ("the fascinating history of space exploration" -> "the polygoying two of
// Akinas"). Whatever the tts keys off, it is not text arriving in step with
// the voice, and a throttle that looks like natural pacing is out of
// distribution.
bool vc_session::tts_feed(llama_token tok, vc_tts_pacing & pacing) {
    if (!tts) {
        return true;
    }
    if (tok != tok_pad) {
        pacing.queue.push_back(tok);
    }

    llama_token out = tok_pad;
    if (!pacing.queue.empty()) {
        const llama_token front = pacing.queue.front();
        // eos forces the codec to silence, wiping whatever has not been spoken
        // yet, so it waits for the speech to actually settle. It must not go
        // out on "the voice has caught the text up": the voice reaches that
        // point a beat before it finishes the last word, and releasing there
        // eats the word. n_eos_hold_max is only so a codec that never settles
        // still ends the turn.
        const bool eos_ready = pacing.released == 0 ||
                               (pacing.voiced > 0 && pacing.quiet >= n_eos_settle) ||
                               pacing.wait >= n_eos_hold_max;
        const bool release = front != tok_eos || eos_ready;
        if (release) {
            out = front;
            pacing.queue.pop_front();
            pacing.wait = 0;
            if (out != tok_bos && out != tok_eos) {
                ++pacing.released;
                // the wav trim key: the turn's first audible token, so the
                // leading </s><s> pair released while the user is still
                // talking does not count
                if (pacing.first_token < 0) {
                    pacing.first_token = voicechat_tts_n_frames(tts);
                }
            }
        } else {
            ++pacing.wait;
        }
    }

    if (!voicechat_tts_step(tts, out)) {
        return false;
    }
    const bool quiet = voicechat_tts_silence_cos(tts) >= silence_cos;
    if (pace_dump) {
        LOG_INF("PACE f=%4d q=%3d quiet=%3d voiced=%4d rel=%4d out=%-12s\n",
                voicechat_tts_n_frames(tts), (int) pacing.queue.size(), pacing.quiet, pacing.voiced,
                pacing.released, ("'" + common_token_to_piece(lctx, out, true) + "'").c_str());
    }
    pacing.quiet   = quiet ? pacing.quiet + 1 : 0;
    pacing.voiced += quiet ? 0 : 1;
    return true;
}

// One 80 ms frame.
//
//   a            the audio (or system prompt) embedding to add, or null for the
//                zero embedding, which is what user silence looks like
//   conditioning true over the system prompt: both output channels are held at
//                pad and nothing is sampled, the region conditions the model
//                rather than being an answer to react to
//   force_func   overrides the function head, for splicing a tool response in
//   feed_tts     false inside a tool call, so the speech channel skips the gap
bool vc_session::step(const float * a, bool conditioning, llama_token force_func, bool feed_tts) {
    if (!embd.row(prev, batch.embd)) {
        LOG_ERR("cannot read embedding row for token %d\n", prev);
        return false;
    }
    if (has_fhead) {
        if (!embd.row(fprev, frow.data())) {
            LOG_ERR("cannot read embedding row for function token %d\n", fprev);
            return false;
        }
        for (int i = 0; i < n_embd; ++i) {
            batch.embd[i] = fhead.w_text * batch.embd[i] + fhead.w_func * frow[i] +
                            (a ? fhead.w_audio * a[i] : 0.0f);
        }
    } else if (a) {
        for (int i = 0; i < n_embd; ++i) {
            batch.embd[i] += a[i];
        }
    }
    batch.pos[0] = t;

    if (llama_decode(lctx, batch) != 0) {
        LOG_ERR("llama_decode failed at frame %d\n", t);
        return false;
    }

    last_text = tok_pad;
    if (!conditioning) {
        last_text = common_sampler_sample(smpl, lctx, -1);
        common_sampler_accept(smpl, last_text, true);
    }

    last_func = tok_pad;
    if (has_fhead) {
        if (force_func >= 0) {
            last_func = force_func;
        } else if (!conditioning) {
            last_func = fhead.sample(llama_get_embeddings_ith(lctx, -1));
        }
    }

    if (no_barge && hold_bos && last_text == tok_bos) {
        last_text = tok_pad;
    }
    if (want_bos) {
        last_text = tok_bos;
        want_bos  = false;
    }

    if (dump) {
        double n_in = 0.0, n_aud = 0.0;
        for (int i = 0; i < n_embd; ++i) {
            n_in  += (double) batch.embd[i] * batch.embd[i];
            n_aud += a ? (double) a[i] * a[i] : 0.0;
        }
        const float * lg = llama_get_logits_ith(lctx, -1);
        const int nv = llama_vocab_n_tokens(vocab);
        int b1 = 0;
        for (int i = 1; i < nv; ++i) { if (lg[i] > lg[b1]) b1 = i; }
        float second = -1e30f;
        for (int i = 0; i < nv; ++i) { if (i != b1 && lg[i] > second) second = lg[i]; }
        const float * h = llama_get_embeddings_ith(lctx, -1);
        double n_h = 0.0;
        for (int i = 0; i < n_embd; ++i) { n_h += (double) h[i] * h[i]; }
        LOG_INF("DUMP t=%4d in=%7.2f aud=%7.2f h=%8.2f txt=%6d %-14s top=%7.3f d=%6.3f fn=%6d %s\n",
                t, sqrt(n_in), sqrt(n_aud), sqrt(n_h),
                last_text, ("'" + common_token_to_piece(lctx, last_text, true) + "'").c_str(),
                lg[b1], lg[b1] - second,
                last_func, ("'" + common_token_to_piece(lctx, last_func, true) + "'").c_str());
    }

    // the reference tts loop starts at frame 1; frame 0 is its warmup
    if (tts && feed_tts && t > 0 && voicechat_tts_remaining_frames(tts) > 0) {
        const bool idle = skip_listen && listening && last_text == tok_pad &&
                          tts_pacing.queue.empty() && voicechat_tts_silence_cos(tts) >= silence_cos;
        if (!idle && !tts_feed(last_text, tts_pacing)) {
            ev.error("speech generator failed at frame " + std::to_string(t));
            return false;
        }
    }

    prev  = last_text;
    fprev = last_func;
    ++t;
    return true;
}

static uint64_t fnv1a_mix(uint64_t h, const void * data, size_t n) {
    const uint8_t * p = (const uint8_t *) data;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ull;
    }
    return h;
}

static void hash_str(uint64_t & h1, uint64_t & h2, const std::string & s) {
    const uint64_t len = (uint64_t) s.size();
    h1 = fnv1a_mix(h1, &len, sizeof(len));
    h2 = fnv1a_mix(h2, &len, sizeof(len));
    h1 = fnv1a_mix(h1, s.data(), s.size());
    h2 = fnv1a_mix(h2, s.data(), s.size());
}

static void hash_file_meta(uint64_t & h1, uint64_t & h2, const std::string & path) {
    std::error_code ec;
    const std::filesystem::path p(path);
    hash_str(h1, h2, p.filename().string());
    const uint64_t sz = std::filesystem::file_size(p, ec);
    const auto ft = std::filesystem::last_write_time(p, ec);
    const int64_t mt = ec ? 0 : (int64_t) ft.time_since_epoch().count();
    h1 = fnv1a_mix(h1, &sz, sizeof(sz));
    h2 = fnv1a_mix(h2, &sz, sizeof(sz));
    h1 = fnv1a_mix(h1, &mt, sizeof(mt));
    h2 = fnv1a_mix(h2, &mt, sizeof(mt));
}

static const uint32_t VC_SYS_CACHE_MAGIC = 0x56435331u; // "VCS1"

std::string vc_session::system_cache_path(const std::string & prompt) const {
    uint64_t h1 = 14695981039346656037ull;
    uint64_t h2 = 0x9e3779b97f4a7c15ull;
    hash_str(h1, h2, "vc-syscache-v2");
    hash_file_meta(h1, h2, model_path);
    if (has_fhead) {
        hash_file_meta(h1, h2, fhead_path);
    }
    const int32_t kv_types[2] = { cache_type_k, cache_type_v };
    h1 = fnv1a_mix(h1, kv_types, sizeof(kv_types));
    h2 = fnv1a_mix(h2, kv_types, sizeof(kv_types));
    const uint8_t has_tts = tts != nullptr ? 1 : 0;
    h1 = fnv1a_mix(h1, &has_tts, 1);
    h2 = fnv1a_mix(h2, &has_tts, 1);
    if (tts) {
        hash_file_meta(h1, h2, tts_path);
        h1 = fnv1a_mix(h1, &tts_seed, sizeof(tts_seed));
        h2 = fnv1a_mix(h2, &tts_seed, sizeof(tts_seed));
    }
    hash_str(h1, h2, prompt);
    char name[64];
    snprintf(name, sizeof(name), "sys-%016" PRIx64 "%016" PRIx64 ".vccache", h1, h2);
    return (std::filesystem::path(system_cache_dir) / name).string();
}

bool vc_session::save_system_cache(const std::string & path) const {
    if (sys_cp.t < 0 || sys_cp.llm_state.empty()) {
        return false;
    }
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    // unique per writer: two processes may build the same prompt at once
    const std::string tmp = path + ".tmp-" + std::to_string(std::random_device{}()) + "-" + std::to_string(ggml_time_us());
    FILE * f = fopen(tmp.c_str(), "wb");
    if (!f) {
        LOG_WRN("system cache: cannot write %s\n", tmp.c_str());
        return false;
    }
    const int32_t hdr[5] = {
        (int32_t) VC_SYS_CACHE_MAGIC,
        sys_cp.t,
        sys_cp.prev,
        sys_cp.fprev,
        tts != nullptr ? 1 : 0,
    };
    const uint64_t llm_sz = (uint64_t) sys_cp.llm_state.size();
    bool ok = fwrite(hdr, sizeof(int32_t), 5, f) == 5 &&
              fwrite(&llm_sz, sizeof(uint64_t), 1, f) == 1 &&
              fwrite(sys_cp.llm_state.data(), 1, sys_cp.llm_state.size(), f) == sys_cp.llm_state.size();
    if (ok && tts) {
        ok = voicechat_tts_save_prefix(tts, f);
    }
    ok = fclose(f) == 0 && ok;
    if (!ok) {
        std::filesystem::remove(tmp, ec);
        LOG_WRN("system cache: failed writing %s\n", path.c_str());
        return false;
    }
    std::filesystem::rename(tmp, path, ec);
    if (ec) {
        std::filesystem::remove(tmp, ec);
        LOG_WRN("system cache: failed renaming %s\n", path.c_str());
        return false;
    }
    LOG_INF("system cache: saved %s\n", path.c_str());
    return true;
}

bool vc_session::load_system_cache(const std::string & path) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) {
        return false;
    }
    const int64_t t0 = ggml_time_ms();
    int32_t hdr[5] = {};
    uint64_t llm_sz = 0;
    bool ok = fread(hdr, sizeof(int32_t), 5, f) == 5 &&
              fread(&llm_sz, sizeof(uint64_t), 1, f) == 1 &&
              (uint32_t) hdr[0] == VC_SYS_CACHE_MAGIC &&
              hdr[1] >= 0 && hdr[1] <= n_frames_max &&
              hdr[4] == (tts != nullptr ? 1 : 0) &&
              llm_sz > 0 && llm_sz <= (1ull << 32);
    std::vector<uint8_t> llm_state;
    if (ok) {
        llm_state.resize((size_t) llm_sz);
        ok = fread(llm_state.data(), 1, llm_state.size(), f) == llm_state.size();
    }
    if (ok && tts) {
        ok = voicechat_tts_load_prefix(tts, f);
    }
    fclose(f);
    if (!ok) {
        LOG_WRN("system cache: ignoring invalid cache %s\n", path.c_str());
        return false;
    }
    llama_memory_clear(llama_get_memory(lctx), true);
    if (llama_state_seq_set_data(lctx, llm_state.data(), llm_state.size(), 0) != llm_state.size()) {
        LOG_WRN("system cache: failed restoring llm state from %s\n", path.c_str());
        llama_memory_clear(llama_get_memory(lctx), true);
        if (tts) {
            voicechat_tts_free(tts);
            tts = nullptr;
            init_tts();
        }
        return false;
    }
    common_sampler_reset(smpl);
    t          = hdr[1];
    prev       = hdr[2];
    fprev      = hdr[3];
    last_text  = tok_pad;
    last_func  = tok_pad;
    tts_pacing = {};
    sys_done   = true;
    sys_cp.t          = t;
    sys_cp.prev       = prev;
    sys_cp.fprev      = fprev;
    sys_cp.llm_state  = std::move(llm_state);
    sys_cp.tts_pacing = {};
    if (tts) {
        sys_cp.tts_state = voicechat_tts_get_state(tts);
    }
    LOG_INF("system cache: loaded %s (%d frames, %.1f MiB llm) in %" PRId64 " ms\n",
            path.c_str(), t, sys_cp.llm_state.size() / 1048576.0, ggml_time_ms() - t0);
    return true;
}

// The system prompt does not go in front of the conversation as text - this
// model has no text input channel to put it on. It rides the perception channel
// instead: bos + prompt + eos, one token embedding per frame, ahead of the audio
// frames (duplex_stt_model.py:_init_inference). It is conditioning, so nothing
// is sampled over it and its frames belong to no turn's wav.
bool vc_session::run_system(const std::string & prompt) {
    if (prompt.empty()) {
        sys_done = true;
        return checkpoint_system();
    }
    std::string cache_path;
    if (!system_cache_dir.empty()) {
        cache_path = system_cache_path(prompt);
        if (load_system_cache(cache_path)) {
            return true;
        }
    }
    std::vector<llama_token> toks;
    toks.push_back(tok_bos);
    for (llama_token tok : common_tokenize(lctx, prompt, false, true)) {
        toks.push_back(tok);
    }
    toks.push_back(llama_vocab_eos(vocab));
    if (t + (int) toks.size() >= n_frames_max) {
        LOG_ERR("system prompt: %d tokens do not fit in the %d frame session\n", (int) toks.size(), n_frames_max);
        return false;
    }
    if (t + (int) toks.size() > n_frames_max / 2) {
        LOG_WRN("system prompt: %d tokens use more than half of the %d frame session\n", (int) toks.size(), n_frames_max);
    }

    LOG_INF("system prompt: %d tokens (%.2f s of the timeline)\n",
            (int) toks.size(), toks.size() / 12.5);
    ev.emit(json{{"kind", "system_start"}, {"tokens", (int) toks.size()}, {"t", t}});

    const int64_t t0 = ggml_time_ms();
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!embd.row(toks[i], srow.data())) {
            LOG_ERR("cannot read embedding row for system token %d\n", toks[i]);
            return false;
        }
        // System conditioning emits only pad tokens; keep TTS at its clean warmup state.
        if (!step(srow.data(), /*conditioning =*/ true, -1, /*feed_tts =*/ false)) {
            return false;
        }
        if ((i % 4) == 0) {
            ev.progress(t, "system", (int) (toks.size() - i));
        }
    }
    LOG_INF("system prompt: %" PRId64 " ms\n", ggml_time_ms() - t0);
    sys_done = true;
    if (!checkpoint_system()) {
        return false;
    }
    if (!cache_path.empty()) {
        save_system_cache(cache_path);
    }
    return true;
}

// Extra conditioning after the system prompt, e.g. a recap of the call after
// reset_system. Not checkpointed, so the next reset_system drops it again.
// Special tokens are not parsed: the text may carry caller speech.
bool vc_session::run_context(const std::string & text) {
    std::vector<llama_token> toks;
    toks.push_back(tok_bos);
    for (llama_token tok : common_tokenize(lctx, text, false, false)) {
        toks.push_back(tok);
    }
    toks.push_back(llama_vocab_eos(vocab));
    if (t + (int) toks.size() >= n_frames_max) {
        LOG_ERR("context: %d tokens do not fit in the %d frame session\n", (int) toks.size(), n_frames_max);
        return false;
    }
    const int64_t t0 = ggml_time_ms();
    for (llama_token tok : toks) {
        if (!embd.row(tok, srow.data()) || !step(srow.data(), /*conditioning =*/ true, -1, /*feed_tts =*/ false)) {
            return false;
        }
    }
    LOG_INF("context: %d tokens in %" PRId64 " ms\n", (int) toks.size(), ggml_time_ms() - t0);
    return true;
}

// One turn: the user's audio, then decoding past it until the model falls quiet,
// then draining the speech channel until it settles.
bool vc_session::run_turn(const std::string & wav_path, const std::string & out_wav, int stream_frames, int initial_stream_frames, json & result) {
    sys_done = true;   // no system prompt may be inserted mid-conversation

    // ------------------------------------------------------------- encode
    const int64_t t_enc = ggml_time_ms();

    mtmd::bitmap bmp(mtmd_helper_bitmap_init_from_file(ctx_mtmd.get(), wav_path.c_str(), false).bitmap);
    if (!bmp.ptr) {
        ev.error("cannot load audio: " + wav_path);
        return false;
    }
    if (!mtmd_bitmap_is_audio(bmp.ptr.get())) {
        ev.error(wav_path + " is not audio");
        return false;
    }
    // Use decoded samples, before the encoder adds padding.
    const int sample_rate = mtmd_get_audio_sample_rate(ctx_mtmd.get());
    if (sample_rate <= 0) {
        ev.error("invalid audio sample rate");
        return false;
    }
    if (bmp.nx() / (double) sample_rate > max_audio_seconds) {
        ev.error("turn audio exceeds the " + std::to_string(max_audio_seconds) + " second limit");
        return false;
    }

    mtmd_input_text text;
    text.text          = mtmd_get_marker(ctx_mtmd.get());
    text.text_len      = strlen(text.text);
    text.add_special   = false;
    text.parse_special = true;

    mtmd::bitmaps bitmaps;
    bitmaps.entries.push_back(std::move(bmp));
    auto bitmaps_c_ptr = bitmaps.c_ptr();

    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize(ctx_mtmd.get(), chunks.ptr.get(), &text,
                      bitmaps_c_ptr.data(), bitmaps_c_ptr.size()) != 0) {
        ev.error("mtmd_tokenize failed");
        return false;
    }

    const mtmd_input_chunk * audio_chunk = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.ptr.get()); ++i) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks.ptr.get(), i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            audio_chunk = c;
            break;
        }
    }
    if (!audio_chunk) {
        ev.error("no audio chunk came out of mtmd_tokenize");
        return false;
    }
    // Bound encoder memory as well. Strided convolutions can add two frames.
    const size_t n_audio = mtmd_input_chunk_get_n_tokens(audio_chunk);
    if (n_audio > max_audio_seconds * 12.5 + 2 || n_audio > std::numeric_limits<int>::max()) {
        ev.error("turn audio exceeds the encoder frame limit");
        return false;
    }
    if (mtmd_encode_chunk(ctx_mtmd.get(), audio_chunk) != 0) {
        ev.error("perception encoder failed");
        return false;
    }

    // copied out: the next encode overwrites mtmd's output buffer
    const int n_frames = (int) n_audio;
    aud.resize((size_t) n_frames * n_embd);
    memcpy(aud.data(), mtmd_get_output_embd(ctx_mtmd.get()), aud.size() * sizeof(float));

    LOG_INF("perception: %d frames (%.2f s at 12.5 Hz) in %" PRId64 " ms\n",
            n_frames, n_frames / 12.5, ggml_time_ms() - t_enc);

    ++n_turns;
    ev.emit(json{{"kind", "turn_start"}, {"turn", n_turns},
                 {"frames", n_frames}, {"seconds", n_frames / 12.5},
                 {"t", t}});

    auto cancelled = [&]() {
        return is_cancelled && is_cancelled(n_turns);
    };
    bool was_cancelled = false;

    has_turn_cp = false;
    if (cancelled()) {
        result = json{{"kind", "turn_end"}, {"turn", n_turns}, {"text", ""}, {"t", t}, {"cancelled", true}};
        return true;
    }
    if (is_cancelled) {
        if (!save_checkpoint(turn_cp)) {
            ev.error("could not save turn checkpoint");
            return false;
        }
        turn_cp.sampler.reset(common_sampler_clone(smpl));
        has_turn_cp = true;
    }

    // --------------------------------------------------------- duplex loop
    const int64_t t_gen    = ggml_time_ms();
    const int     tts_first = tts ? voicechat_tts_n_frames(tts) : 0;
    tts_pacing.first_token = -1;
    tts_pacing.quiet       = 0;
    tts_pacing.released    = 0;
    tts_pacing.voiced      = 0;
    tts_pacing.wait        = 0;

    int  ai           = 0;      // audio cursor
    int  n_ext        = 0;      // frames decoded past the audio
    int  n_pad_streak = 0;
    int  n_spoken     = 0;
    bool is_repeating = false;
    int  rep_period   = 0;
    std::vector<llama_token> rep_hist;
    std::string transcript;

    int streamed_until = -1;
    int stream_sequence = 0;
    auto stream_audio = [&](bool final) {
        if (!tts || out_wav.empty() || stream_frames <= 0 || tts_pacing.first_token < 0) {
            return true;
        }
        int first = streamed_until;
        if (first < 0) {
            first = std::max(tts_first, tts_pacing.first_token - 6);
        }
        const int n_have = voicechat_tts_n_frames(tts);
        const int n_ready = n_have - first;
        const int n_required = streamed_until < 0 ? std::max(stream_frames, initial_stream_frames) : stream_frames;
        // hold 1 lookahead frame on non-final chunks so ISTFT has right overlap
        const int n_emit = final ? n_ready : n_ready - 1;
        if (n_emit <= 0 || (!final && n_emit < n_required)) {
            return true;
        }
        const std::string part = out_wav + ".part-" + std::to_string(++stream_sequence) + ".wav";
        const int64_t t_wav = ggml_time_ms();
        if (!voicechat_tts_write_wav(tts, part.c_str(), first, n_emit)) {
            ev.error("could not write " + part);
            return false;
        }
        ev.emit(json{{"kind", "audio"}, {"turn", n_turns}, {"path", part},
                     {"partial", true}, {"sequence", stream_sequence}, {"final", final},
                     {"frames", n_emit}, {"seconds", n_emit / 12.5},
                     {"ms", (int64_t) (ggml_time_ms() - t_wav)}});
        streamed_until = first + n_emit;
        return true;
    };

    // A tool call freezes the user's audio: the reference inserts the call, the
    // response and eotr as extra positions with a zero audio embedding
    // (_expand_for_function_calling), which is what "the model stops listening
    // while it consults the tool" means on a single timeline. The speech channel
    // skips those frames entirely, which is the audio splice the reference does
    // afterwards, only for free.
    bool                     in_call   = false;
    bool                     want_eotr = false;
    int                      n_wait    = 0;
    std::string              call_buf;
    std::vector<llama_token> inject;
    size_t                   inject_i = 0;
    json                     calls    = json::array();
    int                      n_tool_errors = 0;
    int                      n_tool_rounds = 0;
    bool                     tool_circuit_open = false;
    bool                     tools_stopped = false;

    while (true) {
        if (cancelled()) {
            was_cancelled = true;
            break;
        }
        const bool frozen   = in_call || inject_i < inject.size() || want_eotr;
        const bool in_audio = !frozen && ai < n_frames;
        const bool in_ext   = !frozen && !in_audio;

        if (in_ext && n_ext >= n_extra_max) {
            break;
        }
        if (t >= n_frames_max) {
            LOG_WRN("frame %d: the session hit its %d frame cap\n", t, n_frames_max);
            ev.emit(json{{"kind", "warning"}, {"message", "session frame cap reached"}});
            break;
        }
        if (tts && !frozen && voicechat_tts_remaining_frames(tts) <= 0) {
            LOG_WRN("frame %d: the speech cache hit its frame cap\n", t);
            ev.emit(json{{"kind", "warning"}, {"message", "speech frame cap reached"}});
            break;
        }

        llama_token force = -1;
        if (inject_i < inject.size()) {
            force = inject[inject_i++];
        } else if (!want_eotr && (tools_stopped || n_tool_rounds >= n_tool_rounds_max || n_tool_errors >= n_tool_errors_max)) {
            if (n_tool_errors >= n_tool_errors_max && !tool_circuit_open) {
                tool_circuit_open = true;
                LOG_WRN("frame %d: tool circuit opened after %d consecutive errors; speaking without more tools\n",
                        t, n_tool_errors);
                ev.emit(json{{"kind", "warning"}, {"t", t},
                             {"message", "tool circuit opened after repeated errors"}});
            }
            // Keep the secondary function channel quiet once the tool budget or
            // error circuit is exhausted while leaving text/TTS free to answer.
            force = tok_pad;
        }

        const float * a = in_audio ? aud.data() + (size_t) ai * n_embd : nullptr;
        hold_bos  = in_audio;
        listening = in_audio;
        want_bos  = force_bos && in_ext && n_ext == 0;
        if (!step(a, /*conditioning =*/ false, force, /*feed_tts =*/ !frozen)) {
            return false;
        }
        if (in_audio) {
            ++ai;
        }
        if (in_ext) {
            ++n_ext;
        }
        if (frozen) {
            ++n_wait;
        }

        const llama_token id = last_text;
        if (id != tok_pad) {
            // bos/eos mark turn boundaries on this checkpoint's text channel;
            // useful in the frame log, but not part of the transcript
            const std::string piece = common_token_to_piece(lctx, id, false);
            if (!piece.empty()) {
                ev.text_delta(piece);
            }
            transcript += common_token_to_piece(lctx, id, true);
            ++n_spoken;
            n_pad_streak = 0;
        } else if (in_ext) {
            ++n_pad_streak;
        }

        // pad frames are already handled by the quiet streak above; a repeating
        // cluster of pad would otherwise trip this check in 3 frames instead of
        // giving the model its full n_quiet_frames grace period
        //
        // This runs while the audio is still playing too, not only past it. A
        // loop that starts mid-question is the same loop, and it is worse: the
        // text channel dumps its whole answer in a couple of seconds while the
        // tts spools it out at speaking rate, so thirty frames of "My name is
        // Nemotron." repeated is nearly a minute of wav that then has to be
        // drained. Cutting the turn there costs the tail of the question, which
        // the model has already stopped listening to anyway.
        if (!frozen && id != tok_pad) {
            rep_hist.push_back(id);
            for (int p = 1; p <= n_rep_period_max && !is_repeating; ++p) {
                is_repeating = tail_is_repeating(rep_hist, p, n_rep_repeats(p));
                if (is_repeating && tail_is_digits(lctx, rep_hist, p)) {
                    is_repeating = tail_is_repeating(rep_hist, p, std::max(n_rep_repeats(p), (n_rep_digits + p - 1) / p));
                }
                rep_period = p;
            }
            if (is_repeating) {
                LOG_INF("frame %d: text channel repeating on a %d token cluster, "
                        "ending the turn\n", t, rep_period);
                ev.emit(json{{"kind", "warning"}, {"t", t},
                             {"message", "text channel looping, turn cut short"}});
            }
        }

        // ------------------------------------------------ function channel
        if (has_fhead) {
            const llama_token f = last_func;
            if (f == fhead.tok_sotc && n_tool_errors >= n_tool_errors_max) {
                in_call = false;
                if (!tool_circuit_open) {
                    tool_circuit_open = true;
                    LOG_WRN("frame %d: tool circuit opened after %d consecutive errors; speaking without more tools\n",
                            t, n_tool_errors);
                    ev.emit(json{{"kind", "warning"}, {"t", t},
                                 {"message", "tool circuit opened after repeated errors"}});
                }
            } else if (f == fhead.tok_sotc) {
                in_call = true;
                n_wait  = 0;
                call_buf.clear();
                LOG_INF("frame %d: sotc, tool call starts\n", t);
                ev.emit(json{{"kind", "tool_call_start"}, {"t", t}});
            } else if (f == fhead.tok_eotc && in_call) {
                in_call = false;
                LOG_INF("frame %d: eotc, tool call: %s\n", t, call_buf.c_str());
                const uint64_t call_id = ++n_tool_calls;
                ev.emit(json{{"kind", "tool_call"}, {"t", t}, {"turn", n_turns},
                             {"call_id", call_id}, {"text", call_buf}});
                calls.push_back(call_buf);

                vc_tool_reply reply = on_tool_call ? on_tool_call(call_id) : vc_tool_reply{};
                std::string answer = std::move(reply.text);
                if (!answer.empty()) {
                    const bool is_err = reply.is_error >= 0
                        ? reply.is_error != 0
                        : answer.find("\"error\"") != std::string::npos;
                    if (is_err) {
                        ++n_tool_errors;
                    } else {
                        n_tool_errors = 0;
                        ++n_tool_rounds;
                    }
                    if (reply.stop_tools) {
                        tools_stopped = true;
                    }
                    if (answer.compare(0, 15, "<TOOL_RESPONSE>") != 0) {
                        answer = "<TOOL_RESPONSE>[" + answer + "]</TOOL_RESPONSE>";
                    }
                    inject   = common_tokenize(lctx, answer, false, true);
                    inject_i = 0;
                    n_wait   = 0;
                    LOG_INF("frame %d: tool response, %d tokens: %s\n",
                            t, (int) inject.size(), answer.c_str());
                    ev.emit(json{{"kind", "tool_response"}, {"t", t}, {"call_id", call_id},
                                 {"text", answer}, {"tokens", (int) inject.size()}});
                } else {
                    LOG_WRN("frame %d: no tool response, the model answers without one\n", t);
                }
            } else if (f == fhead.tok_eotr) {
                LOG_INF("frame %d: eotr, tool response ends\n", t);
                ev.emit(json{{"kind", "tool_response_end"}, {"t", t}});
                want_eotr = false;
            } else if (in_call) {
                const std::string piece = common_token_to_piece(lctx, f);
                call_buf += piece;
                ev.func_delta(piece);
            } else if (f != tok_pad && force < 0) {
                LOG_INF("frame %d: stray function token %d '%s'\n",
                        t, f, common_token_to_piece(lctx, f).c_str());
            }

            // the reference reserves one position for eotr right after the
            // spliced response, so hold the audio there too; if the head does
            // not produce it, give up rather than freeze the turn
            if (!inject.empty() && inject_i == inject.size() && !want_eotr && f != fhead.tok_eotr) {
                inject.clear();
                inject_i  = 0;
                want_eotr = true;
                n_wait    = 0;
            }
            if (want_eotr && n_wait > 8) {
                LOG_WRN("frame %d: no eotr after the tool response, carrying on\n", t);
                want_eotr = false;
            }
            // a call that never closes would freeze the turn; 200 frames is far
            // longer than any tool call the model was trained to write
            if (in_call && n_wait > 200) {
                LOG_WRN("frame %d: no eotc after 200 frames, abandoning the call\n", t);
                in_call = false;
            }
        }

        if ((t % 5) == 0) {
            ev.progress(t, in_audio ? "audio" : (frozen ? "tool" : "extend"),
                        in_audio ? n_frames - ai : n_extra_max - n_ext);
        }

        if (cancelled()) {
            was_cancelled = true;
            break;
        }
        if (!stream_audio(false)) {
            return false;
        }

        if (is_repeating || (in_ext && n_pad_streak >= (quiet_env > 0 ? quiet_env : n_quiet_frames))) {
            break;
        }
    }

    listening = false;
    const int64_t gen_ms = ggml_time_ms() - t_gen;
    if (!ev.as_json) {
        LOG("\n");
    }
    LOG_INF("turn %d: %d of %d frames carried a token, %" PRId64 " ms\n",
            n_turns, n_spoken, t, gen_ms);
    LOG_INF("text channel: \"%s\"\n", transcript.c_str());

    // ---------------------------------------------------------------- drain
    //
    // The text channel finishes long before the speech does: it dumps the whole
    // answer at roughly one token per frame, while the tts spools that text out
    // at speaking rate and keeps going on pad alone. So the llm falling quiet is
    // not the answer being over - the tts is drained with pad until it settles
    // on the codec silence latent. Pauses between sentences hold cos >= 0.99 for
    // up to ~7 frames, so it takes a good deal longer than that to call it.
    int n_drain = 0;
    if (tts && !was_cancelled) {
        const int64_t t_drain = ggml_time_ms();
        // The speech channel lags the text channel, so at the moment the llm
        // stops the tts may not have started the last sentence - or any of it,
        // on a short answer. Believing the quiet check straight away would cut
        // exactly those turns off, so it only counts after n_drain_min.
        // A turn cut for looping on a short cluster is degenerate babble, and
        // the tts would happily spend the whole cap reading it out - that case
        // gets just enough drain to finish the current word. A long cluster is
        // different: the model closed a good answer by echoing its final
        // sentence, and the queue is real speech, so drop the duplicated copy
        // off the tail and drain in full.
        bool cut_short = is_repeating;
        if (is_repeating && rep_period > 8 && (int) tts_pacing.queue.size() >= rep_period) {
            for (int i = 0; i < rep_period; ++i) {
                tts_pacing.queue.pop_back();
            }
            LOG_INF("voicechat-tts: dropped the echoed %d token tail from the queue\n", rep_period);
            cut_short = false;
        }
        // Only eos is ever left in the queue now that the text goes straight
        // through, so the cap is essentially fixed; it is still scaled by what
        // is left and clipped to what the tts cache can hold.
        int drain_cap = cut_short ? n_drain_min + n_drain_quiet
                                  : n_drain_max + 4 * (int) tts_pacing.queue.size();
        drain_cap = std::min(drain_cap, voicechat_tts_remaining_frames(tts));
        int n_silent = 0;
        for (; n_drain < drain_cap; ++n_drain) {
            if (cancelled()) {
                was_cancelled = true;
                break;
            }
            if (!tts_feed(tok_pad, tts_pacing)) {
                ev.error("speech generator failed while draining");
                return false;
            }
            n_silent = voicechat_tts_silence_cos(tts) >= silence_cos ? n_silent + 1 : 0;
            // text still waiting in the queue is speech that has not been said
            if (tts_pacing.queue.empty() && n_drain >= n_drain_min && n_silent >= n_drain_quiet) {
                ++n_drain;
                break;
            }
            if ((n_drain % 5) == 0) {
                ev.progress(t, "drain", n_drain_quiet - n_silent);
            }
            if (!stream_audio(false)) {
                return false;
            }
        }
        if (n_silent < n_drain_quiet) {
            LOG_INF("voicechat-tts: drain hit the %d frame cap, speech may be cut\n", drain_cap);
        }
        // whatever is still queued is speech this turn ran out of room for; it
        // must not be read out at the start of the next one
        if (!tts_pacing.queue.empty()) {
            LOG_INF("voicechat-tts: dropped %d queued text tokens\n", (int) tts_pacing.queue.size());
            tts_pacing.queue.clear();
        }
        LOG_INF("voicechat-tts: drained %d frames (%.2f s) in %" PRId64 " ms\n",
                n_drain, n_drain / 12.5, ggml_time_ms() - t_drain);
    }

    result = json{
        {"kind",    "turn_end"},
        {"turn",    n_turns},
        {"text",    transcript},
        {"frames",  n_frames},
        {"spoken",  n_spoken},
        {"drain",   n_drain},
        {"t",       t},
        {"ms",      (int64_t) gen_ms},
    };
    if (!calls.empty()) {
        result["tool_calls"] = calls;
    }

    if (was_cancelled) {
        result["cancelled"] = true;
        return true;
    }

    if (!stream_audio(true)) {
        return false;
    }

    // ----------------------------------------------------------------- wav
    if (tts && !out_wav.empty() && stream_frames <= 0) {
        const int64_t t_wav = ggml_time_ms();
        const int n_have = voicechat_tts_n_frames(tts);
        // With the barge-in guard the agent sits silent through the whole
        // question; that listening stretch belongs to the timeline, not to the
        // reply, so the wav starts half a second ahead of the turn's first
        // spoken token instead of at the turn's first frame.
        int first = tts_first;
        if (tts_pacing.first_token > tts_first) {
            first = std::max(tts_first, tts_pacing.first_token - 6);
        }
        if (n_have <= first) {
            return true;
        }
        if (voicechat_tts_write_wav(tts, out_wav.c_str(), first, n_have - first)) {
            ev.emit(json{{"kind", "audio"}, {"turn", n_turns}, {"path", out_wav},
                         {"frames", n_have - first},
                         {"seconds", (n_have - first) / 12.5},
                         {"ms", (int64_t) (ggml_time_ms() - t_wav)}});
            result["audio"] = out_wav;
        } else {
            ev.error("could not write " + out_wav);
            return false;
        }
    } else if (stream_sequence > 0) {
        result["audio_parts"] = stream_sequence;
    }
    return true;
}

// -------------------------------------------------------------- serve mode

static json parse_line(const std::string & line, bool & ok) {
    ok = true;
    try {
        json j = json::parse(line);
        if (!j.is_object()) {
            ok = false;
            return json{{"error", "command must be a JSON object"}};
        }
        return j;
    } catch (const std::exception & e) {
        ok = false;
        return json{{"error", e.what()}};
    }
}

static bool json_opt_string(const json & obj, const char * key, std::string & out) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (!it->is_string()) {
        return false;
    }
    out = it->get<std::string>();
    return true;
}

static bool json_opt_nonneg_int(const json & obj, const char * key, int & out) {
    const auto it = obj.find(key);
    if (it == obj.end()) {
        return true;
    }
    if (!it->is_number_integer()) {
        return false;
    }
    const int64_t v = it->get<int64_t>();
    if (v < 0 || v > std::numeric_limits<int>::max()) {
        return false;
    }
    out = (int) v;
    return true;
}

static bool vc_say(vc_session & sess, const std::string & text, int pace, const std::string & out,
                   int stream_frames = 0, int initial_stream_frames = 0, int say_id = 0,
                   const std::function<bool()> & cancelled = nullptr, bool * was_cancelled = nullptr);

struct vc_command_queue {
    std::mutex              mutex;
    std::condition_variable ready;
    std::deque<json>        items;
    bool                    done = false;
    int                     active_turn = 0;
    int                     next_turn   = 1;    // id the worker gives the next turn it pops
    bool                    cancelled = false;
    int                     active_say = -1;    // say id being made, -1 when none
    bool                    say_cancelled = false;

    void push(json cmd) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            items.push_back(std::move(cmd));
        }
        ready.notify_one();
    }

    bool pop(json & cmd, int turn) {
        std::unique_lock<std::mutex> lock(mutex);
        active_turn = 0;
        active_say = -1;
        cancelled = say_cancelled = false;
        next_turn = turn;
        ready.wait(lock, [&]() { return done || !items.empty(); });
        if (items.empty()) {
            return false;
        }
        cmd = std::move(items.front());
        items.pop_front();

        // A cancel must see the request either in the queue or active.
        const auto it = cmd.find("cmd");
        if (it != cmd.end()) {
            if (*it == "turn") {
                active_turn = turn;
            } else if (*it == "say") {
                int id = 0;
                if (json_opt_nonneg_int(cmd, "id", id)) {
                    active_say = id;
                }
            } else if (*it == "reset" || *it == "reset_system") {
                next_turn = 1;
            }
        }
        return true;
    }

    // Keep pipelined work in order and available for cancellation during a tool call.
    bool pop_tool_reply(json & cmd) {
        std::unique_lock<std::mutex> lock(mutex);
        while (!cancelled) {
            const auto it = std::find_if(items.begin(), items.end(), [](const json & item) {
                const auto c = item.find("cmd");
                return c != item.end() && (*c == "tool_response" || *c == "tool_skip" ||
                       *c == "quit" || *c == "exit" || *c == "__bad_json" || *c == "__cancel_idle");
            });
            if (it != items.end()) {
                cmd = std::move(*it);
                items.erase(it);
                return true;
            }
            if (done) {
                break;
            }
            ready.wait(lock);
        }
        return false;
    }

    bool is_say_cancelled() {
        std::lock_guard<std::mutex> lock(mutex);
        return say_cancelled;
    }

    // id 0 matches any say
    bool cancel_say(uint64_t id) {
        std::lock_guard<std::mutex> lock(mutex);
        if (active_say >= 0 && (id == 0 || id == (uint64_t) active_say)) {
            say_cancelled = true;
            return true;
        }
        for (auto & item : items) {
            const auto it = item.find("cmd");
            const auto sid = item.find("id");
            const uint64_t item_id = sid != item.end() && sid->is_number_unsigned() ? sid->get<uint64_t>() : 0;
            if (it != item.end() && it->is_string() && *it == "say" && !item.contains("__cancel") &&
                (id == 0 || id == item_id)) {
                item["__cancel"] = true;
                return true;
            }
        }
        return false;
    }

    bool is_cancelled(int turn) {
        std::lock_guard<std::mutex> lock(mutex);
        return active_turn == turn && cancelled;
    }

    bool cancel(uint64_t turn = 0) {
        bool matched = false;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (active_turn != 0 && (turn == 0 || turn == (uint64_t) active_turn)) {
                cancelled = true;
                matched = true;
            } else {
                // A pipelined cancel_turn for a turn the worker has not popped
                // yet: work out the id each queued turn will get and mark the match.
                int id = active_turn != 0 ? active_turn + 1 : next_turn;
                for (auto & item : items) {
                    const auto it = item.find("cmd");
                    if (it == item.end() || !it->is_string()) {
                        continue;
                    }
                    if (*it == "reset" || *it == "reset_system") {
                        id = 1;
                        continue;
                    }
                    if (*it != "turn") {
                        continue;
                    }
                    if (!item.contains("__cancel_req") && (turn == 0 || turn == (uint64_t) id)) {
                        item["__cancel_req"] = (uint64_t) id;
                        matched = true;
                        break;
                    }
                    ++id;
                }
            }
        }
        if (matched) {
            ready.notify_one();
        }
        return matched;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            done = true;
            cancelled = active_turn != 0;
        }
        ready.notify_all();
    }
};

static vc_tool_reply vc_wait_tool_reply(vc_events & ev, vc_command_queue & commands, uint64_t call_id, bool & stop_requested) {
    json cmd;
    while (commands.pop_tool_reply(cmd)) {
        std::string c;
        if (!json_opt_string(cmd, "cmd", c)) {
            ev.error("cmd must be a string");
            continue;
        }
        if (c == "__bad_json") {
            ev.error("bad json while a tool call was pending");
            continue;
        }
        if (c == "__cancel_idle") {
            ev.emit(json{{"kind", "warning"}, {"code", "cancel_idle"}, {"message", "no matching active turn to cancel"}});
            continue;
        }
        if (c == "tool_response" || c == "tool_skip") {
            const auto id = cmd.find("call_id");
            if (id == cmd.end() || !id->is_number_unsigned() || id->get<uint64_t>() != call_id) {
                ev.error("tool reply does not match the pending call_id");
                continue;
            }
            if (c == "tool_skip") {
                return {};
            }
            const auto text = cmd.find("text");
            if (text == cmd.end() || !text->is_string()) {
                ev.error("tool_response needs text");
                continue;
            }
            vc_tool_reply reply;
            reply.text = text->get<std::string>();
            const auto err = cmd.find("is_error");
            if (err != cmd.end()) {
                if (!err->is_boolean()) {
                    ev.error("tool_response is_error must be boolean");
                    continue;
                }
                reply.is_error = err->get<bool>() ? 1 : 0;
            }
            const auto stop = cmd.find("stop_tools");
            if (stop != cmd.end()) {
                if (!stop->is_boolean()) {
                    ev.error("tool_response stop_tools must be boolean");
                    continue;
                }
                reply.stop_tools = stop->get<bool>();
            }
            return reply;
        }
        if (c == "quit" || c == "exit") {
            stop_requested = true;
            return {};
        }
        ev.error("expected tool_response, got '" + c + "'");
    }
    return {};
}

// stdin: one command object per line. stdout: one event object per line.
//
//   {"cmd":"system","text":"..."}                  before the first turn only
//   {"cmd":"turn","audio":"in.wav","out":"out.wav","stream_frames":16,"initial_stream_frames":24}
//   {"cmd":"cancel_turn","turn":1}                 while a turn is running
//   {"cmd":"tool_response","call_id":1,"text":"...","is_error":false}
//   {"cmd":"reset_system"} {"cmd":"reset"} {"cmd":"ping"} {"cmd":"quit"}
static int vc_serve_worker(vc_session & sess, vc_command_queue & commands) {
    bool stop_requested = false;
    sess.is_cancelled = [&commands](int turn) {
        return commands.is_cancelled(turn);
    };
    sess.on_tool_call = [&](uint64_t call_id) {
        return vc_wait_tool_reply(sess.ev, commands, call_id, stop_requested);
    };

    sess.ev.emit(json{
        {"kind",          "ready"},
        {"tts",           sess.tts != nullptr},
        {"function_head", sess.has_fhead},
        {"frame_cap",     sess.n_frames_max},
        {"frame_rate",    12.5},
    });

    // a failed turn still ends with turn_end, so the client does not wait forever
    int turn_running = 0;
    bool reset_required = false;
    auto finish_turn = [&](int turn_id, bool ok, json result) {
        if ((!ok || result.value("cancelled", false)) && !sess.rollback_turn()) {
            sess.ev.error("turn rollback failed, reset required");
            reset_required = true;
        }
        sess.has_turn_cp = false;
        sess.turn_cp = {};
        sess.n_turns = std::max(sess.n_turns, turn_id);
        if (!ok || reset_required) {
            result = json{{"kind", "turn_end"}, {"turn", turn_id}, {"text", ""}, {"failed", true}};
        }
        if (reset_required) {
            result["reset_required"] = true;
        }
        result["t"] = sess.t;
        sess.ev.emit(result);
    };

    json cmd;
    while (!stop_requested && commands.pop(cmd, sess.n_turns + 1)) {
        try {
            std::string c;
            if (!json_opt_string(cmd, "cmd", c)) {
                sess.ev.error("cmd must be a string");
                continue;
            }
            if (c == "__bad_json") {
                std::string err;
                json_opt_string(cmd, "error", err);
                sess.ev.error("bad json: " + err);
                continue;
            }
            if (c == "__cancel_idle") {
                sess.ev.emit(json{{"kind", "warning"}, {"code", "cancel_idle"}, {"message", "no matching active turn to cancel"}});
                continue;
            }
            if (c == "quit" || c == "exit") {
                break;
            }
            if (c == "ping") {
                sess.ev.emit(json{{"kind", "pong"}, {"t", sess.t}, {"turns", sess.n_turns}});
                continue;
            }
            if (c == "reset") {
                sess.reset();
                reset_required = false;
                sess.ev.emit(json{{"kind", "reset"}, {"t", sess.t}});
                continue;
            }
            if (c == "reset_system") {
                if (!sess.reset_system()) {
                    sess.ev.error("no system checkpoint to reset to");
                    continue;
                }
                reset_required = false;
                sess.ev.emit(json{{"kind", "reset_system"}, {"t", sess.t}});
                continue;
            }
            if (c == "system") {
                if (sess.sys_done || sess.t != 0) {
                    sess.ev.error("the system prompt has to come before the first turn");
                    continue;
                }
                std::string text;
                if (!json_opt_string(cmd, "text", text)) {
                    sess.ev.error("system text must be a string");
                    continue;
                }
                if (!sess.run_system(text)) {
                    // drop the partial prefix so the client can retry
                    sess.reset();
                    sess.ev.error("system prompt failed");
                    continue;
                }
                sess.ev.emit(json{{"kind", "system"}, {"t", sess.t}});
                continue;
            }
            if (c == "context") {
                std::string text;
                if (!json_opt_string(cmd, "text", text) || text.empty()) {
                    sess.ev.error("context text must be a non-empty string");
                    continue;
                }
                if (!sess.sys_done || sess.n_turns != 0) {
                    sess.ev.error("context has to come right after the system prompt or reset_system");
                    continue;
                }
                if (!sess.run_context(text)) {
                    if (!sess.reset_system()) {
                        sess.reset();
                    }
                    sess.ev.error("context failed");
                    continue;
                }
                sess.ev.emit(json{{"kind", "context"}, {"t", sess.t}});
                continue;
            }
            if (c == "say") {
                std::string text, out;
                if (!json_opt_string(cmd, "text", text) || !json_opt_string(cmd, "out", out) ||
                    text.empty() || out.empty()) {
                    sess.ev.error("say needs string text and out");
                    continue;
                }
                int pace_val = 1;
                const auto pace = cmd.find("pace");
                if (pace != cmd.end()) {
                    if (!pace->is_number_unsigned() || *pace == 0 ||
                        *pace > std::numeric_limits<int>::max()) {
                        sess.ev.error("say pace must be a positive integer in range");
                        continue;
                    }
                    pace_val = (int) pace->get<uint64_t>();
                }
                int stream_frames = 0, initial_stream_frames = 0, say_id = 0;
                if (!json_opt_nonneg_int(cmd, "stream_frames", stream_frames) ||
                    !json_opt_nonneg_int(cmd, "initial_stream_frames", initial_stream_frames) ||
                    !json_opt_nonneg_int(cmd, "id", say_id)) {
                    sess.ev.error("invalid say stream parameters");
                    continue;
                }
                if (cmd.contains("__cancel")) {
                    sess.ev.emit(json{{"kind", "say_end"}, {"say_id", say_id}, {"ok", false}, {"cancelled", true}});
                    continue;
                }
                bool say_cancelled = false;
                const bool said = vc_say(sess, text, pace_val, out, stream_frames, initial_stream_frames, say_id,
                                         [&]() { return commands.is_say_cancelled(); }, &say_cancelled);
                if (say_cancelled) {
                    sess.ev.emit(json{{"kind", "say_end"}, {"say_id", say_id}, {"ok", false}, {"cancelled", true}});
                    continue;
                }
                if (!said) {
                    sess.ev.error("say failed");
                    if (say_id > 0 || stream_frames > 0) {
                        sess.ev.emit(json{{"kind", "say_end"}, {"say_id", say_id}, {"ok", false}});
                    }
                    continue;
                }
                if (stream_frames <= 0) {
                    sess.ev.emit(json{{"kind", "audio"}, {"path", out}, {"source", "say"}, {"say_id", say_id}});
                }
                if (say_id > 0 || stream_frames > 0) {
                    sess.ev.emit(json{{"kind", "say_end"}, {"say_id", say_id}, {"ok", true}});
                }
                continue;
            }
            if (c == "turn") {
                std::string wav, out;
                int stream_frames = 0, initial_stream_frames = 0;
                if (!json_opt_string(cmd, "audio", wav) || wav.empty()) {
                    sess.ev.error("turn without an audio path");
                    continue;
                }
                if (!json_opt_string(cmd, "out", out) ||
                    !json_opt_nonneg_int(cmd, "stream_frames", stream_frames) ||
                    !json_opt_nonneg_int(cmd, "initial_stream_frames", initial_stream_frames)) {
                    sess.ev.error("invalid turn parameters");
                    continue;
                }
                const int turn_id = sess.n_turns + 1;
                const auto cancel_req = cmd.find("__cancel_req");
                if (cancel_req != cmd.end() && cancel_req->is_number_unsigned()) {
                    const uint64_t req = cancel_req->get<uint64_t>();
                    if (req == 0 || req == (uint64_t) turn_id) {
                        ++sess.n_turns;
                        sess.ev.emit(json{{"kind", "turn_end"}, {"turn", turn_id},
                                          {"text", ""}, {"t", sess.t}, {"cancelled", true}});
                        continue;
                    }
                    sess.ev.emit(json{{"kind", "warning"}, {"code", "cancel_idle"}, {"message", "no matching active turn to cancel"}});
                }
                turn_running = turn_id;
                json res;
                if (reset_required) {
                    sess.ev.error("reset required before the next turn");
                }
                const bool ok = !reset_required && sess.run_turn(wav, out, stream_frames, initial_stream_frames, res);
                turn_running = 0;
                finish_turn(turn_id, ok, std::move(res));
                continue;
            }
            sess.ev.error("unknown command '" + c + "'");
        } catch (const std::exception & e) {
            sess.ev.error(std::string("command error: ") + e.what());
            if (turn_running != 0) {
                finish_turn(turn_running, false, {});
                turn_running = 0;
            }
        }
    }

    sess.ev.emit(json{{"kind", "bye"}, {"turns", sess.n_turns}, {"t", sess.t}});
    return 0;
}

static int vc_serve(vc_session & sess) {
    vc_command_queue commands;
    int rc = 0;

    std::thread worker([&]() {
        rc = vc_serve_worker(sess, commands);
    });

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        bool ok = false;
        json cmd = parse_line(line, ok);
        if (!ok) {
            cmd["cmd"] = "__bad_json";
            commands.push(std::move(cmd));
            continue;
        }

        std::string c;
        if (!json_opt_string(cmd, "cmd", c)) {
            commands.push(json{{"cmd", "__bad_json"}, {"error", "cmd must be a string"}});
            continue;
        }
        if (c == "cancel_turn") {
            const auto turn = cmd.find("turn");
            const bool cancelled = turn == cmd.end() ? commands.cancel()
                : turn->is_number_unsigned() && *turn != 0 && commands.cancel(turn->get<uint64_t>());
            if (!cancelled) {
                commands.push(json{{"cmd", "__cancel_idle"}});
            }
            continue;
        }

        if (c == "cancel_say") {
            const auto id = cmd.find("id");
            const bool cancelled = id == cmd.end() ? commands.cancel_say(0)
                : id->is_number_unsigned() && *id != 0 && commands.cancel_say(id->get<uint64_t>());
            if (!cancelled) {
                commands.push(json{{"cmd", "__cancel_idle"}});
            }
            continue;
        }

        if (c == "quit" || c == "exit") {
            commands.cancel();
            commands.cancel_say(0);
            commands.push(std::move(cmd));
            break;
        }
        commands.push(std::move(cmd));
    }

    commands.close();
    worker.join();
    return rc;
}

// ------------------------------------------------------------------- main

static void show_usage(int /*argc*/, char ** argv) {
    LOG("\nSpeech in, text and speech out, for the NemotronLabs VoiceChat GGUF.\n\n"
        "Usage: %s -m <stt-llm.gguf> --mmproj <perception.gguf> --audio <file.wav>\n"
        "          [--system <text>] [--system-file <file>]\n"
        "          [--tts <voicechat-tts.gguf>] [--tts-out <out.wav>] [--tts-device <dev>]\n"
        "          [--extra-decoding-seconds <s>] [--session-seconds <s>]\n"
        "          [--tool-response <text>]\n"
        "   or: %s -m ... --mmproj ... --serve   (json lines on stdin/stdout)\n"
        "   or: %s -m ... --mmproj ... --tts ... --say \"a sentence\" --tts-out q.wav\n\n"
        "  the perception encoder runs at 12.5 Hz and its output is summed with\n"
        "  the token embedding of the previous frame, as the model was trained.\n"
        "  --system prepends a system prompt on the perception channel, one token\n"
        "  per frame, ahead of the audio; it costs 80 ms of decode per token.\n"
        "  --audio may be given more than once: each clip is one turn of the same\n"
        "  conversation, on one timeline, and turn N sees turns 1..N-1.\n"
        "  with --tts the text channel also drives the speech generator and the\n"
        "  agent's voice is written to --tts-out (default voicechat-out.wav); with\n"
        "  several turns the file name gets a -2, -3 ... suffix.\n"
        "  --tts-device names the ggml backend the speech generator runs on, e.g.\n"
        "  CUDA0 or CPU; the default follows --device, then the first GPU there is.\n"
        "  --say reads a sentence out in the agent's voice instead of running the\n"
        "  llm at all, which is how you make an English test clip without a mic.\n"
        "  --serve keeps the process and the conversation alive and speaks json:\n"
        "    in   {\"cmd\":\"system\",\"text\":...} {\"cmd\":\"turn\",\"audio\":...,\"out\":...}\n"
        "         {\"cmd\":\"tool_response\",\"call_id\":...,\"text\":...} {\"cmd\":\"reset_system\"} {\"cmd\":\"reset\"} {\"cmd\":\"quit\"}\n"
        "    out  ready, turn_start, assistant_text_delta, function_delta,\n"
        "         tool_call, audio, turn_end, progress, error\n\n",
        argv[0], argv[0], argv[0]);
}

// --say: drive the tts straight off a string instead of off the llm.
//
// The speech generator does not care where its text channel comes from, so this
// reads a sentence out in the agent's voice. It exists to make test material:
// this model only understands English, and a wav of an English question is
// otherwise something you have to go and record. `pace` defaults to 1: the tts
// wants its text dense, one token per frame, see tts_feed().
static bool vc_say(vc_session & sess, const std::string & text, int pace, const std::string & out,
                   int stream_frames, int initial_stream_frames, int say_id,
                   const std::function<bool()> & cancelled, bool * was_cancelled) {
    if (!sess.tts) {
        LOG_ERR("--say needs --tts\n");
        return false;
    }
    // bos and eos are what the text channel really carries around an utterance,
    // and the tts keys off them: fed a bare sentence it often never starts
    // speaking at all and the clip comes out silent.
    std::vector<llama_token> toks;
    toks.push_back(sess.tok_bos);
    for (llama_token tok : common_tokenize(sess.lctx, text, false, true)) {
        toks.push_back(tok);
    }
    toks.push_back(llama_vocab_eos(sess.vocab));
    const int cap = voicechat_tts_isolated_capacity(sess.tts);
    const int min_drain = sess.n_drain_min + 1;
    if (cap < min_drain || toks.size() > (size_t) ((cap - min_drain) / pace)) {
        LOG_ERR("say: text and pace exceed the speech cache capacity\n");
        return false;
    }
    const int token_frames = (int) toks.size() * pace;
    const int max_frames = std::min(cap, token_frames + sess.n_drain_max + 16);
    LOG_INF("say: %d tokens at 1 per %d frames\n", (int) toks.size(), pace);

    voicechat_tts_isolated iso;
    if (!voicechat_tts_begin_isolated(sess.tts, max_frames, iso)) {
        LOG_ERR("say: failed to isolate speech cache\n");
        return false;
    }

    int streamed_until = 1;
    int stream_sequence = 0;
    auto stream_audio = [&](bool final) {
        if (stream_frames <= 0) {
            return true;
        }
        const int n_have = voicechat_tts_n_frames(sess.tts);
        const int n_ready = n_have - streamed_until;
        const int n_required = stream_sequence == 0 ? std::max(stream_frames, initial_stream_frames) : stream_frames;
        // hold 1 lookahead frame on non-final chunks so ISTFT has right overlap
        const int n_emit = final ? n_ready : n_ready - 1;
        if (n_emit <= 0 || (!final && n_emit < n_required)) {
            return true;
        }
        const std::string part = out + ".part-" + std::to_string(++stream_sequence) + ".wav";
        const int64_t t_wav = ggml_time_ms();
        if (!voicechat_tts_write_wav(sess.tts, part.c_str(), streamed_until, n_emit)) {
            sess.ev.error("could not write " + part);
            return false;
        }
        sess.ev.emit(json{{"kind", "audio"}, {"source", "say"}, {"say_id", say_id}, {"path", part},
                          {"partial", true}, {"sequence", stream_sequence}, {"final", final},
                          {"frames", n_emit}, {"seconds", n_emit / 12.5},
                          {"ms", (int64_t) (ggml_time_ms() - t_wav)}});
        streamed_until += n_emit;
        return true;
    };

    vc_tts_pacing pacing;
    int stepped = 0;
    bool stream_ok = true;
    bool tts_ok = true;
    bool stop = false;
    for (int i = 0; i < token_frames && tts_ok && stream_ok; ++i) {
        if (cancelled && cancelled()) {
            stop = true;
            break;
        }
        tts_ok = sess.tts_feed(i % pace == 0 ? toks[i / pace] : sess.tok_pad, pacing);
        ++stepped;
        stream_ok = tts_ok && stream_audio(false);
    }
    int n_silent = 0;
    const int drain_cap = std::min(max_frames - stepped,
                                   sess.n_drain_max + 4 * (int) pacing.queue.size());
    for (int i = 0; i < drain_cap && tts_ok && stream_ok && !stop; ++i) {
        if (cancelled && cancelled()) {
            stop = true;
            break;
        }
        tts_ok = sess.tts_feed(sess.tok_pad, pacing);
        ++stepped;
        stream_ok = tts_ok && stream_audio(false);
        n_silent = voicechat_tts_silence_cos(sess.tts) >= sess.silence_cos ? n_silent + 1 : 0;
        if (pacing.queue.empty() && i >= sess.n_drain_min && n_silent >= sess.n_drain_quiet) {
            break;
        }
    }
    if (stop) {
        if (was_cancelled) {
            *was_cancelled = true;
        }
        voicechat_tts_end_isolated(sess.tts, iso);
        return false;
    }
    const bool complete = tts_ok && (stepped < max_frames ||
                          (pacing.queue.empty() && n_silent >= sess.n_drain_quiet));
    if (!tts_ok) {
        LOG_ERR("say: speech generator failed\n");
    } else if (!complete) {
        LOG_ERR("say: out of speech frames before the clip finished\n");
    }
    const bool written = stream_frames > 0
        ? (complete && stream_ok && stream_audio(true) && stream_sequence > 0)
        : (complete && voicechat_tts_write_wav(sess.tts, out.c_str(), 1, -1));
    return voicechat_tts_end_isolated(sess.tts, iso) && written;
}

// out.wav -> out-2.wav for the second turn of a one-shot run
static std::string numbered(const std::string & path, int turn) {
    if (turn <= 1) {
        return path;
    }
    const size_t dot = path.find_last_of('.');
    const std::string stem = dot == std::string::npos ? path : path.substr(0, dot);
    const std::string ext  = dot == std::string::npos ? ""   : path.substr(dot);
    return stem + "-" + std::to_string(turn) + ext;
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_predict = -1;

    // our own flags, taken out of argv before common_params_parse sees them
    std::string tts_path;
    std::string tts_device;
    std::string tts_out = "voicechat-out.wav";
    std::string sys_prompt;
    std::string sys_cache = getenv("VC_SYSTEM_CACHE") ? getenv("VC_SYSTEM_CACHE") : "";
    std::string tool_response;
    std::string say_text;
    int   say_pace        = 1;
    bool  serve           = false;
    bool  user_set_temp   = false;
    bool  user_set_ctx    = false;
    bool  user_set_batch  = false;
    bool  user_set_fit    = false;
    float extra_seconds   = 50.0f;   // cap on decoding past the audio
    float session_seconds = 180.0f;  // cap on the whole timeline; sizes the tts cache
    float tts_seconds     = 0.0f;    // optional explicit tts kv cache budget in seconds
    {
        std::vector<char *> args;
        for (int i = 0; i < argc; ++i) {
            if (strcmp(argv[i], "--tts") == 0 && i + 1 < argc) {
                tts_path = argv[++i];
            } else if (strcmp(argv[i], "--tts-device") == 0 && i + 1 < argc) {
                tts_device = argv[++i];
            } else if (strcmp(argv[i], "--tts-out") == 0 && i + 1 < argc) {
                tts_out = argv[++i];
            } else if (strcmp(argv[i], "--system") == 0 && i + 1 < argc) {
                sys_prompt = argv[++i];
            } else if (strcmp(argv[i], "--system-file") == 0 && i + 1 < argc) {
                if (!read_file(argv[++i], sys_prompt)) {
                    return 1;
                }
            } else if (strcmp(argv[i], "--system-cache") == 0 && i + 1 < argc) {
                sys_cache = argv[++i];
            } else if (strcmp(argv[i], "--tool-response") == 0 && i + 1 < argc) {
                tool_response = argv[++i];
            } else if (strcmp(argv[i], "--extra-decoding-seconds") == 0 && i + 1 < argc) {
                extra_seconds = strtof(argv[++i], nullptr);
            } else if (strcmp(argv[i], "--session-seconds") == 0 && i + 1 < argc) {
                session_seconds = strtof(argv[++i], nullptr);
            } else if (strcmp(argv[i], "--tts-seconds") == 0 && i + 1 < argc) {
                tts_seconds = strtof(argv[++i], nullptr);
            } else if (strcmp(argv[i], "--say") == 0 && i + 1 < argc) {
                say_text = argv[++i];
            } else if (strcmp(argv[i], "--say-pace") == 0 && i + 1 < argc) {
                say_pace = std::max(1, atoi(argv[++i]));
            } else if (strcmp(argv[i], "--serve") == 0) {
                serve = true;
            } else {
                if (strcmp(argv[i], "--temp") == 0 || strcmp(argv[i], "--temperature") == 0) {
                    user_set_temp = true;
                } else if (strcmp(argv[i], "-c") == 0 || strcmp(argv[i], "--ctx-size") == 0) {
                    user_set_ctx = true;
                } else if (strcmp(argv[i], "-b") == 0 || strcmp(argv[i], "--batch-size") == 0 ||
                           strcmp(argv[i], "-ub") == 0 || strcmp(argv[i], "--ubatch-size") == 0) {
                    user_set_batch = true;
                } else if (strcmp(argv[i], "-fit") == 0 || strcmp(argv[i], "--fit") == 0) {
                    user_set_fit = true;
                }
                args.push_back(argv[i]);
            }
        }
        argc = (int) args.size();
        for (int i = 0; i < argc; ++i) {
            argv[i] = args[i];
        }
    }

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_MTMD, show_usage)) {
        return 1;
    }

    // after the parse, not before: common_params_parser_init forces temp 0.2 on
    // every LLAMA_EXAMPLE_MTMD tool, so a default set up front is thrown away and
    // the text channel ends up sampled at 0.2 with a random seed. Greedy is what
    // this channel wants - the reference decodes it with temperature 0.
    if (!user_set_temp) {
        params.sampling.temp = 0.0f;
    }

    const int n_frames_cap = std::max(64, (int) (session_seconds * 12.5f));
    // Size the LLM context and batch to the actual 12.5 Hz single-frame timeline
    // instead of the model's 131k training context and 2048/512 default batch.
    if (!user_set_ctx) {
        params.n_ctx = ((n_frames_cap + 255) / 256) * 256;
    }
    if (!user_set_batch) {
        params.n_batch  = 16;
        params.n_ubatch = 16;
    }
    if (!user_set_fit) {
        params.fit_params = false;
    }

    common_init();

    if (params.mmproj.path.empty() || (!serve && say_text.empty() && params.image.empty())) {
        show_usage(argc, argv);
        LOG_ERR("--mmproj is required, and so is --audio unless --serve or --say is given\n");
        return 1;
    }

    vc_session sess;
    if (const char * limit = getenv("VC_MAX_AUDIO_SECONDS")) {
        char * end = nullptr;
        sess.max_audio_seconds = strtod(limit, &end);
        if (*end || !std::isfinite(sess.max_audio_seconds) || sess.max_audio_seconds <= 0) {
            LOG_ERR("VC_MAX_AUDIO_SECONDS must be a positive number\n");
            return 1;
        }
    }
    sess.ev.as_json       = serve;
    sess.system_cache_dir = sys_cache;
    sess.n_extra_max      = std::max(1, (int) (extra_seconds * 12.5f));
    sess.n_frames_max     = n_frames_cap;
    if (tts_seconds > 0.0f) {
        sess.tts_frames_cap = std::max(sess.n_drain_max, (int) (tts_seconds * 12.5f));
    }

    if (!sess.init(params, tts_path, tts_device)) {
        return 1;
    }

    int rc = 0;
    if (!say_text.empty()) {
        rc = vc_say(sess, say_text, say_pace, tts_out) ? 0 : 1;
    } else if (serve) {
        rc = vc_serve(sess);
    } else {
        sess.on_tool_call = [&tool_response](uint64_t) { return vc_tool_reply{tool_response, -1}; };
        if (!sess.run_system(sys_prompt)) {
            rc = 1;
        }
        for (size_t i = 0; rc == 0 && i < params.image.size(); ++i) {
            json res;
            const std::string out = tts_path.empty() ? "" : numbered(tts_out, (int) i + 1);
            if (!sess.run_turn(params.image[i], out, 0, 0, res)) {
                rc = 1;
            }
        }
    }

    sess.teardown();
    return rc;
}
