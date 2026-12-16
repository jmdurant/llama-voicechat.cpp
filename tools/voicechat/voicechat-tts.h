// Speech generator for the NemotronLabs VoiceChat GGUF (stage 3).
//
// Consumes the text channel of the duplex STT loop one token per 80 ms frame
// and produces 22050 Hz audio through the gemma3 TTS backbone, the mixture of
// Gaussians latent head, the 31 stage RVQ and the ConvNeXt codec decoder.

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

struct voicechat_tts;

// `device` names the ggml backend the graphs run on ("CUDA0", "CPU", ...);
// nullptr or "" takes the first GPU the registry reports and falls back to the
// cpu, and VC_TTS_DEVICE overrides it. n_frames_max sizes the backbone kv
// cache; n_threads only matters on the cpu; seed drives the MoG sampling.
voicechat_tts * voicechat_tts_init(const char * fname, const char * device,
                                   int n_threads, int n_frames_max, uint32_t seed);

// one 80 ms frame; text_token is this frame's token on the STT text channel.
// false when the frame could not be made (out of cache or device memory); no frame is added then
bool voicechat_tts_step(voicechat_tts * tts, int32_t text_token);

// cosine between the last generated frame's latent and the codec silence
// latent: ~1.0 while the speaker is quiet, well below it on any voiced frame.
// The speech channel trails the text channel by tens of frames, so this is
// what says the answer has actually finished playing.
float voicechat_tts_silence_cos(const voicechat_tts * tts);

// how many frames have been generated so far; a session marks a turn by the
// range of this counter it spans.
int voicechat_tts_n_frames(const voicechat_tts * tts);
int voicechat_tts_remaining_frames(const voicechat_tts * tts);

struct voicechat_tts_state {
    int pos = -1;
    std::size_t n_frames = 0;
    std::vector<int32_t> prev_code;
    std::mt19937 rng;
};

struct voicechat_tts_isolated {
    voicechat_tts_state saved;
    int backup_frames = 0;
    int max_frames = 0;
    std::vector<uint8_t> kv_backup;
    std::vector<std::vector<int32_t>> saved_frames;
    std::vector<int32_t> saved_frame_toks;
};

// Restore an earlier position on the current timeline.
voicechat_tts_state voicechat_tts_get_state(const voicechat_tts * tts);
bool voicechat_tts_restore_state(voicechat_tts * tts, const voicechat_tts_state & state);

// Run standalone synthesis against the warmup-only speaker cache and restore
// the conversation timeline afterward.
int  voicechat_tts_isolated_capacity(const voicechat_tts * tts);
bool voicechat_tts_begin_isolated(voicechat_tts * tts, int max_frames, voicechat_tts_isolated & state);
bool voicechat_tts_end_isolated(voicechat_tts * tts, voicechat_tts_isolated & state);

// Serialize/deserialize the post-warmup TTS timeline prefix [n_prompt, pos) to disk.
bool voicechat_tts_save_prefix(const voicechat_tts * tts, FILE * f);
bool voicechat_tts_load_prefix(voicechat_tts * tts, FILE * f);

// decode frames [first, first+count) and write a 16-bit PCM wav; count < 0
// means "to the end". `first` drops frames off the front: the system prompt
// rides the same timeline and its frames are conditioning, not speech, and in
// a session every turn but the first starts mid-stream. A few frames before
// `first` are decoded as causal context and thrown away, so a turn's wav does
// not start on a codec transient.
bool voicechat_tts_write_wav(voicechat_tts * tts, const char * path, int first = 0, int count = -1);

void voicechat_tts_free(voicechat_tts * tts);
