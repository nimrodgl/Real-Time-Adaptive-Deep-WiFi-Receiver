#include "wifi_lsig.h"

#include <math.h>
#include <string.h>
#ifdef WIFI_LSIG_DEBUG
#include <stdio.h>
#endif

#define FFT_SIZE 64
#define SIGNAL_FFT_DELTA 144
#define LTF_SEARCH_FIRST 176
#define LTF_SEARCH_LAST 432
#define LTF_TIMING_RADIUS 2
#define PI_F 3.14159265358979323846f

struct cf32 {
    float r;
    float i;
};

/* FFT-shifted IEEE 802.11 long-training sequence (DC is bin 32). */
static const float long_frequency[FFT_SIZE] = {
     0, 0, 0, 0, 0, 0, 1, 1,-1,-1, 1, 1,-1, 1,-1, 1,
     1, 1, 1, 1, 1,-1,-1, 1, 1,-1, 1,-1, 1, 1, 1, 1,
     0, 1,-1,-1, 1, 1,-1, 1,-1, 1,-1,-1,-1,-1,-1, 1,
     1,-1,-1, 1,-1, 1,-1, 1, 1, 1, 1, 0, 0, 0, 0, 0,
};

static const unsigned char interleaver[48] = {
     0, 3, 6, 9,12,15,18,21,24,27,30,33,36,39,42,45,
     1, 4, 7,10,13,16,19,22,25,28,31,34,37,40,43,46,
     2, 5, 8,11,14,17,20,23,26,29,32,35,38,41,44,47,
};

static struct cf32 ltf_time[FFT_SIZE];
static double ltf_reference_power;
static bool reference_ready;
static struct cf32 fft_twiddles[6][FFT_SIZE / 2];
static unsigned char trellis_output[128][2];

static struct cf32 cf_add(struct cf32 a, struct cf32 b) {
    struct cf32 out = {a.r + b.r, a.i + b.i};
    return out;
}

static struct cf32 cf_mul(struct cf32 a, struct cf32 b) {
    struct cf32 out = {a.r * b.r - a.i * b.i,
                       a.r * b.i + a.i * b.r};
    return out;
}

static struct cf32 cf_scale(struct cf32 value, float scale) {
    struct cf32 out = {value.r * scale, value.i * scale};
    return out;
}

static unsigned reverse_six_bits(unsigned value) {
    unsigned reversed = 0;
    unsigned bit;
    for (bit = 0; bit < 6; ++bit) {
        reversed = (reversed << 1) | ((value >> bit) & 1u);
    }
    return reversed;
}

static void initialize_reference(void) {
    unsigned n, k, stage, length;
    if (reference_ready) return;
    for (stage = 0, length = 2; length <= FFT_SIZE; ++stage, length <<= 1) {
        for (k = 0; k < length / 2; ++k) {
            float angle = -2.0f * PI_F * (float)k / (float)length;
            fft_twiddles[stage][k] = (struct cf32){cosf(angle), sinf(angle)};
        }
    }
    for (k = 0; k < 128; ++k) {
        unsigned p, j;
        for (j = 0; j < 2; ++j) {
            p = k & (j == 0 ? 0133u : 0171u);
            p ^= p >> 4; p ^= p >> 2; p ^= p >> 1;
            trellis_output[k][j] = (unsigned char)(p & 1u);
        }
    }
    for (n = 0; n < FFT_SIZE; ++n) {
        struct cf32 sum = {0.0f, 0.0f};
        for (k = 0; k < FFT_SIZE; ++k) {
            float value = long_frequency[(k + FFT_SIZE / 2) % FFT_SIZE];
            float angle = 2.0f * PI_F * (float)(k * n) / FFT_SIZE;
            struct cf32 term = {value * cosf(angle), value * sinf(angle)};
            sum = cf_add(sum, term);
        }
        ltf_time[n] = cf_scale(sum, 1.0f / FFT_SIZE);
        ltf_reference_power +=
            (double)ltf_time[n].r * ltf_time[n].r +
            (double)ltf_time[n].i * ltf_time[n].i;
    }
    reference_ready = true;
}

void wifi_lsig_initialize(void) { initialize_reference(); }

static float known_ltf_metric(const struct iq16 *samples, size_t start) {
    double corr_r = 0.0, corr_i = 0.0, sample_power = 0.0;
    unsigned n;
    for (n = 0; n < FFT_SIZE; ++n) {
        double sr = ((double)samples[start + n].i +
                     samples[start + FFT_SIZE + n].i) * 0.5;
        double si = ((double)samples[start + n].q +
                     samples[start + FFT_SIZE + n].q) * 0.5;
        double rr = ltf_time[n].r, ri = ltf_time[n].i;
        corr_r += sr * rr + si * ri;
        corr_i += si * rr - sr * ri;
        sample_power += sr * sr + si * si;
    }
    if (sample_power <= 0.0 || ltf_reference_power <= 0.0) return 0.0f;
    return (float)((corr_r * corr_r + corr_i * corr_i) /
                   (sample_power * ltf_reference_power));
}

static float coarse_ltf_metric(const struct iq16 *samples, size_t start) {
    /* Four independent float accumulators allow Cortex-A9 SIMD. This score
       only shortlists timing positions; the original double score chooses
       the winner. A generous 1e-3 margin covers float roundoff at 64 taps. */
    float cr[4] = {0}, ci[4] = {0}, power[4] = {0};
    unsigned n, lane;
    for (n = 0; n < FFT_SIZE; n += 4) {
        for (lane = 0; lane < 4; ++lane) {
            unsigned k = n + lane;
            float sr = ((float)samples[start+k].i + samples[start+FFT_SIZE+k].i) * 0.5f;
            float si = ((float)samples[start+k].q + samples[start+FFT_SIZE+k].q) * 0.5f;
            cr[lane] += sr * ltf_time[k].r + si * ltf_time[k].i;
            ci[lane] += si * ltf_time[k].r - sr * ltf_time[k].i;
            power[lane] += sr*sr + si*si;
        }
    }
    float r = cr[0]+cr[1]+cr[2]+cr[3], i = ci[0]+ci[1]+ci[2]+ci[3];
    float p = power[0]+power[1]+power[2]+power[3];
    return p > 0 ? (r*r+i*i)/(p*(float)ltf_reference_power) : 0;
}

static size_t locate_ltf(const struct iq16 *samples, size_t count,
                         int ltf_hint) {
    size_t start, first = LTF_SEARCH_FIRST, last = LTF_SEARCH_LAST;
    size_t best_start = 0;
    float best_metric = 0.0f;
    if (count <= 2 * FFT_SIZE + SIGNAL_FFT_DELTA) return 0;
    if (ltf_hint >= 0) {
        first = (size_t)ltf_hint + 16u;
        last = (size_t)ltf_hint + 64u;
    }
    if (last + 2 * FFT_SIZE > count) last = count - 2 * FFT_SIZE;
    if (first > last) first = 0;
    if (last - first <= 256) {
        float scores[257], coarse_best = 0;
        for (start = first; start <= last; ++start) {
            float score = coarse_ltf_metric(samples, start);
            scores[start-first] = score;
            if (score > coarse_best) coarse_best = score;
        }
        for (start = first; start <= last; ++start) {
            if (scores[start-first] < coarse_best - 0.001f) continue;
            float metric = known_ltf_metric(samples, start);
            if (metric > best_metric) { best_metric = metric; best_start = start; }
        }
        return best_start;
    }
    for (start = first; start <= last; ++start) {
        float metric = known_ltf_metric(samples, start);
        if (metric > best_metric) {
            best_metric = metric;
            best_start = start;
        }
    }
    return best_start;
}

static float estimate_cfo_phase(const struct iq16 *samples, size_t start) {
    double corr_r = 0.0, corr_i = 0.0;
    unsigned n;
    for (n = 0; n < FFT_SIZE; ++n) {
        double ar = samples[start + n].i, ai = samples[start + n].q;
        double br = samples[start + FFT_SIZE + n].i;
        double bi = samples[start + FFT_SIZE + n].q;
        corr_r += ar * br + ai * bi;
        corr_i += ai * br - ar * bi;
    }
    return atan2f((float)corr_i, (float)corr_r);
}

static void fft64_shifted(const struct iq16 *samples, size_t symbol_start,
                          size_t ltf_start, float cfo_phase,
                          struct cf32 output[FFT_SIZE]) {
    struct cf32 work[FFT_SIZE], shifted[FFT_SIZE];
    unsigned i, length, stage;
    float initial_angle = cfo_phase * (float)(symbol_start - ltf_start) / FFT_SIZE;
    float angle_step = cfo_phase / FFT_SIZE;
    /* Constant CFO is a unit-circle recurrence. Double precision keeps the
       accumulated 64-sample error below the float input precision while
       avoiding 128 trigonometric calls per FFT. */
    double rotation_r = cos((double)initial_angle), rotation_i = sin((double)initial_angle);
    double step_r = cos((double)angle_step), step_i = sin((double)angle_step);
    for (i = 0; i < FFT_SIZE; ++i) {
        unsigned target = reverse_six_bits(i);
        struct cf32 rotation = {(float)rotation_r, (float)rotation_i};
        struct cf32 sample = {(float)samples[symbol_start + i].i,
                              (float)samples[symbol_start + i].q};
        work[target] = cf_mul(sample, rotation);
        double next_r = rotation_r * step_r - rotation_i * step_i;
        rotation_i = rotation_r * step_i + rotation_i * step_r;
        rotation_r = next_r;
    }

    for (stage = 0, length = 2; length <= FFT_SIZE; ++stage, length <<= 1) {
        unsigned base, half = length >> 1;
        for (base = 0; base < FFT_SIZE; base += length) {
            unsigned j;
            for (j = 0; j < half; ++j) {
                struct cf32 twiddle = fft_twiddles[stage][j];
                struct cf32 even = work[base + j];
                struct cf32 odd = cf_mul(work[base + j + half], twiddle);
                work[base + j] = cf_add(even, odd);
                work[base + j + half].r = even.r - odd.r;
                work[base + j + half].i = even.i - odd.i;
            }
        }
    }
    memcpy(shifted, work, sizeof(shifted));
    for (i = 0; i < FFT_SIZE; ++i)
        output[i] = shifted[(i + FFT_SIZE / 2) % FFT_SIZE];
}

static bool skip_signal_bin(unsigned index) {
    return index < 6 || index > 58 || index == 11 || index == 25 ||
           index == 32 || index == 39 || index == 53;
}

static void viterbi_decode(const float coded[48],
                           unsigned char decoded[24]) {
    enum { STATES = 64 };
    const float INF = 1e30f;
    float metrics[STATES], next[STATES];
    unsigned char prior_state[24][STATES], prior_bit[24][STATES];
    unsigned step, state;
    memset(prior_state, 0, sizeof(prior_state));
    memset(prior_bit, 0, sizeof(prior_bit));
    for (state = 0; state < STATES; ++state) metrics[state] = INF;
    metrics[0] = 0;
    for (step = 0; step < 24; ++step) {
        for (state = 0; state < STATES; ++state) next[state] = INF;
        for (state = 0; state < STATES; ++state) {
            unsigned bit;
            if (metrics[state] >= INF) continue;
            for (bit = 0; bit < 2; ++bit) {
                unsigned reg = (bit << 6) | state;
                unsigned new_state = reg >> 1;
                unsigned o0 = trellis_output[reg][0];
                unsigned o1 = trellis_output[reg][1];
                float metric = metrics[state] - (2.0f*(float)o0-1.0f)*coded[2*step]
                             - (2.0f*(float)o1-1.0f)*coded[2*step+1];
                if (metric < next[new_state]) {
                    next[new_state] = metric;
                    prior_state[step][new_state] = (unsigned char)state;
                    prior_bit[step][new_state] = (unsigned char)bit;
                }
            }
        }
        memcpy(metrics, next, sizeof(metrics));
    }
    state = 0;
    for (step = 24; step-- > 0;) {
        decoded[step] = prior_bit[step][state];
        state = prior_state[step][state];
    }
}

static int rate_to_encoding(unsigned rate) {
    switch (rate) {
    case 11: return 0;
    case 15: return 1;
    case 10: return 2;
    case 14: return 3;
    case 9: return 4;
    case 13: return 5;
    case 8: return 6;
    case 12: return 7;
    default: return -1;
    }
}

static bool decode_at(const struct iq16 *samples, size_t count, size_t start,
                      int *encoding, int *frame_bytes) {
    struct cf32 ltf0[FFT_SIZE], ltf1[FFT_SIZE], signal[FFT_SIZE];
    float soft[48], deinterleaved[48], scale=0.0f;
    unsigned char decoded[24];
    float cfo_phase;
    unsigned i, cursor = 0, rate = 0, length = 0, parity = 0;
    if (start + SIGNAL_FFT_DELTA + FFT_SIZE > count) return false;
    cfo_phase = estimate_cfo_phase(samples, start);
    fft64_shifted(samples, start, start, cfo_phase, ltf0);
    fft64_shifted(samples, start + FFT_SIZE, start, cfo_phase, ltf1);
    fft64_shifted(samples, start + SIGNAL_FFT_DELTA, start, cfo_phase, signal);

    /* Matched-filter BPSK LLRs; reliability survives deinterleaving. */
    static const unsigned pilots[4]={11,25,39,53};
    static const float signs[4]={1,1,1,-1};
    float cr=0.0f,ci=0.0f;
    for(i=0;i<4;++i){
        unsigned k=pilots[i];
        float hr=.5f*(ltf0[k].r+ltf1[k].r)*long_frequency[k];
        float hi=.5f*(ltf0[k].i+ltf1[k].i)*long_frequency[k];
        cr+=signs[i]*(signal[k].r*hr+signal[k].i*hi);
        ci+=signs[i]*(signal[k].i*hr-signal[k].r*hi);
    }
    float phase=atan2f(ci,cr),cp=cosf(phase),sp=sinf(phase);
    for (i = 0; i < FFT_SIZE; ++i) {
        float hr, hi, weighted_real, weighted_imag;
        if (skip_signal_bin(i)) continue;
        hr = (ltf0[i].r + ltf1[i].r) * 0.5f * long_frequency[i];
        hi = (ltf0[i].i + ltf1[i].i) * 0.5f * long_frequency[i];
        weighted_real=signal[i].r*hr+signal[i].i*hi;
        weighted_imag=signal[i].i*hr-signal[i].r*hi;
        soft[cursor]=weighted_real*cp+weighted_imag*sp;
        if(fabsf(soft[cursor])>scale)scale=fabsf(soft[cursor]);
        ++cursor;
    }
    if (cursor != 48) return false;
    if(scale<=1e-20f || !isfinite(scale))return false;
    for (i = 0; i < 48; ++i) deinterleaved[i] = soft[interleaver[i]]/scale;
    viterbi_decode(deinterleaved, decoded);

    for (i = 0; i < 4; ++i) rate |= (unsigned)decoded[i] << i;
    for (i = 5; i < 17; ++i) length |= (unsigned)decoded[i] << (i - 5);
    for (i = 0; i < 17; ++i) parity ^= decoded[i];
#ifdef WIFI_LSIG_DEBUG
    fprintf(stderr, "start=%zu rate=%u length=%u reserved=%u parity=%u/%u tail=",
            start, rate, length, decoded[4], parity, decoded[17]);
    for (i = 18; i < 24; ++i) fprintf(stderr, "%u", decoded[i]);
    fputc('\n', stderr);
#endif
    if (decoded[4] != 0 || parity != decoded[17]) return false;
    for (i = 18; i < 24; ++i) if (decoded[i] != 0) return false;
    *encoding = rate_to_encoding(rate);
    *frame_bytes = (int)length;
    return *encoding >= 0 && *frame_bytes > 0;
}

bool wifi_decode_l_sig(const struct iq16 *samples, size_t count,
                       int ltf_hint, int *encoding, int *frame_bytes,
                       int *ltf_start) {
    size_t center;
    int delta;
    if (!samples || !encoding || !frame_bytes || !ltf_start) return false;
    initialize_reference();
    center = locate_ltf(samples, count, ltf_hint);
#ifdef WIFI_LSIG_DEBUG
    fprintf(stderr, "ltf_center=%zu count=%zu\n", center, count);
#endif
    if (!center) return false;
    for (delta = 0; delta <= LTF_TIMING_RADIUS; ++delta) {
        size_t candidates[2];
        unsigned candidate_count = 0, index;
        candidates[candidate_count++] = center + (size_t)delta;
        if (delta > 0 && center >= (size_t)delta)
            candidates[candidate_count++] = center - (size_t)delta;
        for (index = 0; index < candidate_count; ++index) {
            if (decode_at(samples, count, candidates[index], encoding, frame_bytes)) {
                *ltf_start = (int)candidates[index];
                return true;
            }
        }
    }
    return false;
}
