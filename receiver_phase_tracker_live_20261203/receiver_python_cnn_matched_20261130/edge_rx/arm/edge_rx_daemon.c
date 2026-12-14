#define _POSIX_C_SOURCE 200809L

#include <arpa/inet.h>
#include <errno.h>
#include <iio.h>
#include <math.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include "protocol.h"
#include "wifi_lsig.h"
#include "capture_queue.h"

_Static_assert(sizeof(struct wfe_header) == 56, "wire header size mismatch");
_Static_assert(sizeof(struct wfe_telemetry) == 128, "telemetry size mismatch");

#define STF_LAG 16u
#define STF_WINDOW 48u
#define STF_STRIDE 8u
#define STF_WINDOW_POINTS (STF_WINDOW / STF_STRIDE)
#define PRETRIGGER_SAMPLES 192u
#define HISTORY_SAMPLES 1024u
#define LTF_CHECK_SAMPLES 640u
#define MAX_EXPECTED_LENGTHS 8u

struct options {
    const char *dest_host;
    uint16_t data_port;
    uint16_t control_port;
    uint64_t frequency_hz;
    uint32_t sample_rate_hz;
    uint32_t bandwidth_hz;
    int gain_db;
    unsigned rf_channel;
    size_t buffer_samples;
    size_t candidate_samples;
    unsigned stf_threshold_q15;
    unsigned stf_power_ratio_q8;
    unsigned stf_plateau;
    float ltf_threshold;
    int expected_encoding;
    uint16_t expected_lengths[MAX_EXPECTED_LENGTHS];
    unsigned expected_length_count;
    size_t cooldown_samples;
    size_t reject_cooldown_samples;
    int wait_control;
};

struct detector {
    int64_t corr_i[STF_WINDOW_POINTS], corr_q[STF_WINDOW_POINTS];
    uint64_t power[STF_WINDOW_POINTS];
    unsigned window_pos, window_seen;
    int64_t corr_i_sum, corr_q_sum;
    uint64_t power_sum;
    uint64_t noise_power_sum_q8;
    uint64_t window_power_sum;
    unsigned noise_update_tick;
    unsigned plateau;
    struct iq16 history[HISTORY_SAMPLES];
    size_t history_count;
    struct iq16 *candidate;
    size_t candidate_capacity, candidate_count, candidate_target;
    int decoded_encoding, decoded_length;
    unsigned lsig_us;
    uint64_t candidate_adc_index;
    float stf_metric, ltf_metric;
    int stf_offset, ltf_offset;
    bool capturing, ltf_ok, l_sig_ok;
    size_t cooldown_remaining;
};

struct counters {
    uint64_t adc_samples, refills, refill_errors, overruns;
    uint64_t stf_hits, ltf_passed, ltf_rejected;
    uint64_t stf_power_rejected, stf_corr_rejected;
    uint64_t candidates_sent, datagrams_sent, udp_errors;
    uint64_t l_sig_passed, l_sig_rejected, cooldown_samples_skipped;
};

static volatile sig_atomic_t running = 1;

struct capture_source {
    struct iio_buffer *buffer;
    struct iio_channel *scan_i, *scan_q;
};

static ssize_t refill_samples(void *context, void *destination, size_t capacity) {
    struct capture_source *source = context;
    ssize_t bytes = iio_buffer_refill(source->buffer);
    char *first, *end;
    ptrdiff_t step, iq_offset;
    size_t count;
    if (bytes < 0) return bytes;
    step = iio_buffer_step(source->buffer);
    first = iio_buffer_first(source->buffer, source->scan_i);
    end = iio_buffer_end(source->buffer);
    iq_offset = (char *)iio_buffer_first(source->buffer, source->scan_q) - first;
    if (step != (ptrdiff_t)sizeof(struct iq16) ||
            iq_offset != (ptrdiff_t)sizeof(int16_t) || end < first) return -EINVAL;
    /* Use the returned byte count, not an assumed full refill. */
    count = (size_t)bytes / (size_t)step;
    if ((size_t)bytes % (size_t)step || count > capacity ||
            count > (size_t)((end - first) / step)) return -EINVAL;
    memcpy(destination, first, count * sizeof(struct iq16));
    return (ssize_t)count;
}

static void on_signal(int signum) { (void)signum; running = 0; }

static double monotonic_seconds(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

static uint64_t host_to_be64(uint64_t value) {
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    return ((uint64_t)htonl((uint32_t)value) << 32) | htonl((uint32_t)(value >> 32));
#else
    return value;
#endif
}

static uint32_t float_to_be(float value) {
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return htonl(bits);
}

static uint32_t crc32_bytes(const uint8_t *data, size_t length) {
    uint32_t crc = 0xffffffffu;
    size_t i;
    for (i = 0; i < length; ++i) {
        unsigned bit;
        crc ^= data[i];
        for (bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (uint32_t)-(int32_t)(crc & 1));
    }
    return ~crc;
}

static void detector_reset_search(struct detector *d) {
    d->window_pos = 0;
    d->window_seen = 0;
    d->corr_i_sum = d->corr_q_sum = 0;
    d->power_sum = 0;
    d->plateau = 0;
    d->capturing = false;
    d->ltf_ok = false;
    d->l_sig_ok = false;
    memset(d->corr_i, 0, sizeof(d->corr_i));
    memset(d->corr_q, 0, sizeof(d->corr_q));
    memset(d->power, 0, sizeof(d->power));
}

struct lag64_sum { int64_t ci, cq, p0, p1; };

static void lag64_accumulate(struct lag64_sum *sum, const struct iq16 *samples,
                             size_t index, int sign) {
    int32_t ai = samples[index].i, aq = samples[index].q;
    int32_t bi = samples[index + 64].i, bq = samples[index + 64].q;
    sum->ci += sign * ((int64_t)ai * bi + (int64_t)aq * bq);
    sum->cq += sign * ((int64_t)aq * bi - (int64_t)ai * bq);
    sum->p0 += sign * ((int64_t)ai * ai + (int64_t)aq * aq);
    sum->p1 += sign * ((int64_t)bi * bi + (int64_t)bq * bq);
}

static float lag64_metric(const struct lag64_sum *sum) {
    int64_t ci = sum->ci, cq = sum->cq, p0 = sum->p0, p1 = sum->p1;
    if (!p0 || !p1) return 0.0f;
    return (float)(sqrt((double)ci * ci + (double)cq * cq) /
                   sqrt((double)p0 * (double)p1));
}

static bool confirm_ltf(struct detector *d, float threshold) {
    size_t start, first = PRETRIGGER_SAMPLES + 24;
    size_t last = d->candidate_count > 128 ? d->candidate_count - 128 : 0;
    float best = 0.0f;
    int best_offset = -1;
    int first_above_threshold = -1;
    struct lag64_sum sum = {0};
    if (last > PRETRIGGER_SAMPLES + 240) last = PRETRIGGER_SAMPLES + 240;
    if (first <= last)
        for (size_t n = 0; n < 64; ++n)
            lag64_accumulate(&sum, d->candidate, first + n, 1);
    for (start = first; start <= last; ++start) {
        float metric = lag64_metric(&sum);
        if (metric >= threshold && first_above_threshold < 0)
            first_above_threshold = (int)start;
        if (metric > best) { best = metric; best_offset = (int)start; }
        if (start < last) {
            lag64_accumulate(&sum, d->candidate, start, -1);
            lag64_accumulate(&sum, d->candidate, start + 64, 1);
        }
    }
    d->ltf_metric = best;
    d->ltf_offset = first_above_threshold >= 0 ?
        first_above_threshold : best_offset;
    return best >= threshold;
}

static bool update_stf(struct detector *d, struct iq16 sample,
                       struct iq16 delayed,
                       const struct options *opt, struct counters *stats) {
    int64_t ci, cq;
    uint64_t power, window_power_q8;
    uint64_t corr_abs, lhs, rhs;
    unsigned required_plateau =
        (opt->stf_plateau + STF_STRIDE - 1u) / STF_STRIDE;

    ci = (int64_t)sample.i * delayed.i + (int64_t)sample.q * delayed.q;
    cq = (int64_t)sample.q * delayed.i - (int64_t)sample.i * delayed.q;
    power = (uint64_t)((int64_t)sample.i * sample.i + (int64_t)sample.q * sample.q);
    if (d->window_seen >= STF_WINDOW_POINTS) {
        d->corr_i_sum -= d->corr_i[d->window_pos];
        d->corr_q_sum -= d->corr_q[d->window_pos];
        d->power_sum -= d->power[d->window_pos];
    } else {
        ++d->window_seen;
    }
    d->corr_i[d->window_pos] = ci;
    d->corr_q[d->window_pos] = cq;
    d->power[d->window_pos] = power;
    d->corr_i_sum += ci;
    d->corr_q_sum += cq;
    d->power_sum += power;
    d->window_pos = (d->window_pos + 1) % STF_WINDOW_POINTS;
    if (d->window_seen < STF_WINDOW_POINTS || !d->power_sum) return false;

    window_power_q8 = d->power_sum << 8;
    d->window_power_sum = d->power_sum;
    if (!d->noise_power_sum_q8) d->noise_power_sum_q8 = window_power_q8;

    if (window_power_q8 * 256u <
        d->noise_power_sum_q8 * opt->stf_power_ratio_q8) {
        if (!(++d->noise_update_tick & 63u)) {
            int64_t delta = (int64_t)window_power_q8 -
                            (int64_t)d->noise_power_sum_q8;
            d->noise_power_sum_q8 = (uint64_t)(
                (int64_t)d->noise_power_sum_q8 + delta / 1024);
        }
        ++stats->stf_power_rejected;
        d->plateau = 0;
        return false;
    }

    corr_abs = (uint64_t)llabs(d->corr_i_sum) + (uint64_t)llabs(d->corr_q_sum) / 2u;
    lhs = corr_abs * 32768u;
    rhs = d->power_sum * opt->stf_threshold_q15;
    if (lhs >= rhs) {
        if (++d->plateau >= required_plateau) {
            d->stf_metric = (float)((double)corr_abs / (double)d->power_sum);
            d->plateau = 0;
            return true;
        }
    } else {
        if (!(++d->noise_update_tick & 63u)) {
            int64_t delta = (int64_t)window_power_q8 -
                            (int64_t)d->noise_power_sum_q8;
            d->noise_power_sum_q8 = (uint64_t)(
                (int64_t)d->noise_power_sum_q8 + delta / 1024);
        }
        ++stats->stf_corr_rejected;
        d->plateau = 0;
    }
    return false;
}

static void begin_candidate(struct detector *d, const struct iq16 *samples,
                            size_t trigger, uint64_t buffer_adc_index) {
    size_t current = trigger + 1u;
    size_t previous = current < PRETRIGGER_SAMPLES ?
        PRETRIGGER_SAMPLES - current : 0u;
    if (previous > d->history_count) previous = d->history_count;
    d->candidate_count = 0;
    if (previous) {
        memcpy(d->candidate,
               d->history + d->history_count - previous,
               previous * sizeof(struct iq16));
        d->candidate_count += previous;
    }
    if (current > PRETRIGGER_SAMPLES) current = PRETRIGGER_SAMPLES;
    memcpy(d->candidate + d->candidate_count,
           samples + trigger + 1u - current,
           current * sizeof(struct iq16));
    d->candidate_count += current;
    d->candidate_adc_index = buffer_adc_index + trigger + 1u -
                             d->candidate_count;
    d->stf_offset = (int)d->candidate_count - 1;
    d->ltf_offset = -1;
    d->capturing = true;
    d->ltf_ok = false;
    d->l_sig_ok = false;
}

static void update_buffer_history(struct detector *d, const struct iq16 *samples,
                                  size_t count) {
    size_t keep = count < HISTORY_SAMPLES ? count : HISTORY_SAMPLES;
    if (keep == HISTORY_SAMPLES) {
        memcpy(d->history, samples + count - keep, keep * sizeof(struct iq16));
        d->history_count = keep;
        return;
    }
    if (d->history_count + keep > HISTORY_SAMPLES) {
        size_t discard = d->history_count + keep - HISTORY_SAMPLES;
        memmove(d->history, d->history + discard,
                (d->history_count - discard) * sizeof(struct iq16));
        d->history_count -= discard;
    }
    memcpy(d->history + d->history_count, samples, keep * sizeof(struct iq16));
    d->history_count += keep;
}

static int send_candidate(int fd, const struct sockaddr_in *dest,
                          uint32_t stream_id, uint32_t packet_seq,
                          const struct detector *d, struct counters *stats) {
    uint8_t datagram[sizeof(struct wfe_header) + WFE_UDP_PAYLOAD_BYTES];
    static uint8_t body[80+16384*4];
    if (!d->l_sig_ok || d->candidate_count>16384) return -1;
    struct arm_dsp_info info={0};
    info.magic=htonl(0x41465832u);info.version=htons(2);info.info_bytes=htons(sizeof(info));
    info.encoding=htonl(d->decoded_encoding);info.frame_bytes=htonl(d->decoded_length);
    info.nfft=htonl(64);info.flags=htonl(6); /* L-SIG gate + original IQ, NO FFT */
    info.channel_revision=htonl(2);info.reference_iq_samples=htonl(d->candidate_count);
    info.ltf_start=htonl(d->ltf_offset);info.sample_rate=htonl(20000000);
    info.lsig_us=htonl(d->lsig_us);info.fft_us=0;
    info.channel_quantum=htonl(4096);info.channel_node=htonl(200000);
    memcpy(body,&info,sizeof(info));
    memcpy(body+sizeof(info),d->candidate,d->candidate_count*sizeof(struct iq16));
    const uint8_t *payload=body;
    size_t total_bytes=sizeof(info)+d->candidate_count*sizeof(struct iq16);
    uint16_t fragments = (uint16_t)((total_bytes + WFE_UDP_PAYLOAD_BYTES - 1) /
                                    WFE_UDP_PAYLOAD_BYTES);
    uint16_t index;
    for (index = 0; index < fragments; ++index) {
        struct wfe_header header;
        size_t offset = (size_t)index * WFE_UDP_PAYLOAD_BYTES;
        size_t bytes = total_bytes - offset;
        uint8_t flags = WFE_FLAG_STF_OK | WFE_FLAG_LTF_OK | WFE_FLAG_ARM_DSP;
        if (d->l_sig_ok) flags |= WFE_FLAG_LSIG_OK;
        if (bytes > WFE_UDP_PAYLOAD_BYTES) bytes = WFE_UDP_PAYLOAD_BYTES;
        if (index == 0) flags |= WFE_FLAG_START;
        if (index + 1 == fragments) flags |= WFE_FLAG_END;
        memset(&header, 0, sizeof(header));
        header.magic = htonl(WFE_MAGIC);
        header.version = 2;
        header.flags = flags;
        header.header_bytes = htons((uint16_t)sizeof(header));
        header.stream_id = htonl(stream_id);
        header.packet_seq = htonl(packet_seq);
        header.fragment_index = htons(index);
        header.fragment_count = htons(fragments);
        header.sample_offset = htonl((uint32_t)(offset/4));
        header.total_samples = htonl((uint32_t)(total_bytes/4));
        header.adc_sample_index = host_to_be64(d->candidate_adc_index);
        header.stf_offset = (int32_t)htonl((uint32_t)d->stf_offset);
        header.ltf_offset = (int32_t)htonl((uint32_t)d->ltf_offset);
        header.stf_metric_bits = float_to_be(d->stf_metric);
        header.ltf_metric_bits = float_to_be(d->ltf_metric);
        header.payload_crc32 = htonl(crc32_bytes(payload + offset, bytes));
        memcpy(datagram, &header, sizeof(header));
        memcpy(datagram + sizeof(header), payload + offset, bytes);
        if (sendto(fd, datagram, sizeof(header) + bytes, 0,
                   (const struct sockaddr *)dest, sizeof(*dest)) < 0) {
            ++stats->udp_errors;
            return -1;
        }
        ++stats->datagrams_sent;
        /* Limit candidate microbursts on the 100-Mb/s USB Ethernet path.
         * The independent capture producer continues refilling while this
         * sender sleeps. Never change samples, order, CRC or packet rate. */
        if (index + 1 < fragments) {
            struct timespec pause = { .tv_sec = 0, .tv_nsec = 200000L };
            while (nanosleep(&pause, &pause) < 0 && errno == EINTR) {}
        }
    }
    ++stats->candidates_sent;
    return 0;
}

static bool expected_identity_matches(const struct options *opt,
                                      int encoding, int frame_bytes) {
    unsigned index;
    if (opt->expected_encoding < 0 || opt->expected_length_count == 0)
        return true;
    if (encoding != opt->expected_encoding) return false;
    for (index = 0; index < opt->expected_length_count; ++index)
        if (frame_bytes == (int)opt->expected_lengths[index]) return true;
    return false;
}

static void begin_cooldown(struct detector *d, size_t samples) {
    d->cooldown_remaining = samples;
}

static void process_buffer(struct detector *d, const struct iq16 *samples,
                           size_t count, uint64_t buffer_adc_index,
                           const struct options *opt, int data_fd,
                           const struct sockaddr_in *dest, uint32_t stream_id,
                           uint32_t *packet_seq, struct counters *stats) {
    size_t cursor = 0;
    while (cursor < count) {
        if (!d->capturing && d->cooldown_remaining > 0) {
            size_t available = count - cursor;
            size_t skip = d->cooldown_remaining < available ?
                d->cooldown_remaining : available;
            d->cooldown_remaining -= skip;
            stats->cooldown_samples_skipped += skip;
            cursor += skip;
            continue;
        }
        if (d->capturing) {
            size_t target = d->l_sig_ok ? d->candidate_target : LTF_CHECK_SAMPLES;
            size_t needed = target - d->candidate_count;
            size_t available = count - cursor;
            size_t take = needed < available ? needed : available;
            memcpy(d->candidate + d->candidate_count, samples + cursor,
                   take * sizeof(struct iq16));
            d->candidate_count += take;
            cursor += take;
            if (!d->ltf_ok && d->candidate_count >= LTF_CHECK_SAMPLES) {
                if (!confirm_ltf(d, opt->ltf_threshold)) {
                    ++stats->ltf_rejected;
                    detector_reset_search(d);
                    begin_cooldown(d, opt->reject_cooldown_samples);
                    continue;
                }
                d->ltf_ok = true;
                ++stats->ltf_passed;
                if (opt->expected_encoding >= 0 &&
                    opt->expected_length_count > 0) {
                    int decoded_encoding, decoded_length, decoded_ltf_start;
                    double gate_started=monotonic_seconds();
                    bool decoded = wifi_decode_l_sig(
                        d->candidate, d->candidate_count,
                        d->ltf_offset,
                        &decoded_encoding, &decoded_length, &decoded_ltf_start);
                    if (!decoded || !expected_identity_matches(
                            opt, decoded_encoding, decoded_length)) {
                        ++stats->l_sig_rejected;
                        detector_reset_search(d);
                        begin_cooldown(d, opt->reject_cooldown_samples);
                        continue;
                    }
                    static const unsigned dbps[8]={24,36,48,72,96,144,192,216};
                    unsigned nsym=(16+8*decoded_length+6+dbps[decoded_encoding]-1)/dbps[decoded_encoding];
                    d->candidate_target=(size_t)decoded_ltf_start+224+nsym*80+64; /* full RX-filter/channel tail guard */
                    if(d->candidate_target>d->candidate_capacity){
                        ++stats->l_sig_rejected;detector_reset_search(d);continue;
                    }
                    d->decoded_encoding=decoded_encoding;d->decoded_length=decoded_length;
                    d->lsig_us=(unsigned)((monotonic_seconds()-gate_started)*1e6);
                    d->ltf_offset = decoded_ltf_start;
                    d->l_sig_ok = true;
                    ++stats->l_sig_passed;
                }
            }
            if (d->ltf_ok && d->l_sig_ok && d->candidate_count >= d->candidate_target) {
                send_candidate(data_fd, dest, stream_id, (*packet_seq)++, d, stats);
                detector_reset_search(d);
                begin_cooldown(d, opt->cooldown_samples);
            }
            continue;
        }

        {
            size_t index = cursor;
            bool found = false;
            uint64_t absolute = buffer_adc_index + index;
            size_t alignment = (size_t)(absolute % STF_STRIDE);
            if (alignment) index += STF_STRIDE - alignment;
            for (; index < count; index += STF_STRIDE) {
                struct iq16 delayed;
                if (index >= STF_LAG) {
                    delayed = samples[index - STF_LAG];
                } else {
                    size_t needed = STF_LAG - index;
                    if (d->history_count < needed) continue;
                    delayed = d->history[d->history_count - needed];
                }
                if (update_stf(d, samples[index], delayed, opt, stats)) {
                    ++stats->stf_hits;
                    begin_candidate(d, samples, index, buffer_adc_index);
                    cursor = index + 1u;
                    found = true;
                    break;
                }
            }
            if (!found) cursor = count;
        }
    }
    update_buffer_history(d, samples, count);
}

static void send_telemetry(int fd, const struct sockaddr_in *dest,
                           uint32_t stream_id, uint32_t sequence,
                           float capture_rate_msps, struct counters *stats,
                           const struct detector *detector,
                           const struct options *opt) {
    uint8_t datagram[sizeof(struct wfe_header) + sizeof(struct wfe_telemetry)];
    struct wfe_header header;
    struct wfe_telemetry telemetry;
    memset(&header, 0, sizeof(header));
    memset(&telemetry, 0, sizeof(telemetry));
    telemetry.capture_rate_msps_bits = float_to_be(capture_rate_msps);
    telemetry.adc_samples = host_to_be64(stats->adc_samples);
    telemetry.refills = host_to_be64(stats->refills);
    telemetry.refill_errors = host_to_be64(stats->refill_errors);
    telemetry.overruns = host_to_be64(stats->overruns);
    telemetry.stf_hits = host_to_be64(stats->stf_hits);
    telemetry.ltf_passed = host_to_be64(stats->ltf_passed);
    telemetry.ltf_rejected = host_to_be64(stats->ltf_rejected);
    telemetry.udp_errors = host_to_be64(stats->udp_errors);
    telemetry.stf_power_rejected = host_to_be64(stats->stf_power_rejected);
    telemetry.stf_corr_rejected = host_to_be64(stats->stf_corr_rejected);
    telemetry.stf_noise_power_bits = float_to_be(
        (float)((double)detector->noise_power_sum_q8 /
                (256.0 * STF_WINDOW_POINTS)));
    telemetry.stf_window_power_bits = float_to_be(
        (float)((double)detector->window_power_sum / STF_WINDOW_POINTS));
    telemetry.stf_threshold_bits = float_to_be(
        (float)((double)opt->stf_threshold_q15 / 32768.0));
    telemetry.l_sig_passed = host_to_be64(stats->l_sig_passed);
    telemetry.l_sig_rejected = host_to_be64(stats->l_sig_rejected);
    telemetry.cooldown_samples_skipped = host_to_be64(
        stats->cooldown_samples_skipped);
    telemetry.expected_encoding = htonl(
        opt->expected_encoding >= 0 ? (uint32_t)opt->expected_encoding : UINT32_MAX);
    telemetry.expected_length_count = htonl(opt->expected_length_count);
    header.magic = htonl(WFE_MAGIC);
    header.version = WFE_VERSION;
    header.flags = WFE_FLAG_TELEMETRY;
    header.header_bytes = htons((uint16_t)sizeof(header));
    header.stream_id = htonl(stream_id);
    header.packet_seq = htonl(sequence);
    header.fragment_count = htons(1);
    header.payload_crc32 = htonl(crc32_bytes(
        (const uint8_t *)&telemetry, sizeof(telemetry)));
    memcpy(datagram, &header, sizeof(header));
    memcpy(datagram + sizeof(header), &telemetry, sizeof(telemetry));
    if (sendto(fd, datagram, sizeof(datagram), 0,
               (const struct sockaddr *)dest, sizeof(*dest)) < 0)
        ++stats->udp_errors;
}

static int write_attr_ll(struct iio_channel *channel, const char *name,
                         long long value) {
    int rc = iio_channel_attr_write_longlong(channel, name, value);
    if (rc < 0) dprintf(STDERR_FILENO, "[EDGE-RX] attr %s=%lld failed: %s\n",
                        name, value, strerror(-rc));
    return rc;
}

static void apply_gain(struct iio_channel *phy_rx, int gain_db) {
    iio_channel_attr_write(phy_rx, "gain_control_mode", "manual");
    write_attr_ll(phy_rx, "hardwaregain", gain_db);
}

static char *find_json_value(char *message, const char *name) {
    char *key = strstr(message + 9, name);
    return key ? strchr(key, ':') : NULL;
}

static void parse_expected_lengths(char *message, struct options *opt) {
    char *value = find_json_value(message, "expected_lengths");
    unsigned count = 0;
    if (!value || !(value = strchr(value, '['))) return;
    ++value;
    while (*value && *value != ']' && count < MAX_EXPECTED_LENGTHS) {
        char *end;
        long length;
        while (*value == ' ' || *value == ',') ++value;
        length = strtol(value, &end, 10);
        if (end == value || length <= 0 || length > 4095) break;
        opt->expected_lengths[count++] = (uint16_t)length;
        value = end;
    }
    opt->expected_length_count = count;
}

static void poll_control(int fd, struct iio_channel *phy_rx,
                         struct options *opt) {
    char message[512];
    ssize_t count;
    while ((count = recv(fd, message, sizeof(message) - 1, MSG_DONTWAIT)) > 0) {
        char *value, *end;
        message[count] = '\0';
        if (strncmp(message, "WFE1CTRL ", 9) != 0) continue;
        value = find_json_value(message, "rx_gain_db");
        if (value) {
            double gain = strtod(value + 1, &end);
            if (end != value + 1 && gain >= -10.0 && gain <= 73.0) {
                opt->gain_db = (int)lround(gain);
                apply_gain(phy_rx, opt->gain_db);
                printf("[EDGE-RX] control gain=%d dB\n", opt->gain_db);
            }
        }
        value = find_json_value(message, "expected_encoding");
        if (value) {
            long encoding = strtol(value + 1, &end, 10);
            if (end != value + 1 && encoding >= -1 && encoding <= 7)
                opt->expected_encoding = (int)encoding;
        }
        parse_expected_lengths(message, opt);
        value = find_json_value(message, "cooldown_samples");
        if (value) {
            unsigned long cooldown = strtoul(value + 1, &end, 10);
            if (end != value + 1 && cooldown <= 2000000ul)
                opt->cooldown_samples = (size_t)cooldown;
        }
        value = find_json_value(message, "reject_cooldown_samples");
        if (value) {
            unsigned long cooldown = strtoul(value + 1, &end, 10);
            if (end != value + 1 && cooldown <= 2000000ul)
                opt->reject_cooldown_samples = (size_t)cooldown;
        }
        if (opt->expected_encoding >= 0 && opt->expected_length_count > 0) {
            unsigned index;
            printf("[EDGE-RX] control filter encoding=%d lengths=",
                   opt->expected_encoding);
            for (index = 0; index < opt->expected_length_count; ++index)
                printf("%s%u", index ? "," : "", opt->expected_lengths[index]);
            printf(" accepted_cooldown=%zu reject_cooldown=%zu\n",
                   opt->cooldown_samples, opt->reject_cooldown_samples);
        }
    }
}

static void usage(const char *name) {
    dprintf(STDERR_FILENO,
        "Usage: %s [--dest IP] [--port N] [--control-port N] [--freq HZ] "
        "[--rate HZ] [--gain DB] [--channel 0|1] [--buffer N] "
        "[--candidate N] [--stf-threshold F] [--stf-power-ratio F] "
        "[--stf-plateau N] [--ltf-threshold F] [--cooldown N] "
        "[--reject-cooldown N] [--wait-control 0|1]\n", name);
}

static int parse_options(int argc, char **argv, struct options *o) {
    int i;
    *o = (struct options){
        .dest_host = "192.168.3.50",
        .data_port = 52001,
        .control_port = 52002,
        .frequency_hz = 2437000000ull,
        .sample_rate_hz = 20000000u,
        .bandwidth_hz = 20000000u,
        .gain_db = 30,
        .rf_channel = 0,
        .buffer_samples = 65536u,
        .candidate_samples = 16384u,
        .stf_threshold_q15 = 21299u,
        .stf_power_ratio_q8 = 2048u,
        .stf_plateau = 12u,
        .ltf_threshold = 0.70f,
        .expected_encoding = -1,
        .expected_length_count = 0,
        .cooldown_samples = 40000u,
        .reject_cooldown_samples = 4000u,
    };
    for (i = 1; i < argc; ++i) {
        if (i + 1 >= argc) return -1;
        if (!strcmp(argv[i], "--dest")) o->dest_host = argv[++i];
        else if (!strcmp(argv[i], "--port")) o->data_port = (uint16_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--control-port")) o->control_port = (uint16_t)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--freq")) o->frequency_hz = strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--rate")) o->sample_rate_hz = (uint32_t)strtoul(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--gain")) o->gain_db = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--channel")) o->rf_channel = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--buffer")) o->buffer_samples = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--candidate")) o->candidate_samples = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--stf-threshold")) o->stf_threshold_q15 = (unsigned)(atof(argv[++i]) * 32768.0);
        else if (!strcmp(argv[i], "--stf-power-ratio")) o->stf_power_ratio_q8 = (unsigned)(atof(argv[++i]) * 256.0);
        else if (!strcmp(argv[i], "--stf-plateau")) o->stf_plateau = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--ltf-threshold")) o->ltf_threshold = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--cooldown")) o->cooldown_samples = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--reject-cooldown")) o->reject_cooldown_samples = (size_t)strtoull(argv[++i], NULL, 10);
        else if (!strcmp(argv[i], "--wait-control")) o->wait_control = atoi(argv[++i]);
        else return -1;
    }
    return o->rf_channel <= 1 &&
           o->candidate_samples >= LTF_CHECK_SAMPLES &&
           o->stf_threshold_q15 > 0 && o->stf_threshold_q15 <= 32768u &&
           o->stf_power_ratio_q8 >= 256u ? 0 : -1;
}

int main(int argc, char **argv) {
    struct options opt;
    struct detector detector = {0};
    struct counters stats = {0};
    struct iio_context *ctx = NULL;
    struct iio_device *phy, *rxdev;
    struct iio_channel *phy_rx = NULL, *lo = NULL, *scan_i = NULL, *scan_q = NULL;
    struct iio_buffer *buffer = NULL;
    struct capture_queue capture = {0};
    struct capture_source source = {0};
    bool capture_started = false, capture_failed = false;
    struct sockaddr_in dest = {0}, control_addr = {0};
    int data_fd = -1, control_fd = -1, exit_code = 1;
    uint32_t stream_id = (uint32_t)time(NULL), packet_seq = 0;
    double report_time, report_samples = 0;
    char scan_i_name[16], scan_q_name[16], phy_rx_name[16];

    if (parse_options(argc, argv, &opt) < 0) { usage(argv[0]); return 2; }
    signal(SIGINT, on_signal); signal(SIGTERM, on_signal);
    detector.candidate_capacity = opt.candidate_samples;
    detector.candidate = calloc(opt.candidate_samples, sizeof(struct iq16));
    if (!detector.candidate) { perror("calloc"); goto cleanup; }

    control_fd = socket(AF_INET, SOCK_DGRAM, 0);
    if (control_fd < 0) { perror("socket"); goto cleanup; }
    dest.sin_family = AF_INET; dest.sin_port = htons(opt.data_port);
    if (inet_pton(AF_INET, opt.dest_host, &dest.sin_addr) != 1) {
        dprintf(STDERR_FILENO, "[EDGE-RX] invalid destination %s\n", opt.dest_host); goto cleanup;
    }
    control_addr.sin_family = AF_INET; control_addr.sin_port = htons(opt.control_port);
    control_addr.sin_addr.s_addr = htonl(INADDR_ANY);
    if (bind(control_fd, (struct sockaddr *)&control_addr, sizeof(control_addr)) < 0) {
        perror("control bind"); goto cleanup;
    }
    data_fd = control_fd;

    ctx = iio_create_local_context();
    if (!ctx) { dprintf(STDERR_FILENO, "[EDGE-RX] cannot create local IIO context\n"); goto cleanup; }
    phy = iio_context_find_device(ctx, "ad9361-phy");
    rxdev = iio_context_find_device(ctx, "cf-ad9361-lpc");
    if (!phy || !rxdev) { dprintf(STDERR_FILENO, "[EDGE-RX] AD9361 IIO devices not found\n"); goto cleanup; }
    snprintf(phy_rx_name, sizeof(phy_rx_name), "voltage%u", opt.rf_channel);
    snprintf(scan_i_name, sizeof(scan_i_name), "voltage%u", opt.rf_channel * 2u);
    snprintf(scan_q_name, sizeof(scan_q_name), "voltage%u", opt.rf_channel * 2u + 1u);
    phy_rx = iio_device_find_channel(phy, phy_rx_name, false);
    lo = iio_device_find_channel(phy, "altvoltage0", true);
    scan_i = iio_device_find_channel(rxdev, scan_i_name, false);
    scan_q = iio_device_find_channel(rxdev, scan_q_name, false);
    if (!phy_rx || !lo || !scan_i || !scan_q) {
        dprintf(STDERR_FILENO, "[EDGE-RX] requested RX channel is unavailable\n"); goto cleanup;
    }
    write_attr_ll(phy_rx, "rf_bandwidth", opt.bandwidth_hz);
    write_attr_ll(phy_rx, "sampling_frequency", opt.sample_rate_hz);
    write_attr_ll(lo, "frequency", (long long)opt.frequency_hz);
    apply_gain(phy_rx, opt.gain_db);
    /* First-header table construction must not block an active DMA stream. */
    wifi_lsig_initialize();
    iio_channel_enable(scan_i); iio_channel_enable(scan_q);
    /* Keep small refills for latency, with enough queued DMA buffers to cover
       short scheduler/decoder bursts. This does not certify clock continuity;
       host RF-slot checks remain mandatory. */
    if (iio_device_set_kernel_buffers_count(rxdev, 16) < 0) {
        dprintf(STDERR_FILENO, "[EDGE-RX] cannot configure RX DMA buffer queue\n");
        goto cleanup;
    }
    /* Host flowgraph construction retunes/calibrates the radio. Do not start
       DMA or classify those transients before its UDP receiver/filter exists. */
    if (opt.wait_control) {
        double deadline = monotonic_seconds() + 30.0;
        struct pollfd control = { .fd = control_fd, .events = POLLIN };
        printf("[EDGE-RX] waiting for host filter before enabling DMA\n");
        fflush(NULL);
        while (running) {
            poll_control(control_fd, phy_rx, &opt);
            if (opt.expected_encoding >= 0 && opt.expected_length_count > 0) break;
            if (monotonic_seconds() >= deadline) {
                dprintf(STDERR_FILENO, "[EDGE-RX] host filter handshake timed out\n");
                goto cleanup;
            }
            (void)poll(&control, 1, 100);
        }
        if (!running) goto cleanup;
        printf("[EDGE-RX] host filter ready; enabling DMA\n");
    }
    buffer = iio_device_create_buffer(rxdev, opt.buffer_samples, false);
    if (!buffer) { perror("iio_device_create_buffer"); goto cleanup; }

    detector_reset_search(&detector);
    report_time = monotonic_seconds();
    printf("[EDGE-RX] local IIO %.3f MS/s, dest=%s:%u, candidate=%zu, buffer=%zu\n",
           opt.sample_rate_hz / 1e6, opt.dest_host, opt.data_port,
           opt.candidate_samples, opt.buffer_samples);
    fflush(NULL);

    source.buffer = buffer; source.scan_i = scan_i; source.scan_q = scan_q;
    {
        int rc = capture_queue_start(&capture, 64, opt.buffer_samples,
                                     sizeof(struct iq16), refill_samples, &source);
        if (rc) {
            dprintf(STDERR_FILENO, "[EDGE-RX] capture thread failed: %s\n", strerror(rc));
            goto cleanup;
        }
        capture_started = true;
    }
    printf("[EDGE-RX] dedicated refill thread; sample queue=64 blocks (%.2f ms)\n",
           64000.0 * opt.buffer_samples / opt.sample_rate_hz);

    while (running) {
        struct capture_slot *slot = NULL;
        int ready = capture_queue_take(&capture, &slot);
        size_t queue_depth, queue_high_water;
        pthread_mutex_lock(&capture.mutex);
        stats.adc_samples = capture.samples;
        stats.refills = capture.refills;
        stats.refill_errors = capture.refill_errors;
        stats.overruns = capture.overflows;
        queue_depth = capture.count;
        queue_high_water = capture.high_water;
        pthread_mutex_unlock(&capture.mutex);
        if (ready < 0) {
            send_telemetry(data_fd, &dest, stream_id, packet_seq, 0.0f,
                           &stats, &detector, &opt);
            dprintf(STDERR_FILENO, "[EDGE-RX] capture continuity lost: %s; "
                    "queue_high_water=%zu/64; refusing to discard and continue\n",
                    strerror(-ready), queue_high_water);
            capture_failed = true;
            break;
        }
        if (!ready) continue;
        poll_control(control_fd, phy_rx, &opt);
        process_buffer(&detector, slot->samples, slot->count,
                       slot->first_sample, &opt, data_fd, &dest, stream_id,
                       &packet_seq, &stats);
        capture_queue_release(&capture);
        if (monotonic_seconds() - report_time >= 1.0) {
            double now = monotonic_seconds(), elapsed = now - report_time;
            uint64_t interval_samples = stats.adc_samples - (uint64_t)report_samples;
            float capture_rate_msps = (float)(interval_samples / elapsed / 1e6);
            send_telemetry(data_fd, &dest, stream_id, packet_seq,
                           capture_rate_msps, &stats, &detector, &opt);
            printf("[EDGE-RX] rate=%.3f MS/s refills=%llu refill_err=%llu overruns=%llu "
                   "stf=%llu ltf_ok=%llu ltf_reject=%llu lsig_ok=%llu lsig_reject=%llu "
                   "sent=%llu udp_err=%llu "
                   "stf_power_reject=%llu stf_corr_reject=%llu noise=%.1f power=%.1f "
                   "capture_queue=%zu capture_queue_high_water=%zu/64\n",
                   capture_rate_msps,
                   (unsigned long long)stats.refills,
                   (unsigned long long)stats.refill_errors,
                   (unsigned long long)stats.overruns,
                   (unsigned long long)stats.stf_hits,
                   (unsigned long long)stats.ltf_passed,
                   (unsigned long long)stats.ltf_rejected,
                   (unsigned long long)stats.l_sig_passed,
                   (unsigned long long)stats.l_sig_rejected,
                   (unsigned long long)stats.candidates_sent,
                   (unsigned long long)stats.udp_errors,
                   (unsigned long long)stats.stf_power_rejected,
                   (unsigned long long)stats.stf_corr_rejected,
                   (double)detector.noise_power_sum_q8 /
                       (256.0 * STF_WINDOW_POINTS),
                   (double)detector.window_power_sum / STF_WINDOW_POINTS,
                   queue_depth, queue_high_water);
            fflush(NULL); report_time = now; report_samples = (double)stats.adc_samples;
        }
    }
    exit_code = capture_failed ? 1 : 0;

cleanup:
    if (capture_started) {
        capture_queue_request_stop(&capture);
        iio_buffer_cancel(buffer);
        capture_queue_destroy(&capture);
    }
    if (buffer) iio_buffer_destroy(buffer);
    if (scan_i) iio_channel_disable(scan_i);
    if (scan_q) iio_channel_disable(scan_q);
    if (ctx) iio_context_destroy(ctx);
    if (data_fd >= 0 && data_fd != control_fd) close(data_fd);
    if (control_fd >= 0) close(control_fd);
    free(detector.candidate);
    return exit_code;
}
