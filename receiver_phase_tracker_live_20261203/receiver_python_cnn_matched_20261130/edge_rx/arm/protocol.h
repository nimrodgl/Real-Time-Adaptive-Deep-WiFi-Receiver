#ifndef WIFI_EDGE_PROTOCOL_H
#define WIFI_EDGE_PROTOCOL_H

#include <stdint.h>

#define WFE_MAGIC 0x57464531u
#define WFE_VERSION 1u
#define WFE_FLAG_START (1u << 0)
#define WFE_FLAG_END (1u << 1)
#define WFE_FLAG_STF_OK (1u << 2)
#define WFE_FLAG_LTF_OK (1u << 3)
#define WFE_FLAG_TELEMETRY (1u << 4)
#define WFE_FLAG_LSIG_OK (1u << 5)
#define WFE_FLAG_ARM_DSP (1u << 6)
#define WFE_UDP_PAYLOAD_BYTES 1344u

#pragma pack(push, 1)
struct wfe_header {
    uint32_t magic;
    uint8_t version;
    uint8_t flags;
    uint16_t header_bytes;
    uint32_t stream_id;
    uint32_t packet_seq;
    uint16_t fragment_index;
    uint16_t fragment_count;
    uint32_t sample_offset;
    uint32_t total_samples;
    uint64_t adc_sample_index;
    int32_t stf_offset;
    int32_t ltf_offset;
    uint32_t stf_metric_bits;
    uint32_t ltf_metric_bits;
    uint32_t payload_crc32;
};

struct arm_dsp_info {
    uint32_t magic;uint16_t version,info_bytes;
    uint32_t encoding,frame_bytes,symbol_count,nfft,flags,profile,seed;
    uint32_t sigma_bits,cfo_bits,speed_bits;
    uint32_t channel_revision,reference_iq_samples,ltf_start,sample_rate,lsig_us,fft_us,channel_quantum,channel_node;
};

struct wfe_telemetry {
    uint32_t capture_rate_msps_bits;
    uint64_t adc_samples;
    uint64_t refills;
    uint64_t refill_errors;
    uint64_t overruns;
    uint64_t stf_hits;
    uint64_t ltf_passed;
    uint64_t ltf_rejected;
    uint64_t udp_errors;
    uint64_t stf_power_rejected;
    uint64_t stf_corr_rejected;
    uint32_t stf_noise_power_bits;
    uint32_t stf_window_power_bits;
    uint32_t stf_threshold_bits;
    uint64_t l_sig_passed;
    uint64_t l_sig_rejected;
    uint64_t cooldown_samples_skipped;
    uint32_t expected_encoding;
    uint32_t expected_length_count;
};
#pragma pack(pop)

#endif
