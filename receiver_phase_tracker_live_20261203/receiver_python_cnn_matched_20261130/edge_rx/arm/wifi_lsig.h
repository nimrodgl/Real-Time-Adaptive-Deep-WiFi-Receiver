#ifndef WIFI_EDGE_LSIG_H
#define WIFI_EDGE_LSIG_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct iq16 {
    int16_t i;
    int16_t q;
};

/* Prepare immutable FFT/reference tables before enabling continuous RX DMA. */
void wifi_lsig_initialize(void);

/* Decode the legacy SIGNAL field directly from a time-domain candidate. */
bool wifi_decode_l_sig(const struct iq16 *samples, size_t count,
                       int ltf_hint, int *encoding, int *frame_bytes,
                       int *ltf_start);

#endif
