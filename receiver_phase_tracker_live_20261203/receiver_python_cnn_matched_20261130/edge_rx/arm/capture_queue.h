#ifndef EDGE_CAPTURE_QUEUE_H
#define EDGE_CAPTURE_QUEUE_H

/* One producer owns refill; one consumer owns detection and transmission.
 * A leased slot remains occupied until release. Full/error is fatal: never
 * discard samples and continue with a misleading contiguous sample index. */
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <time.h>
#include <sys/types.h>

struct capture_slot {
    void *samples;
    size_t count;
    uint64_t first_sample;
};

typedef ssize_t (*capture_read_fn)(void *, void *, size_t);

struct capture_queue {
    pthread_mutex_t mutex;
    pthread_cond_t ready;
    pthread_t thread;
    struct capture_slot *slots;
    void *storage, *source;
    capture_read_fn read_samples;
    size_t capacity, block_samples, head, tail, count, high_water;
    uint64_t samples, refills, refill_errors, overflows;
    int failure, stop;
};

static void *capture_produce(void *context) {
    struct capture_queue *q = context;
    for (;;) {
        struct capture_slot *slot;
        ssize_t count;
        pthread_mutex_lock(&q->mutex);
        if (q->stop) { pthread_mutex_unlock(&q->mutex); break; }
        if (q->count == q->capacity) {
            q->failure = ENOBUFS;
            ++q->overflows;
            pthread_cond_signal(&q->ready);
            pthread_mutex_unlock(&q->mutex);
            break;
        }
        slot = &q->slots[q->head];
        pthread_mutex_unlock(&q->mutex);
        count = q->read_samples(q->source, slot->samples, q->block_samples);
        pthread_mutex_lock(&q->mutex);
        if (q->stop) { pthread_mutex_unlock(&q->mutex); break; }
        if (count <= 0 || (size_t)count > q->block_samples) {
            q->failure = count < 0 ? (int)-count : EIO;
            ++q->refill_errors;
            if (q->failure == EPIPE || q->failure == EOVERFLOW) ++q->overflows;
            pthread_cond_signal(&q->ready);
            pthread_mutex_unlock(&q->mutex);
            break;
        }
        slot->count = (size_t)count;
        slot->first_sample = q->samples;
        q->samples += (size_t)count;
        ++q->refills;
        q->head = (q->head + 1) % q->capacity;
        if (++q->count > q->high_water) q->high_water = q->count;
        pthread_cond_signal(&q->ready);
        pthread_mutex_unlock(&q->mutex);
    }
    return NULL;
}

static int capture_queue_start(struct capture_queue *q, size_t capacity,
                               size_t block_samples, size_t sample_bytes,
                               capture_read_fn reader, void *source) {
    int rc;
    q->capacity = capacity;
    q->block_samples = block_samples;
    q->read_samples = reader;
    q->source = source;
    if (!capacity || !block_samples || !sample_bytes ||
            block_samples > SIZE_MAX / sample_bytes / capacity) return EINVAL;
    q->slots = calloc(capacity, sizeof(*q->slots));
    q->storage = calloc(capacity * block_samples, sample_bytes);
    if (!q->slots || !q->storage) {
        free(q->slots); free(q->storage); return ENOMEM;
    }
    for (size_t i = 0; i < capacity; ++i)
        q->slots[i].samples = (char *)q->storage + i * block_samples * sample_bytes;
    rc = pthread_mutex_init(&q->mutex, NULL);
    if (rc) goto free_storage;
    rc = pthread_cond_init(&q->ready, NULL);
    if (rc) goto free_mutex;
    rc = pthread_create(&q->thread, NULL, capture_produce, q);
    if (!rc) return 0;
    pthread_cond_destroy(&q->ready);
free_mutex:
    pthread_mutex_destroy(&q->mutex);
free_storage:
    free(q->slots); free(q->storage);
    return rc;
}

/* 1 = lease acquired; 0 = bounded wait expired; negative = fatal error. */
static int capture_queue_take(struct capture_queue *q, struct capture_slot **slot) {
    struct timespec deadline;
    int result = 0;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_nsec += 100000000L;
    if (deadline.tv_nsec >= 1000000000L) {
        ++deadline.tv_sec; deadline.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&q->mutex);
    while (!q->count && !q->failure && !q->stop) {
        int rc = pthread_cond_timedwait(&q->ready, &q->mutex, &deadline);
        if (rc == ETIMEDOUT) break;
        if (rc) { q->failure = rc; break; }
    }
    if (q->failure) result = -q->failure;
    else if (q->count) { *slot = &q->slots[q->tail]; result = 1; }
    pthread_mutex_unlock(&q->mutex);
    return result;
}

static void capture_queue_release(struct capture_queue *q) {
    pthread_mutex_lock(&q->mutex);
    q->tail = (q->tail + 1) % q->capacity;
    --q->count;
    pthread_mutex_unlock(&q->mutex);
}

/* Caller sets stop, cancels a blocked device read, then joins this thread. */
static void capture_queue_request_stop(struct capture_queue *q) {
    pthread_mutex_lock(&q->mutex);
    q->stop = 1;
    pthread_cond_signal(&q->ready);
    pthread_mutex_unlock(&q->mutex);
}

static void capture_queue_destroy(struct capture_queue *q) {
    pthread_join(q->thread, NULL);
    pthread_cond_destroy(&q->ready);
    pthread_mutex_destroy(&q->mutex);
    free(q->slots); free(q->storage);
}
#endif
