/*
 * Copyright 2020 Google
 * SPDX-License-Identifier: MIT
 */
#include "AddressSpaceStream.h"

#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#ifdef __x86_64__
#include <emmintrin.h>
#endif

#include "VirtGpu.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/perf/cpu_trace.h"

static const size_t kReadSize = 512 * 1024;
static const size_t kWriteOffset = kReadSize;

AddressSpaceStream::AddressSpaceStream(address_space_handle_t handle, uint32_t version,
                                       struct asg_context context, uint64_t ringOffset,
                                       uint64_t writeBufferOffset, struct address_space_ops ops)
    : IOStream(context.ring_config->flush_interval),
      m_ops(ops),
      m_tmpBuf(0),
      m_tmpBufSize(0),
      m_tmpBufXferSize(0),
      m_usingTmpBuf(0),
      m_readBuf(0),
      m_read(0),
      m_readLeft(0),
      m_handle(handle),
      m_version(version),
      m_context(context),
      m_ringOffset(ringOffset),
      m_writeBufferOffset(writeBufferOffset),
      m_writeBufferSize(context.ring_config->buffer_size),
      m_writeBufferMask(m_writeBufferSize - 1),
      m_buf((unsigned char*)context.buffer),
      m_writeStart(m_buf),
      m_writeStep(context.ring_config->flush_interval),
      m_notifs(0),
      m_written(0),
      m_backoffIters(0),
      m_backoffFactor(50),
      m_backoffStartNs(0),
      m_ringStorageSize(sizeof(struct asg_ring_storage) + m_writeBufferSize) {
    // We'll use this in the future, but at the moment,
    // it's a potential compile Werror.
    (void)m_ringStorageSize;
    (void)m_version;
}

AddressSpaceStream::~AddressSpaceStream() {
    flush();
    ensureType3Finished();
    ensureType1Finished();

    if (!m_mapping) {
        m_ops.unmap(m_context.to_host, sizeof(struct asg_ring_storage));
        m_ops.unmap(m_context.buffer, m_writeBufferSize);
        m_ops.unclaim_shared(m_handle, m_ringOffset);
        m_ops.unclaim_shared(m_handle, m_writeBufferOffset);
    }

    m_ops.close(m_handle);
    if (m_readBuf) free(m_readBuf);
    if (m_tmpBuf) free(m_tmpBuf);
}

size_t AddressSpaceStream::idealAllocSize(size_t len) {
    if (len > m_writeStep) return len;
    return m_writeStep;
}

void* AddressSpaceStream::allocBuffer(size_t minSize) {
    MESA_TRACE_SCOPE("allocBuffer");
    ensureType3Finished();

    if (!m_readBuf) {
        m_readBuf = (unsigned char*)malloc(kReadSize);
    }

    size_t allocSize = (m_writeStep < minSize ? minSize : m_writeStep);

    if (m_writeStep < allocSize) {
        if (!m_tmpBuf) {
            m_tmpBufSize = allocSize * 2;
            m_tmpBuf = (unsigned char*)malloc(m_tmpBufSize);
        }

        if (m_tmpBufSize < allocSize) {
            m_tmpBufSize = allocSize * 2;
            m_tmpBuf = (unsigned char*)realloc(m_tmpBuf, m_tmpBufSize);
        }

        if (!m_usingTmpBuf) {
            flush();
        }

        m_usingTmpBuf = true;
        m_tmpBufXferSize = allocSize;
        return m_tmpBuf;
    } else {
        if (m_usingTmpBuf) {
            writeFullyLarge(m_tmpBuf, m_tmpBufXferSize);
            m_usingTmpBuf = false;
            m_tmpBufXferSize = 0;
        }

        return m_writeStart;
    }
}

int AddressSpaceStream::commitBuffer(size_t size) {
    if (size == 0) return 0;

    if (m_usingTmpBuf) {
        int res = writeFullyLarge(m_tmpBuf, size);
        m_tmpBufXferSize = 0;
        m_usingTmpBuf = false;
        return res;
    } else {
        int res = type1Write(m_writeStart - m_buf, size);
        advanceWrite();
        return res;
    }
}

const unsigned char* AddressSpaceStream::readFully(void* ptr, size_t totalReadSize) {
    unsigned char* userReadBuf = static_cast<unsigned char*>(ptr);

    if (!userReadBuf) {
        if (totalReadSize > 0) {
            mesa_loge(
                "AddressSpaceStream::commitBufferAndReadFully failed, userReadBuf=NULL, "
                "totalReadSize %zu, lethal"
                " error, exiting.",
                totalReadSize);
            abort();
        }
        return nullptr;
    }

    // Advance buffered read if not yet consumed.
    size_t remaining = totalReadSize;
    size_t bufferedReadSize = m_readLeft < remaining ? m_readLeft : remaining;

    if (bufferedReadSize) {
        memcpy(userReadBuf, m_readBuf + (m_read - m_readLeft), bufferedReadSize);
        remaining -= bufferedReadSize;
        m_readLeft -= bufferedReadSize;
    }

    if (!remaining) return userReadBuf;

    // Read up to kReadSize bytes if all buffered read has been consumed.
    size_t maxRead = m_readLeft ? 0 : kReadSize;
    ssize_t actual = 0;

    if (maxRead) {
        actual = speculativeRead(m_readBuf, maxRead);

        // Updated buffered read size.
        if (actual > 0) {
            m_read = m_readLeft = actual;
        }

        if (actual <= 0) {
            mesa_logd("%s: end of pipe", __FUNCTION__);
            return NULL;
        }
    }

    // Consume buffered read and read more if necessary.
    while (remaining) {
        bufferedReadSize = m_readLeft < remaining ? m_readLeft : remaining;
        if (bufferedReadSize) {
            memcpy(userReadBuf + (totalReadSize - remaining), m_readBuf + (m_read - m_readLeft),
                   bufferedReadSize);
            remaining -= bufferedReadSize;
            m_readLeft -= bufferedReadSize;
            continue;
        }

        actual = speculativeRead(m_readBuf, kReadSize);

        if (actual <= 0) {
            mesa_logd("%s: Failed reading from pipe: %d", __FUNCTION__, errno);
            return NULL;
        }

        if (actual > 0) {
            m_read = m_readLeft = actual;
            continue;
        }
    }

    resetBackoff();
    return userReadBuf;
}

const unsigned char* AddressSpaceStream::read(void* buf, size_t* inout_len) {
    unsigned char* dst = (unsigned char*)buf;
    size_t wanted = *inout_len;
    ssize_t actual = speculativeRead(dst, wanted);

    if (actual >= 0) {
        *inout_len = actual;
    } else {
        return nullptr;
    }

    return (const unsigned char*)dst;
}

int AddressSpaceStream::writeFully(const void* buf, size_t size) {
    if (size == 0) {
        return 0;
    }
    if (!m_usingTmpBuf && size <= m_writeStep) {
        unsigned char* dst = alloc(size);
        if (!dst) {
            return -1;
        }
        memcpy(dst, buf, size);
        return 0;
    }
    if (flush() < 0) {
        return -1;
    }
    return writeFullyLarge(buf, size);
}

int AddressSpaceStream::writeFullyLarge(const void* buf, size_t size) {
    MESA_TRACE_SCOPE("writeFully");
    if (size == 0) {
        return 0;
    }
    ensureType3Finished();
    ensureType1Finished();
    if (isInError() || isHostExited()) {
        return -1;
    }

    __atomic_store_n(&m_context.ring_config->transfer_size, static_cast<uint32_t>(size),
                     __ATOMIC_RELEASE);
    __atomic_store_n(&m_context.ring_config->transfer_mode, 3, __ATOMIC_RELEASE);

    size_t sent = 0;
    size_t preferredChunkSize = m_writeBufferSize / 2;
    size_t chunkSize = size < preferredChunkSize ? size : preferredChunkSize;
    const uint8_t* bufferBytes = (const uint8_t*)buf;

    while (sent < size) {
        size_t remaining = size - sent;
        size_t sendThisTime = remaining < chunkSize ? remaining : chunkSize;

        long sentChunks = ring_buffer_view_write(m_context.to_host_large_xfer.ring,
                                                 &m_context.to_host_large_xfer.view,
                                                 bufferBytes + sent, sendThisTime, 1);

        maybeNotifyHost();

        if (sentChunks == 0) {
            if (isInError() || isHostExited()) {
                return -1;
            }
            backoffWait([this, sendThisTime]() {
                return ring_buffer_view_can_write(m_context.to_host_large_xfer.ring,
                                                  &m_context.to_host_large_xfer.view,
                                                  static_cast<uint32_t>(sendThisTime));
            });
            continue;
        }

        sent += sentChunks * sendThisTime;
        resetBackoff();

        if (isInError() || isHostExited()) {
            return -1;
        }
    }

    maybeNotifyHost();
    ensureType3Finished();

    resetBackoff();
    __atomic_store_n(&m_context.ring_config->transfer_mode, 1, __ATOMIC_RELEASE);
    m_written += size;

    float mb = (float)m_written / 1048576.0f;
    if (mb > 100.0f) {
        mesa_logd("%s: %f mb in %d notifs. %f mb/notif\n", __func__, mb, m_notifs,
                  m_notifs ? mb / (float)m_notifs : 0.0f);
        m_notifs = 0;
        m_written = 0;
    }
    return 0;
}

int AddressSpaceStream::writeFullyAsync(const void* buf, size_t size) {
    MESA_TRACE_SCOPE("writeFullyAsync");
    if (size == 0) {
        return 0;
    }
    if (!m_usingTmpBuf && size <= m_writeStep) {
        unsigned char* dst = alloc(size);
        if (!dst) {
            return -1;
        }
        memcpy(dst, buf, size);
        // Commit immediately so callers that invoke writeFullyAsync() without a
        // trailing flush() (e.g. vkQueueFlushCommandsGOOGLE) cannot strand packets
        // in IOStream's local buffer and deadlock cross-thread seqno ordering.
        return flush() < 0 ? -1 : 0;
    }
    if (flush() < 0) {
        return -1;
    }
    ensureType3Finished();
    ensureType1Finished();
    if (isInError() || isHostExited()) {
        return -1;
    }

    __atomic_store_n(&m_context.ring_config->transfer_size, static_cast<uint32_t>(size),
                     __ATOMIC_RELEASE);
    __atomic_store_n(&m_context.ring_config->transfer_mode, 3, __ATOMIC_RELEASE);

    size_t sent = 0;
    size_t preferredChunkSize = m_writeBufferSize / 2;
    size_t chunkSize = size < preferredChunkSize ? size : preferredChunkSize;
    const uint8_t* bufferBytes = (const uint8_t*)buf;

    while (sent < size) {
        size_t remaining = size - sent;
        size_t sendThisTime = remaining < chunkSize ? remaining : chunkSize;

        long sentChunks = ring_buffer_view_write(m_context.to_host_large_xfer.ring,
                                                 &m_context.to_host_large_xfer.view,
                                                 bufferBytes + sent, sendThisTime, 1);

        maybeNotifyHost();

        if (sentChunks == 0) {
            if (isInError() || isHostExited()) {
                return -1;
            }
            backoffWait([this, sendThisTime]() {
                return ring_buffer_view_can_write(m_context.to_host_large_xfer.ring,
                                                  &m_context.to_host_large_xfer.view,
                                                  static_cast<uint32_t>(sendThisTime));
            });
            continue;
        }

        sent += sentChunks * sendThisTime;
        resetBackoff();

        if (isInError() || isHostExited()) {
            return -1;
        }
    }

    maybeNotifyHost();

    resetBackoff();
    __atomic_store_n(&m_context.ring_config->transfer_mode, 1, __ATOMIC_RELEASE);
    m_written += size;

    float mb = (float)m_written / 1048576.0f;
    if (mb > 100.0f) {
        mesa_logd("%s: %f mb in %d notifs. %f mb/notif\n", __func__, mb, m_notifs,
                  m_notifs ? mb / (float)m_notifs : 0.0f);
        m_notifs = 0;
        m_written = 0;
    }
    return 0;
}

const unsigned char* AddressSpaceStream::commitBufferAndReadFully(size_t writeSize,
                                                                  void* userReadBufPtr,
                                                                  size_t totalReadSize) {
    if (m_usingTmpBuf) {
        int res = writeFullyLarge(m_tmpBuf, writeSize);
        m_usingTmpBuf = false;
        m_tmpBufXferSize = 0;
        if (res < 0) return nullptr;
        return readFully(userReadBufPtr, totalReadSize);
    } else {
        if (commitBuffer(writeSize) < 0) return nullptr;
        return readFully(userReadBufPtr, totalReadSize);
    }
}

bool AddressSpaceStream::isInError() const {
    return 1 == __atomic_load_n(&m_context.ring_config->in_error, __ATOMIC_ACQUIRE);
}

bool AddressSpaceStream::isHostExited() const {
    const uint32_t state = __atomic_load_n(m_context.host_state, __ATOMIC_ACQUIRE);
    return state == ASG_HOST_STATE_EXIT || state == ASG_HOST_STATE_ERROR;
}

void AddressSpaceStream::maybeNotifyHost() {
    // Dekker SEQ_CST pair with RingStream::readRaw() NEED_NOTIFY store:
    // read-only check keeps the shared cache line clean on the fast path, then
    // atomically claims NEED_NOTIFY -> CAN_CONSUME to send at most one ping.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    if (__atomic_load_n(m_context.host_state, __ATOMIC_ACQUIRE) != ASG_HOST_STATE_NEED_NOTIFY) {
        return;
    }
    asg_host_state expected = ASG_HOST_STATE_NEED_NOTIFY;
    if (__atomic_compare_exchange_n(m_context.host_state, &expected, ASG_HOST_STATE_CAN_CONSUME,
                                    false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        notifyAvailable();
    }
}

ssize_t AddressSpaceStream::speculativeRead(unsigned char* readBuffer, size_t trySize) {
    if (flush() < 0) {
        return -1;
    }
    ensureType3Finished();
    ensureType1Finished();

    size_t actuallyRead = 0;

    while (!actuallyRead) {
        if (isInError() || isHostExited()) {
            return -1;
        }

        uint32_t readAvail = ring_buffer_available_read(m_context.from_host_large_xfer.ring,
                                                        &m_context.from_host_large_xfer.view);

        if (!readAvail) {
            maybeNotifyHost();
            backoffWait([this]() {
                return ring_buffer_available_read(m_context.from_host_large_xfer.ring,
                                                  &m_context.from_host_large_xfer.view) > 0;
            });
            continue;
        }

        uint32_t toRead = readAvail > trySize ? trySize : readAvail;

        long stepsRead =
            ring_buffer_view_read(m_context.from_host_large_xfer.ring,
                                  &m_context.from_host_large_xfer.view, readBuffer, toRead, 1);

        actuallyRead += stepsRead * toRead;
        resetBackoff();

        if (isInError() || isHostExited()) {
            return -1;
        }
    }

    resetBackoff();
    return actuallyRead;
}

void AddressSpaceStream::notifyAvailable() {
    MESA_TRACE_SCOPE("PING");
    struct address_space_ping request;
    request.metadata = ASG_NOTIFY_AVAILABLE;
    request.resourceId = m_resourceId;
    m_ops.ping(m_handle, &request);
    ++m_notifs;
}

uint32_t AddressSpaceStream::getRelativeBufferPos(uint32_t pos) { return pos & m_writeBufferMask; }

void AddressSpaceStream::advanceWrite() {
    m_writeStart += m_writeStep;

    if (m_writeStart == m_buf + m_writeBufferSize) {
        m_writeStart = m_buf;
    }
}

void AddressSpaceStream::ensureConsumerFinishing() {
    uint32_t currAvailRead = ring_buffer_available_read(m_context.to_host, 0);

    while (currAvailRead) {
        if (isInError() || isHostExited()) {
            break;
        }
        maybeNotifyHost();
        backoffWait([this, currAvailRead]() {
            return ring_buffer_available_read(m_context.to_host, 0) != currAvailRead;
        });
        uint32_t nextAvailRead = ring_buffer_available_read(m_context.to_host, 0);

        if (nextAvailRead != currAvailRead) {
            break;
        }
    }
    resetBackoff();
}

void AddressSpaceStream::ensureType1Finished() {
    MESA_TRACE_SCOPE("ensureType1Finished");

    uint32_t currAvailRead = ring_buffer_available_read(m_context.to_host, 0);

    while (currAvailRead) {
        if (isInError() || isHostExited()) {
            return;
        }
        maybeNotifyHost();
        backoffWait([this]() { return ring_buffer_available_read(m_context.to_host, 0) == 0; });
        currAvailRead = ring_buffer_available_read(m_context.to_host, 0);
    }
    resetBackoff();
}

void AddressSpaceStream::ensureType3Finished() {
    MESA_TRACE_SCOPE("ensureType3Finished");
    uint32_t availReadLarge = ring_buffer_available_read(m_context.to_host_large_xfer.ring,
                                                         &m_context.to_host_large_xfer.view);
    while (availReadLarge) {
        if (isInError() || isHostExited()) {
            return;
        }
        maybeNotifyHost();
        backoffWait([this]() {
            return ring_buffer_available_read(m_context.to_host_large_xfer.ring,
                                              &m_context.to_host_large_xfer.view) == 0;
        });
        availReadLarge = ring_buffer_available_read(m_context.to_host_large_xfer.ring,
                                                    &m_context.to_host_large_xfer.view);
    }
    resetBackoff();
}

int AddressSpaceStream::type1Write(uint32_t bufferOffset, size_t size) {
    MESA_TRACE_SCOPE("type1Write");

    ensureType3Finished();

    size_t sent = 0;
    size_t sizeForRing = sizeof(struct asg_type1_xfer);

    struct asg_type1_xfer xfer = {
        bufferOffset,
        (uint32_t)size,
    };

    uint8_t* writeBufferBytes = (uint8_t*)(&xfer);

    uint32_t maxOutstanding = 1;
    uint32_t maxSteps = m_writeBufferSize / m_writeStep;

    if (maxSteps > 1) maxOutstanding = maxSteps - 1;

    uint32_t ringAvailReadNow = ring_buffer_available_read(m_context.to_host, 0);

    while (ringAvailReadNow >= maxOutstanding * sizeForRing) {
        if (isInError() || isHostExited()) {
            return -1;
        }
        maybeNotifyHost();
        backoffWait([this, maxOutstanding, sizeForRing]() {
            return ring_buffer_available_read(m_context.to_host, 0) < maxOutstanding * sizeForRing;
        });
        ringAvailReadNow = ring_buffer_available_read(m_context.to_host, 0);
    }
    resetBackoff();

    while (sent < sizeForRing) {
        long sentChunks =
            ring_buffer_write(m_context.to_host, writeBufferBytes + sent, sizeForRing - sent, 1);

        maybeNotifyHost();

        if (sentChunks == 0) {
            if (isInError() || isHostExited()) {
                return -1;
            }
            backoffWait([this, need = static_cast<uint32_t>(sizeForRing - sent)]() {
                return ring_buffer_can_write(m_context.to_host, need);
            });
            continue;
        }

        sent += sentChunks * (sizeForRing - sent);
        resetBackoff();

        if (isInError() || isHostExited()) {
            return -1;
        }
    }

    maybeNotifyHost();

    m_written += size;

    float mb = (float)m_written / 1048576.0f;
    if (mb > 100.0f) {
        mesa_logd("%s: %f mb in %d notifs. %f mb/notif\n", __func__, mb, m_notifs,
                  m_notifs ? mb / (float)m_notifs : 0.0f);
        m_notifs = 0;
        m_written = 0;
    }

    resetBackoff();
    return 0;
}

template <typename Pred>
void AddressSpaceStream::blockForHost(Pred&& isReady) {
    if (m_blob) {
        // Dekker SEQ_CST handshake paired with RingStream::maybeNotifyGuest():
        // publish NEED_NOTIFY before rechecking the shared ring condition.
        __atomic_store_n(m_context.guest_state, ASG_GUEST_STATE_NEED_NOTIFY, __ATOMIC_SEQ_CST);
        if (isReady() || isInError() || isHostExited()) {
            __atomic_store_n(m_context.guest_state, ASG_GUEST_STATE_ACTIVE, __ATOMIC_RELEASE);
            return;
        }
        maybeNotifyHost();
        const int rc = m_blob->waitAsgEvent();
        __atomic_store_n(m_context.guest_state, ASG_GUEST_STATE_ACTIVE, __ATOMIC_RELEASE);
        if (rc == 0) {
            return;
        }
    }
    static constexpr uint64_t kMaxSleepUs = 1000;
    usleep(static_cast<useconds_t>(m_backoffFactor));
    if ((m_backoffIters & 3U) == 0 && m_backoffFactor < kMaxSleepUs) {
        m_backoffFactor <<= 1;
        if (m_backoffFactor > kMaxSleepUs) m_backoffFactor = kMaxSleepUs;
    }
}

template <typename Pred>
void AddressSpaceStream::backoffWait(Pred&& isReady) {
    static constexpr uint64_t kSpinPauseIters = 64;
    // Spin briefly across fast synchronous host replies (<500 us) to avoid
    // syscalls and EAS big-core drops on short GLES/Vk frames, then block on
    // the persistent host-signaled ASG eventfd instead of polling with usleep(50).
    static constexpr uint64_t kUserspaceSpinBudgetNs = 500000ULL;
    ++m_backoffIters;

    if (m_backoffStartNs == UINT64_MAX) {
        blockForHost(isReady);
        return;
    }

    if (m_backoffIters <= kSpinPauseIters) {
#ifdef __x86_64__
        _mm_pause();
#elif defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#endif
        return;
    }

    if (m_backoffStartNs == 0) {
        struct timespec ts = {};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        m_backoffStartNs =
            static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
    } else if ((m_backoffIters & 31U) == 0) {
        struct timespec ts = {};
        clock_gettime(CLOCK_MONOTONIC, &ts);
        const uint64_t nowNs =
            static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
        if (nowNs >= m_backoffStartNs && (nowNs - m_backoffStartNs) >= kUserspaceSpinBudgetNs) {
            m_backoffStartNs = UINT64_MAX;
            blockForHost(isReady);
            return;
        }
    }
#ifdef __x86_64__
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield" ::: "memory");
#endif
}

void AddressSpaceStream::resetBackoff() {
    m_backoffIters = 0;
    m_backoffFactor = 50;
    m_backoffStartNs = 0;
}
