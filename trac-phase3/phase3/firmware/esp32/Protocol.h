#pragma once
#include <stdint.h>
#include <string.h>

// Little-endian bench protocol. No GPIO or motor enable in this build.
#pragma pack(push, 1)
struct Packet {
    uint8_t version, kind;
    uint32_t session, seq, token, decision;
    int16_t linear, angular;
    uint16_t lease, flags;
    uint32_t crc;
};
#pragma pack(pop)
static_assert(sizeof(Packet) == 30, "UART packet size");

inline uint32_t checksum(const Packet &p) {
    const uint8_t *data = reinterpret_cast<const uint8_t *>(&p);
    uint32_t c = 0xffffffffu;
    for (unsigned i = 0; i < sizeof(Packet) - 4; ++i) {
        c ^= data[i];
        for (int b = 0; b < 8; ++b)
            c = (c >> 1) ^ ((c & 1) ? 0xedb88320u : 0u);
    }
    return ~c;
}

inline bool parseLine(const char *line, Packet &p) {
    uint8_t *out = reinterpret_cast<uint8_t *>(&p);
    for (int i = 0; i < 60; ++i) {
        char c = line[i];
        int n = c >= '0' && c <= '9' ? c-'0' : c >= 'a' && c <= 'f' ? c-'a'+10 : -1;
        if (n < 0) return false;
        if (i & 1) out[i/2] |= n;
        else out[i/2] = n << 4;
    }
    return checksum(p) == p.crc;
}

inline void encodeLine(Packet &p, char *line) {
    const char *hex = "0123456789abcdef";
    p.crc = checksum(p);
    const uint8_t *data = reinterpret_cast<const uint8_t *>(&p);
    for (int i = 0; i < 30; ++i) {
        line[2*i] = hex[data[i] >> 4];
        line[2*i+1] = hex[data[i] & 15];
    }
    line[60] = '\n';
    line[61] = 0;
}

struct Receiver {
    uint32_t session = 0, seq = 0, token = 0, issued = 0, grant = 0, lastDecision = 0;
    uint16_t lease = 0, flags = 1;
    int16_t linear = 0, angular = 0;
    bool armed = false;

    void stop() {
        linear = angular = 0;
        lease = 0;
    }

    void invalidate() {
        stop();
        session = 0;
        armed = false;
    }

    void inhibit(uint16_t reason) {
        flags |= reason;  // E-stop, fault or IR inhibit stays latched until reset.
        invalidate();
    }

    void tick(uint32_t now) {
        if (session && (now - issued >= 150 || (lease && now - grant >= lease)))
            invalidate();
    }

    bool accept(Packet &p, uint32_t now, uint32_t challenge) {
        tick(now);
        bool ok = p.version == 1 && p.session && p.flags == 1 && challenge && challenge != token;
        bool zero = !p.linear && !p.angular && !p.lease && !p.decision;
        if (p.kind == 1 && ok && zero && !p.seq && !p.token) {
            invalidate();
            session = p.session;
            seq = lastDecision = 0;
        } else if (ok && session == p.session && token == p.token && p.seq && p.seq == seq + 1) {
            if (p.kind == 2 && zero) {
                stop();
                armed = flags == 1;  // Dry-run requests only, after a confirmed STOP.
            } else if (p.kind == 3 && armed && flags == 1 && p.decision > lastDecision
                       && p.linear >= 0 && p.linear <= 500 && p.angular >= -1000 && p.angular <= 1000
                       && p.lease <= 150 && now - issued < p.lease) {
                linear = p.linear;
                angular = p.angular;
                grant = issued;  // Use the receiver clock before transit. No renewal by heartbeat.
                lease = p.lease;
                lastDecision = p.decision;
            } else {
                invalidate();
                return false;
            }
            seq = p.seq;
        } else {
            invalidate();
            return false;
        }
        issued = now;
        token = challenge;
        p.kind = 4;
        p.token = token;
        p.flags = flags;
        return true;
    }
};
