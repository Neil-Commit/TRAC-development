#include "../firmware/esp32/Protocol.h"
#include <cassert>
#include <cstdio>

int main() {
    Receiver r;
    Packet hello = {1, 1, 27, 0, 0, 0, 0, 0, 0, 1};
    char line[64];
    encodeLine(hello, line);
    assert(parseLine(line, hello));
    assert(r.accept(hello, 0, 1));
    Packet stopped = {1, 2, 27, 1, 1, 0, 0, 0, 0, 1};
    assert(r.accept(stopped, 1, 2));
    Packet command = {1, 3, 27, 2, 2, 12, 100, -20, 120, 1};
    Packet old = command;
    Receiver saved = r;
    Receiver blocked = r;
    blocked.inhibit(2);
    assert(!blocked.accept(old, 2, 8) && !blocked.linear);
    Packet wrong = command;
    wrong.session = 28;
    Receiver other = r;
    assert(!other.accept(wrong, 2, 9));
    Packet replay = command;
    Receiver duplicate = r;
    assert(duplicate.accept(replay, 2, 3));
    assert(!duplicate.accept(old, 3, 4) && !duplicate.linear);
    line[2] = 'f';
    assert(!parseLine(line, wrong));
    assert(r.accept(command, 60, 3));
    assert(r.linear == 100);
    r.tick(121);
    assert(!r.linear && !r.angular && !r.session);
    assert(!saved.accept(old, 121, 3));
    assert(!r.accept(old, 122, 4));
    r = Receiver();
    unsigned now = 0;
    while (fgets(line, sizeof(line), stdin)) {
        Packet p;
        now += 20;
        if (strlen(line) != 61 || !parseLine(line, p) || !r.accept(p, now, now + 1)) return 2;
        encodeLine(p, line);
        fputs(line, stdout);
        fflush(stdout);
    }
    return 0;
}
