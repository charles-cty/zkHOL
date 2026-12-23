// Portable binary pipes for the two single-use HOLTrace processes.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "in.h"
#include "out.h"
#include "maybesandbox.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
void maybesandbox(void) {
    _setmode(_fileno(stdin), _O_BINARY);
    _setmode(_fileno(stdout), _O_BINARY);
}
#endif

char *in_buf;
long long in_bytes;
char out_buf[OUT_MAX];
int out_pos;

void in_init(void) {
    size_t used = 0, cap = 0;
    for (;;) {
        if (used == cap) {
            if (cap > SIZE_MAX / 2) abort();
            cap = cap ? cap + cap / 4 : 1048576;
            in_buf = realloc(in_buf, cap + 1);
            if (!in_buf) abort();
        }
        size_t n = fread(in_buf + used, 1, cap - used, stdin);
        if (!n) {
            if (ferror(stdin)) exit(111);
            in_buf[used] = 0;
            in_bytes = used;
            return;
        }
        used += n;
    }
}

void out_write1(const char *s, unsigned long long len) {
    if (fwrite(s, 1, len, stdout) != len || fflush(stdout)) exit(111);
}
