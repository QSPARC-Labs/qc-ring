/*
 * memcpy and memset for the x86-64 driver of ct/check-checkct.sh, which is
 * linked without a C library. Byte loops, so that BINSEC sees every memory
 * access; the length is public at every call. Compile with
 * -fno-builtin -fno-tree-loop-distribute-patterns so that the loops are not
 * turned back into calls.
 */
#include <stddef.h>

void *memcpy(void *dst, const void *src, size_t n)
{
    unsigned char *d = dst;
    const unsigned char *s = src;
    for (size_t i = 0; i < n; i++)
        d[i] = s[i];
    return dst;
}

void *memset(void *dst, int c, size_t n)
{
    unsigned char *d = dst;
    for (size_t i = 0; i < n; i++)
        d[i] = (unsigned char)c;
    return dst;
}
