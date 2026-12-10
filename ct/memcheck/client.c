/* Valgrind client requests for the Memcheck harness. */
#include <stddef.h>
#include <valgrind/memcheck.h>

/* Mark len bytes at p as undefined, so that Memcheck reports any branch on,
 * or address computed from, a value derived from them. */
void qc_ring_secret(void *p, size_t len) { VALGRIND_MAKE_MEM_UNDEFINED(p, len); }

/* Mark len bytes at p as defined again (declassify). */
void qc_ring_public(void *p, size_t len) { VALGRIND_MAKE_MEM_DEFINED(p, len); }
