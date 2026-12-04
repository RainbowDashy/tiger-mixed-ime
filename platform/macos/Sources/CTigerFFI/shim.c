#include "tiger_ffi.h"

// Anchor symbol so static archive / SwiftPM C target has a non-empty translation unit.
int tiger_ffi_swift_shim_anchor(void) {
    return 0;
}
