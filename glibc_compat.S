// glibc_compat.S — glibc 2.43 symbol version compatibility shim
//
// glibc 2.43 introduced new GLIBC_2.43 symbol versions for basic
// math functions (atan2f, acosf, asinf, coshf, sinhf, acoshf). The linker
// binds unversioned references to the newest version by default, making the
// binary incompatible with older glibc on other machines.
//
// These wrappers define the functions locally as hidden symbols that tail-call
// the old GLIBC_2.2.5 versions via .symver directives. The linker resolves
// our local definitions first, so the binary never references GLIBC_2.43.
//
// The .hidden visibility ensures these symbols are not exported from the binary.

.text

#define WRAP(name) \
    .symver name##_old, name@GLIBC_2.2.5; \
    .globl name; \
    .hidden name; \
    .type name, @function; \
    name: \
    jmp name##_old

WRAP(atan2f)
WRAP(acosf)
WRAP(asinf)
WRAP(coshf)
WRAP(sinhf)
WRAP(acoshf)

.section .note.GNU-stack,"",@progbits
