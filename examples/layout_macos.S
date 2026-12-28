// Four copies of the same instructions for Apple silicon.
// The loop starts four bytes after entry and spans 16 bytes.
.text
.macro loop_copy
    mov x1, #1
1:  ror x1, x1, #53
    add x1, x1, #17
    subs x0, x0, #1
    b.ne 1b
    mov x0, x1
    ret
.endm
.globl _kp_aligned
.globl _kp_inside
.globl _kp_cross
.globl _kp_page
.p2align 14
_kp_aligned:
    loop_copy
.space 4
_kp_inside:
    loop_copy
.space 56
_kp_cross:
    loop_copy
.p2align 14
.space 16372
_kp_page:
    loop_copy
