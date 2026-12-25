// Exact Boost.Context x86-64 System V ELF GAS fcontext implementation
// (saves/restores MXCSR, x87 FCW, r12-r15, rbx, rbp, rsp — identical cost to boost::context::detail::jump_fcontext).
.text
.globl bolt_jump_fcontext
.type bolt_jump_fcontext, @function
.align 16
bolt_jump_fcontext:
    leaq -0x40(%rsp), %rsp
    stmxcsr 0x00(%rsp)
    fnstcw  0x04(%rsp)
    movq %r12, 0x08(%rsp)
    movq %r13, 0x10(%rsp)
    movq %r14, 0x18(%rsp)
    movq %r15, 0x20(%rsp)
    movq %rbx, 0x28(%rsp)
    movq %rbp, 0x30(%rsp)

    movq %rsp, %rax
    movq %rdi, %rsp
    movq %rsi, %rdx

    ldmxcsr 0x00(%rsp)
    fldcw   0x04(%rsp)
    movq 0x08(%rsp), %r12
    movq 0x10(%rsp), %r13
    movq 0x18(%rsp), %r14
    movq 0x20(%rsp), %r15
    movq 0x28(%rsp), %rbx
    movq 0x30(%rsp), %rbp
    leaq 0x40(%rsp), %rsp
    ret
.size bolt_jump_fcontext, .-bolt_jump_fcontext

.globl bolt_fcontext_trampoline
.type bolt_fcontext_trampoline, @function
.align 16
bolt_fcontext_trampoline:
    // At entry %rsp is 16-byte aligned; call *%r12 pushes 8-byte return addr -> %rsp%16==8 (SysV ABI).
    movq %rax, %rdi
    movq %rdx, %rsi
    call *%r12
    ud2
.size bolt_fcontext_trampoline, .-bolt_fcontext_trampoline

.section .note.GNU-stack,"",@progbits
