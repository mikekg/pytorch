"""Repro for a SyntaxError in
torch._inductor.codegen.wrapper.define_user_defined_triton_kernel.

THE BUG
=======
define_user_defined_triton_kernel() embeds a user-defined Triton kernel's
source text inside a triple-quoted string in the generated AOT-inductor
module. Before embedding it only escapes single-quotes but NOT
backslashes:

    kernel_src = kernel_src.replace("'''", "\\'\\'\\'")  # existing
    compile_wrapper.splice(kernel_src)                    # embeds raw text

If the kernel's source text contains a backslash escape sequence (for
example a tl.constexpr default value of 'mov.u32 ...;\n add...'), the
backslash survives into the triple-quoted string in the generated AOT
module. When Python parses that AOT module the triple-quoted string
treats '\n' as a real newline.

Then async_compile.triton() writes the now-multi-line src_code verbatim
to a second .py file. The newline lands INSIDE what was supposed to be
a single-quoted string literal in that file:

    PTX: tl.constexpr = 'mov.u32 %r0, 1;
                          add.u32 %r1, %r0, 1;'      # <-- SyntaxError

Python raises:
    SyntaxError: unterminated string literal (or EOL while scanning
    string literal)

…depending on version. The error originates in the SECOND generated
file (the per-kernel async-compile output), not the first AOT wrapper
module.

THE FIX
=======
Add one line BEFORE the existing replace, so every backslash in the
embedded source is doubled:

    kernel_src = kernel_src.replace("\\\\", "\\\\\\\\")   # NEW
    kernel_src = kernel_src.replace("'''", "\\'\\'\\'")   # existing
    compile_wrapper.splice(kernel_src)

With backslashes doubled, the triple-quoted string in the AOT module
emits '\\n' (two chars) instead of a real newline; the second .py file
then contains a single-line string literal exactly as written in the
original kernel source. No SyntaxError.

HOW TO REPRODUCE
================
Prereqs:
  - A torch install that includes torch._inductor (>= 2.4) — built from
    source if you want to test a local fix.
  - Triton (pulled in transitively by torch).
  - A CUDA device of any architecture. The SyntaxError surfaces during
    inductor codegen, BEFORE kernel launch, but torch.compile + triton
    won't reach codegen without CUDA available.

Run:

    python repro_patch_o.py

Unpatched torch produces a traceback ending roughly like:

    File "/tmp/torchinductor_<user>/.../async_compile_<hash>.py", line NN
        PTX: tl.constexpr = 'mov.u32 %r0, 1;
                            ^
    SyntaxError: unterminated string literal (detected at line NN)

The line number and file name vary by torch version but the SyntaxError
on a string literal containing an unescaped newline is the consistent
signal.

After applying the backslash-escape fix to
torch/_inductor/codegen/wrapper.py (see THE FIX above), the same
command runs cleanly and prints:

    OK: kernel JIT'd cleanly, y[:4] = [1.0, 1.0, 1.0, 1.0]
"""
import torch
import triton
import triton.language as tl


# The trigger: a triton.jit kernel whose source contains a backslash
# escape sequence inside a tl.constexpr default value. Inductor reads
# this source verbatim (via inspect.getsource) and embeds it in the
# generated AOT wrapper module. Without the backslash-escape fix, the
# backslash isn't doubled, so '\n' becomes a real newline by the time
# the second-stage .py file is parsed.
@triton.jit
def k(x_ptr, out_ptr, n: tl.constexpr,
      PTX: tl.constexpr = 'mov.u32 %r0, 1;\n add.u32 %r1, %r0, 1;'):
    pid = tl.program_id(0)
    offs = pid * n + tl.arange(0, n)
    x = tl.load(x_ptr + offs, mask=offs < n)
    # PTX is intentionally unused at runtime — its only job is to put a
    # backslash escape into the kernel's source text so inductor's
    # codegen has something to mishandle.
    tl.store(out_ptr + offs, x + 1.0, mask=offs < n)


@torch.compile(dynamic=False, mode="reduce-overhead")
def fn(x):
    out = torch.empty_like(x)
    # Calling a user-defined triton.jit kernel inside a torch.compile
    # function routes through inductor's define_user_defined_triton_kernel
    # path — that's where the bug lives.
    k[(1,)](x, out, n=128)
    return out


if __name__ == "__main__":
    if not torch.cuda.is_available():
        raise SystemExit("This repro needs a CUDA device (any arch). "
                         "torch.compile + triton.jit will not codegen "
                         "without one.")
    x = torch.zeros(128, device="cuda", dtype=torch.float32)
    y = fn(x)
    # If we get here, the kernel compiled and ran -> the fix is applied
    # (or the bug has been fixed upstream by the time you're reading this).
    print("OK: kernel JIT'd cleanly, y[:4] =", y[:4].tolist())
