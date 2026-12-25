# MIR to WebAssembly translator

`MIR_module2wasm` translates MIR into one binary wasm module with 64-bit memory (memory64).

```sh
cc -std=gnu11 -fsigned-char -I. -DMIR2WASM mir2wasm/mir2wasm.c mir.c -lm -o m2w
c2m -c a.c && c2m -c b.c
m2w a.bmir b.bmir > prog.wasm
```

`m2w` reads binary (`.bmir`) or textual MIR and links all the modules.  Prefer `.bmir`: MIR can not
read back `nan` and `inf` from its own text.

## ABI

| MIR | wasm |
|---|---|
| integers of 32 bits or less | `i32` |
| other integers, pointers | `i64` |
| `f`, `d` | `f32`, `f64` |
| `ld` | `f64`; keeps its host size in memory |
| block arg | `i64` address of a copy made by the caller |
| `...` | one more `i64` param: address of the variable args |
| exported function | exported function |
| exported data | exported `i64` global with the data address |
| called import | imported function `env.<name>` |
| import which is never called | imported `i64` global `env.<name>` with the function or data address |
| function address | index in the exported `table` |

* **Variable args** take 8 bytes each: an integer is extended to 64 bits, `float` takes the first
  4 bytes, a block is given by its address.  The first word of `va_list` is the address of the next
  arg.
* **Memory** is exported as `memory`.  The stack is the first `MIR2WASM_STACK_SIZE` bytes (1MB by
  default).  Module data follow it.  A host allocator should grow the memory and use only the new
  pages.

### Memory of another module

If a MIR module has `import memory` and does not use it otherwise, the memory is imported as
`env.memory` instead of being created.  So a runtime can be instantiated first and its exports can
be used as the imports of the program:

```sh
printf 'm: module\nimport memory\nendmodule\n' > memory.mir     # C can not declare it
m2w prog.bmir memory.mir > prog.wasm
wasm-ld -mwasm64 --no-entry --export-all --global-base=4194304 --no-stack-first rt.o -o rt.wasm
```

```js
const rt = await WebAssembly.instantiateStreaming (fetch ("rt.wasm"));
const prog = await WebAssembly.instantiateStreaming (fetch ("prog.wasm"), {env: rt.instance.exports});
```

**The program still uses the beginning of the memory** for its stack and data.  The runtime should
keep its data, stack, and heap above them: `--global-base` should be not less than the end of the
program data, and `--no-stack-first` is necessary as `wasm-ld` can place the stack at address 0.
Overlapping is not detected and corrupts the memory.

## Limitations

Rejected during the translation:

* `jcall`, `jret`, and variables tied to hard regs: they need machine registers.
* `expr` data and `unspec` insns.
* Exported items with name `memory` or `table`.
* Calls of one import with different types.

Not detected during the translation:

* **`setjmp` and `longjmp`** are ordinary imports, and a host can not implement them.  This needs
  wasm exceptions.
* **Host `printf`** should read args as described above.  libc compiled for wasm by clang has
  another layout (e.g. 4 bytes for `int`) and can not be used directly.
* **Calls through pointers to functions declared without params**, e.g. `int (*f) ()`, trap if the
  function has params of 32 bits or less.  The real param types are unknown, so integers are passed
  as `i64`.  Use a full prototype.  Direct calls work.
* **A null pointer access does not trap**: address 0 is the end of the stack.
* **C code is compiled by c2m for the host**: it uses the host headers, predefined macros, type
  sizes, and rules of passing structures.
* **Long double** has precision of `double`, although `LDBL_*` macros describe the host type.
* Jumps between basic blocks are not structured, so code with loops can be slower than one from
  other compilers.

## Tests

WAMR is optional.  How to build it is described in `mir-tests/mir2wasm-test.c`.

```sh
make mir2wasm-test                      # check only the translation
make mir2wasm-test WAMR_DIR=<dir>       # compare with the MIR interpreter
make c2mir-wasm-test WAMR_DIR=<dir>     # run C tests as wasm
```

Known failures of `c2mir-wasm-test`:

| Tests | Reason |
|---|---|
| `new/setjmp.c`, `new/setjmp2.c`, `new/jcall.c` | see the limitations |
| `new/hfa-vararg-host.c` (aarch64), `new/vararg-sse-struct.c` (x86_64) | they check passing structures to a native variadic function |
| `gcc/930513-1.c`, `lacc/function-pointer-call.c`, `lacc/printstr.c`, `lacc/typedef-function.c` | WAMR can not provide addresses of host functions and data |
