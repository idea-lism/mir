/* This file is a part of MIR project.
   Copyright (C) 2018-2026 Vladimir Makarov <vmakarov.gcc@gmail.com>.
*/

#include "mir.h"

/* Output module M to F (opened in binary mode) as a wasm module with 64-bit memory.  If M is NULL,
   link all modules of CTX into one wasm module.  Nothing is output if the translation is
   impossible: the ctx error function is called instead.  See README.md for ABI and limitations.  */
extern void MIR_module2wasm (MIR_context_t ctx, FILE *f, MIR_module_t m);
