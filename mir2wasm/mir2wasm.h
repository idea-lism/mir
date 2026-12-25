/* This file is a part of MIR project.
   Copyright (C) 2018-2026 Vladimir Makarov <vmakarov.gcc@gmail.com>.
*/

#include "mir.h"

/* Output module M to F (opened in binary mode) as a wasm module with 64-bit memory.  Nothing is
   output if M can not be translated: the ctx error function is called instead.  */
extern void MIR_module2wasm (MIR_context_t ctx, FILE *f, MIR_module_t m);
