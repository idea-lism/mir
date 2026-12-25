/* This file is a part of MIR project.
   Copyright (C) 2018-2026 Vladimir Makarov <vmakarov.gcc@gmail.com>.

   MIR to WebAssembly (wasm) binary translator.

   o Memory is 64-bit.  The stack occupies [0, MIR2WASM_STACK_SIZE) and grows down, so its overflow
     traps.  Module data are placed after the stack.
   o MIR regs are wasm locals.  Regs whose address is taken live in the stack frame.
   o Integers of 32 bits or less are passed and returned as i32, pointers and other ints as i64.
   o A function address is an index in the function table.  Index 0 is never used.
   o Functions called through MIR imports are wasm imports of module "env".
   o Exported functions are wasm exports, exported data are wasm globals containing data addresses.
     Memory is exported as "memory".
   o A code after K-th group of labels is placed right after the end of K-th wasm block.  Forward
     jumps are exits from the blocks.  Backward ones go through br_table at the start of the
     loop containing all the blocks:

       loop
         block .. block block
           br_table[pc] 0 1 .. N
         end; code before the 1st label
         end; code after the 1st label
         ...
       end
*/

#include "mir2wasm.h"
#include "mir-varr.h"
#include "mir-htab.h"
#include "mir-hash.h"
#include <string.h>
#include <inttypes.h>

#ifndef MIR2WASM_STACK_SIZE
#define MIR2WASM_STACK_SIZE (1 << 20)
#endif

#define WASM_PAGE_SIZE 65536

enum { WASM_I32 = 0x7f, WASM_I64 = 0x7e, WASM_F32 = 0x7d, WASM_F64 = 0x7c };

enum {
  OP_UNREACHABLE = 0x00,
  OP_BLOCK = 0x02,
  OP_LOOP = 0x03,
  OP_END = 0x0b,
  OP_BR = 0x0c,
  OP_BR_IF = 0x0d,
  OP_BR_TABLE = 0x0e,
  OP_RETURN = 0x0f,
  OP_CALL = 0x10,
  OP_CALL_INDIRECT = 0x11,
  OP_LOCAL_GET = 0x20,
  OP_LOCAL_SET = 0x21,
  OP_GLOBAL_GET = 0x23,
  OP_GLOBAL_SET = 0x24,
  OP_I32_CONST = 0x41,
  OP_I64_CONST = 0x42,
  OP_F32_CONST = 0x43,
  OP_F64_CONST = 0x44,
  OP_I32_EQZ = 0x45,
  OP_I64_EQZ = 0x50,
  OP_I64_ADD = 0x7c,
  OP_I64_SUB = 0x7d,
  OP_I64_MUL = 0x7e,
  OP_I64_AND = 0x83,
  OP_I32_WRAP_I64 = 0xa7,
  OP_I64_EXTEND_I32_S = 0xac,
  OP_I64_EXTEND_I32_U = 0xad,
  OP_I64_EXTEND8_S = 0xc2,
  OP_I64_EXTEND16_S = 0xc3,
  OP_I64_EXTEND32_S = 0xc4,
  OP_TRUNC_SAT_PREFIX = 0xfc,
};

enum { BLOCK_VOID = 0x40, SP_GLOBAL = 0, NO_LOCAL = -1 };

DEF_VARR (uint8_t);
DEF_VARR (size_t);
typedef VARR (uint8_t) buf_t;

/* What we know about a function, data item, or label: */
typedef struct {
  const void *ptr; /* key: item or label */
  int func_p;
  uint64_t val;  /* func index, data address, or block number */
  uint32_t type; /* func type index */
} desc_t;
DEF_HTAB (desc_t);

typedef struct {
  int64_t local; /* NO_LOCAL if it is not assigned yet */
  int64_t slot;  /* frame offset if the reg address is taken, otherwise -1 */
} reg_desc_t;
DEF_VARR (reg_desc_t);

typedef struct wasm_gen {
  MIR_context_t ctx;
  HTAB (desc_t) * descs;
  buf_t *types, *imports, *funcs, *globals, *exports, *code, *data; /* section contents */
  VARR (size_t) * type_starts;                                      /* in types */
  uint32_t imports_num, funcs_num /* including imports */, globals_num, exports_num, data_num;
  uint64_t data_end;
  /* Current function data: */
  MIR_func_t func;
  buf_t *body, *locals; /* insns and local types (including params) */
  VARR (reg_desc_t) * regs;
  uint32_t last_block, curr_block;
  int frame_p;
  int64_t pc_local, frame_local, saved_sp_local, scratch_locals[4];
} *wasm_gen_t;

#define ERROR(type, ...) (*MIR_get_error_func (g->ctx)) (MIR_##type##_error, __VA_ARGS__)

static const char *curr_name (wasm_gen_t g) { return g->func == NULL ? "<none>" : g->func->name; }

/* Encoding: */

static void out_byte (buf_t *b, int v) { VARR_PUSH (uint8_t, b, (uint8_t) v); }

static void out_uint (buf_t *b, uint64_t v) {
  for (; v >= 0x80; v >>= 7) out_byte (b, (int) (v & 0x7f) | 0x80);
  out_byte (b, (int) v);
}

static void out_int (buf_t *b, int64_t v) {
  for (; v < -0x40 || v >= 0x40; v >>= 7) out_byte (b, (int) (v & 0x7f) | 0x80);
  out_byte (b, (int) (v & 0x7f));
}

static void out_buf (buf_t *b, buf_t *from) {
  VARR_PUSH_ARR (uint8_t, b, VARR_ADDR (uint8_t, from), VARR_LENGTH (uint8_t, from));
}

static void out_name (buf_t *b, const char *name) {
  out_uint (b, strlen (name));
  VARR_PUSH_ARR (uint8_t, b, (const uint8_t *) name, strlen (name));
}

/* Output host value of SIZE bytes as a little endian one. */
static void out_le (buf_t *b, const void *val, size_t size) {
  const uint16_t one = 1;
  int le_p = *(const uint8_t *) &one;
  for (size_t i = 0; i < size; i++) out_byte (b, ((const uint8_t *) val)[le_p ? i : size - 1 - i]);
}

static void out_addr_expr (buf_t *b, uint64_t addr) {
  out_byte (b, OP_I64_CONST);
  out_int (b, (int64_t) addr);
  out_byte (b, OP_END);
}

/* Types: */

static int wasm_type (wasm_gen_t g, MIR_type_t type) {
  switch (type) {
  case MIR_T_I8:
  case MIR_T_U8:
  case MIR_T_I16:
  case MIR_T_U16:
  case MIR_T_I32:
  case MIR_T_U32: return WASM_I32;
  case MIR_T_I64:
  case MIR_T_U64:
  case MIR_T_P: return WASM_I64;
  case MIR_T_F: return WASM_F32;
  case MIR_T_D: return WASM_F64;
  default:
    ERROR (wrong_type, "func %s: can not translate type %s into wasm", curr_name (g),
           MIR_type_str (g->ctx, type));
  }
}

static uint32_t func_type (wasm_gen_t g, const char *name, uint32_t nres, MIR_type_t *res_types,
                           VARR (MIR_var_t) * args, size_t nargs, int vararg_p) {
  size_t start = VARR_LENGTH (uint8_t, g->types), len, n = VARR_LENGTH (size_t, g->type_starts);

  if (vararg_p) ERROR (vararg_func, "can not translate vararg func or proto %s into wasm", name);
  out_byte (g->types, 0x60);
  out_uint (g->types, nargs);
  for (size_t i = 0; i < nargs; i++)
    out_byte (g->types, wasm_type (g, VARR_GET (MIR_var_t, args, i).type));
  out_uint (g->types, nres);
  for (uint32_t i = 0; i < nres; i++) out_byte (g->types, wasm_type (g, res_types[i]));
  len = VARR_LENGTH (uint8_t, g->types) - start;
  VARR_PUSH (size_t, g->type_starts, start);
  for (size_t i = 0; i < n; i++) {
    size_t s = VARR_GET (size_t, g->type_starts, i);
    if (VARR_GET (size_t, g->type_starts, i + 1) - s != len
        || memcmp (VARR_ADDR (uint8_t, g->types) + s, VARR_ADDR (uint8_t, g->types) + start, len)
             != 0)
      continue;
    VARR_TRUNC (uint8_t, g->types, start);
    VARR_TRUNC (size_t, g->type_starts, n);
    return (uint32_t) i;
  }
  return (uint32_t) n;
}

static uint32_t proto_type (wasm_gen_t g, MIR_proto_t proto) {
  return func_type (g, proto->name, proto->nres, proto->res_types, proto->args,
                    VARR_LENGTH (MIR_var_t, proto->args), proto->vararg_p);
}

/* Descriptors: */

static htab_hash_t desc_hash (desc_t d, void *arg MIR_UNUSED) {
  return (htab_hash_t) mir_hash64 ((uint64_t) (uintptr_t) d.ptr, 0);
}
static int desc_eq (desc_t d1, desc_t d2, void *arg MIR_UNUSED) { return d1.ptr == d2.ptr; }

static int find_desc (wasm_gen_t g, const void *ptr, desc_t *res) {
  desc_t d = {ptr, FALSE, 0, 0};
  return HTAB_DO (desc_t, g->descs, d, HTAB_FIND, *res);
}

static void add_desc (wasm_gen_t g, const void *ptr, int func_p, uint64_t val, uint32_t type) {
  desc_t d = {ptr, func_p, val, type}, res;
  HTAB_DO (desc_t, g->descs, d, HTAB_INSERT, res);
}

static MIR_item_t get_def (wasm_gen_t g, MIR_item_t item) {
  while (item->item_type == MIR_export_item || item->item_type == MIR_forward_item) {
    if (item->ref_def == NULL)
      ERROR (undeclared_op_ref, "undefined item %s", MIR_item_name (g->ctx, item));
    item = item->ref_def;
  }
  return item;
}

static uint64_t get_item_addr (wasm_gen_t g, MIR_item_t item) {
  desc_t d;

  item = get_def (g, item);
  if (!find_desc (g, item, &d)) /* only imports called in the module have a known type */
    ERROR (undeclared_op_ref, "can not translate address of %s into wasm: it is not %s",
           MIR_item_name (g->ctx, item),
           item->item_type == MIR_import_item ? "called in the module" : "function or data");
  return d.func_p ? d.val + 1 : d.val;
}

/* Data: */

/* Reserve LEN bytes. If ELS is not null, initialize them by NEL elements of size LEN / NEL.  */
static uint64_t add_data (wasm_gen_t g, const void *els, size_t nel, uint64_t len) {
  uint64_t addr = g->data_end;

  g->data_end += len;
  if (els == NULL || len == 0) return addr;
  g->data_num++;
  out_byte (g->data, 0); /* active segment */
  out_addr_expr (g->data, addr);
  out_uint (g->data, len);
  for (size_t i = 0; i < nel; i++)
    out_le (g->data, (const uint8_t *) els + i * (len / nel), len / nel);
  return addr;
}

static int data_item_p (MIR_item_t item) {
  return (item->item_type == MIR_data_item || item->item_type == MIR_ref_data_item
          || item->item_type == MIR_bss_item || item->item_type == MIR_lref_data_item
          || item->item_type == MIR_expr_data_item);
}

static uint64_t data_item_size (wasm_gen_t g, MIR_item_t item) {
  switch (item->item_type) {
  case MIR_bss_item: return item->u.bss->len;
  case MIR_ref_data_item: return 8;
  case MIR_data_item:
    wasm_type (g, item->u.data->el_type); /* check the type */
    return item->u.data->nel * _MIR_type_size (g->ctx, item->u.data->el_type);
  default: {
    const char *name = MIR_item_name (g->ctx, item);
    ERROR (wrong_type, "can not translate lref or expr data %s into wasm", name ? name : "");
  }
  }
}

static void out_data_item (wasm_gen_t g, MIR_item_t item) {
  desc_t d;
  uint64_t ref;

  find_desc (g, item, &d);
  g->data_end = d.val;
  if (item->item_type == MIR_ref_data_item) {
    ref = get_item_addr (g, item->u.ref_data->ref_item) + (uint64_t) item->u.ref_data->disp;
    add_data (g, &ref, 1, 8);
  } else {
    add_data (g, item->item_type == MIR_data_item ? item->u.data->u.els : NULL,
              item->item_type == MIR_data_item ? item->u.data->nel : 0, data_item_size (g, item));
  }
}

/* Function code: */

static void insn_error (wasm_gen_t g, MIR_insn_t insn) {
  ERROR (invalid_insn, "func %s: can not translate insn %s into wasm", curr_name (g),
         MIR_insn_name (g->ctx, insn->code));
}

static void out_op1 (wasm_gen_t g, int opcode, uint64_t arg) {
  out_byte (g->body, opcode);
  out_uint (g->body, arg);
}

static void out_i64_const (wasm_gen_t g, int64_t v) {
  out_byte (g->body, OP_I64_CONST);
  out_int (g->body, v);
}

static void out_i32_const (wasm_gen_t g, int32_t v) {
  out_byte (g->body, OP_I32_CONST);
  out_int (g->body, v);
}

static int64_t new_local (wasm_gen_t g, int type) {
  out_byte (g->locals, type);
  return (int64_t) VARR_LENGTH (uint8_t, g->locals) - 1;
}

static MIR_type_t reg_type (wasm_gen_t g, MIR_reg_t reg) {
  MIR_type_t type = MIR_reg_type (g->ctx, reg, g->func);
  return MIR_int_type_p (type) ? MIR_T_I64 : type;
}

static reg_desc_t *get_reg_desc (wasm_gen_t g, MIR_reg_t reg) {
  reg_desc_t init = {NO_LOCAL, -1};

  while (VARR_LENGTH (reg_desc_t, g->regs) <= reg) VARR_PUSH (reg_desc_t, g->regs, init);
  return VARR_ADDR (reg_desc_t, g->regs) + reg;
}

static uint64_t get_reg_local (wasm_gen_t g, MIR_reg_t reg) {
  reg_desc_t *rd = get_reg_desc (g, reg);

  if (rd->local == NO_LOCAL) {
    if (MIR_reg_hard_reg_name (g->ctx, reg, g->func) != NULL)
      ERROR (hard_reg, "func %s: can not translate reg %s tied to a hard reg into wasm",
             curr_name (g), MIR_reg_name (g->ctx, reg, g->func));
    rd->local = new_local (g, wasm_type (g, reg_type (g, reg)));
  }
  return (uint64_t) rd->local;
}

static void out_mem_insn (wasm_gen_t g, int opcode, uint64_t offset) {
  out_byte (g->body, opcode);
  out_uint (g->body, 0); /* MIR says nothing about alignment */
  out_uint (g->body, offset);
}

static void out_load (wasm_gen_t g, MIR_type_t type, uint64_t offset) {
  static const uint8_t opcodes[] = {
    [MIR_T_I8] = 0x30,  [MIR_T_U8] = 0x31,  [MIR_T_I16] = 0x32, [MIR_T_U16] = 0x33,
    [MIR_T_I32] = 0x34, [MIR_T_U32] = 0x35, [MIR_T_I64] = 0x29, [MIR_T_U64] = 0x29,
    [MIR_T_P] = 0x29,   [MIR_T_F] = 0x2a,   [MIR_T_D] = 0x2b,
  };
  wasm_type (g, type); /* check the type */
  out_mem_insn (g, opcodes[type], offset);
}

static void out_store (wasm_gen_t g, MIR_type_t type, uint64_t offset) {
  static const uint8_t opcodes[] = {
    [MIR_T_I8] = 0x3c,  [MIR_T_U8] = 0x3c,  [MIR_T_I16] = 0x3d, [MIR_T_U16] = 0x3d,
    [MIR_T_I32] = 0x3e, [MIR_T_U32] = 0x3e, [MIR_T_I64] = 0x37, [MIR_T_U64] = 0x37,
    [MIR_T_P] = 0x37,   [MIR_T_F] = 0x38,   [MIR_T_D] = 0x39,
  };
  wasm_type (g, type); /* check the type */
  out_mem_insn (g, opcodes[type], offset);
}

static void out_reg (wasm_gen_t g, MIR_reg_t reg) {
  int64_t slot = get_reg_desc (g, reg)->slot;

  if (slot < 0) {
    out_op1 (g, OP_LOCAL_GET, get_reg_local (g, reg));
  } else {
    out_op1 (g, OP_LOCAL_GET, (uint64_t) g->frame_local);
    out_load (g, reg_type (g, reg), (uint64_t) slot);
  }
}

/* MIR address arithmetic is modulo 2^64 but wasm traps when address + offset overflows.  So do not
   use wasm offset for the displacement.  */
static void out_mem_addr (wasm_gen_t g, MIR_mem_t *mem) {
  int add_p = FALSE;

  if (mem->base != 0) {
    out_reg (g, mem->base);
    add_p = TRUE;
  }
  if (mem->index != 0) {
    out_reg (g, mem->index);
    if (mem->scale != 1) {
      out_i64_const (g, mem->scale);
      out_byte (g->body, OP_I64_MUL);
    }
    if (add_p) out_byte (g->body, OP_I64_ADD);
    add_p = TRUE;
  }
  if (mem->disp != 0 || !add_p) {
    out_i64_const (g, mem->disp);
    if (add_p) out_byte (g->body, OP_I64_ADD);
  }
}

/* Put value of OP on the wasm stack.  Integers are put as i64.  */
static void out_op (wasm_gen_t g, MIR_op_t *op) {
  switch (op->mode) {
  case MIR_OP_REG: out_reg (g, op->u.reg); break;
  case MIR_OP_INT:
  case MIR_OP_UINT: out_i64_const (g, op->u.i); break;
  case MIR_OP_FLOAT:
    out_byte (g->body, OP_F32_CONST);
    out_le (g->body, &op->u.f, sizeof (float));
    break;
  case MIR_OP_DOUBLE:
    out_byte (g->body, OP_F64_CONST);
    out_le (g->body, &op->u.d, sizeof (double));
    break;
  case MIR_OP_REF: out_i64_const (g, (int64_t) get_item_addr (g, op->u.ref)); break;
  case MIR_OP_STR:
    out_i64_const (g, (int64_t) add_data (g, op->u.str.s, op->u.str.len, op->u.str.len));
    break;
  case MIR_OP_MEM:
    out_mem_addr (g, &op->u.mem);
    out_load (g, op->u.mem.type, 0);
    break;
  default: ERROR (op_mode, "func %s: can not translate an operand into wasm", curr_name (g));
  }
}

/* Code assigning to OP should be between calls of the following two functions.  */
static void start_assign (wasm_gen_t g, MIR_op_t *op) {
  if (op->mode == MIR_OP_MEM)
    out_mem_addr (g, &op->u.mem);
  else if (get_reg_desc (g, op->u.reg)->slot >= 0)
    out_op1 (g, OP_LOCAL_GET, (uint64_t) g->frame_local);
}

static void finish_assign (wasm_gen_t g, MIR_op_t *op) {
  int64_t slot;

  if (op->mode == MIR_OP_MEM)
    out_store (g, op->u.mem.type, 0);
  else if ((slot = get_reg_desc (g, op->u.reg)->slot) >= 0)
    out_store (g, reg_type (g, op->u.reg), (uint64_t) slot);
  else
    out_op1 (g, OP_LOCAL_SET, get_reg_local (g, op->u.reg));
}

/* Assign value of wasm TYPE which is already on the wasm stack.  */
static void assign_stack_top (wasm_gen_t g, MIR_op_t *op, int type) {
  int64_t *scratch = &g->scratch_locals[WASM_I32 - type];

  if (op->mode == MIR_OP_REG && get_reg_desc (g, op->u.reg)->slot < 0) {
    finish_assign (g, op);
    return;
  }
  if (*scratch == NO_LOCAL) *scratch = new_local (g, type);
  out_op1 (g, OP_LOCAL_SET, (uint64_t) *scratch);
  start_assign (g, op);
  out_op1 (g, OP_LOCAL_GET, (uint64_t) *scratch);
  finish_assign (g, op);
}

/* Extend i64 on the stack top according to integer TYPE.  */
static void out_ext (wasm_gen_t g, MIR_type_t type) {
  switch (type) {
  case MIR_T_I8: out_byte (g->body, OP_I64_EXTEND8_S); break;
  case MIR_T_I16: out_byte (g->body, OP_I64_EXTEND16_S); break;
  case MIR_T_I32: out_byte (g->body, OP_I64_EXTEND32_S); break;
  case MIR_T_U8:
  case MIR_T_U16:
  case MIR_T_U32:
    out_i64_const (g, type == MIR_T_U8 ? UINT8_MAX : type == MIR_T_U16 ? UINT16_MAX : UINT32_MAX);
    out_byte (g->body, OP_I64_AND);
    break;
  default: break;
  }
}

/* Output OP to pass or return it as a value of TYPE.  */
static void out_passed_op (wasm_gen_t g, MIR_op_t *op, MIR_type_t type) {
  int wtype = wasm_type (g, type); /* it also rejects block args */

  out_op (g, op);
  if (wtype != WASM_I32) return;
  if (type != MIR_T_I32 && type != MIR_T_U32) out_ext (g, type);
  out_byte (g->body, OP_I32_WRAP_I64);
}

/* Transform the stack top passed or returned as a value of TYPE.  Return the result wasm type.  */
static int out_received (wasm_gen_t g, MIR_type_t type) {
  int wtype = wasm_type (g, type);

  if (wtype != WASM_I32) return wtype;
  out_byte (g->body, type == MIR_T_I32 ? OP_I64_EXTEND_I32_S : OP_I64_EXTEND_I32_U);
  if (type != MIR_T_I32 && type != MIR_T_U32) out_ext (g, type);
  return WASM_I64;
}

static uint32_t label_block (wasm_gen_t g, MIR_op_t *op) {
  desc_t d;

  if (!find_desc (g, op->u.label, &d))
    ERROR (undeclared_op_ref, "func %s: undefined label", curr_name (g));
  return (uint32_t) d.val;
}

/* Return wasm nesting depth for a jump to BLOCK.  For a backward jump, set up pc too.  */
static uint32_t prepare_jump (wasm_gen_t g, uint32_t block) {
  if (block > g->curr_block) return block - g->curr_block - 1;
  out_i32_const (g, (int32_t) block);
  out_op1 (g, OP_LOCAL_SET, (uint64_t) g->pc_local);
  return g->last_block - g->curr_block;
}

static void out_block_start (wasm_gen_t g, int opcode) {
  out_byte (g->body, opcode);
  out_byte (g->body, BLOCK_VOID);
}

/* Each backward target needs an own block to set up pc.  One more block is for a wrong index.  */
static void out_switch (wasm_gen_t g, MIR_insn_t insn) {
  uint32_t block, n = 0, backward_num = 0;

  for (size_t i = 1; i < insn->nops; i++)
    if (label_block (g, &insn->ops[i]) <= g->curr_block) backward_num++;
  for (uint32_t i = 0; i <= backward_num; i++) out_block_start (g, OP_BLOCK);
  out_op (g, &insn->ops[0]);
  out_byte (g->body, OP_I32_WRAP_I64);
  out_op1 (g, OP_BR_TABLE, insn->nops - 1);
  for (size_t i = 1; i < insn->nops; i++) {
    block = label_block (g, &insn->ops[i]);
    out_uint (g->body, block <= g->curr_block ? ++n : block - g->curr_block + backward_num);
  }
  out_uint (g->body, 0);
  out_byte (g->body, OP_END);
  out_byte (g->body, OP_UNREACHABLE);
  for (size_t i = 1; i < insn->nops; i++) {
    if ((block = label_block (g, &insn->ops[i])) > g->curr_block) continue;
    out_byte (g->body, OP_END);
    out_op1 (g, OP_BR, prepare_jump (g, block) + --n);
  }
}

static void out_call (wasm_gen_t g, MIR_insn_t insn) {
  MIR_op_t *ops = insn->ops;
  MIR_proto_t proto = get_def (g, ops[0].u.ref)->u.proto;
  uint32_t type = proto_type (g, proto);
  MIR_item_t func = ops[1].mode == MIR_OP_REF ? get_def (g, ops[1].u.ref) : NULL;
  desc_t d;

  for (size_t i = 2 + proto->nres; i < insn->nops; i++)
    out_passed_op (g, &ops[i], VARR_GET (MIR_var_t, proto->args, i - 2 - proto->nres).type);
  if (func != NULL && find_desc (g, func, &d) && d.func_p) {
    if (d.type != type)
      ERROR (call_op, "func %s: proto %s does not correspond to type of called %s", curr_name (g),
             proto->name, MIR_item_name (g->ctx, func));
    out_op1 (g, OP_CALL, d.val);
  } else {
    out_op (g, &ops[1]);
    out_byte (g->body, OP_I32_WRAP_I64);
    out_op1 (g, OP_CALL_INDIRECT, type);
    out_uint (g->body, 0); /* table */
  }
  for (uint32_t i = proto->nres; i-- > 0;)
    assign_stack_top (g, &ops[i + 2], out_received (g, proto->res_types[i]));
}

static void out_restore_sp (wasm_gen_t g) {
  if (!g->frame_p) return;
  out_op1 (g, OP_LOCAL_GET, (uint64_t) g->saved_sp_local);
  out_op1 (g, OP_GLOBAL_SET, SP_GLOBAL);
}

/* Insns assigning result of a wasm insn or jumping on it.  SRC is type of insn inputs: I and S are
   64- and 32-bit integers.  OPCODE is zero for moves.  CONV transforms the result to 64 bits.  */
typedef struct {
  char src;
  uint8_t opcode, conv;
} pattern_t;

#define SX OP_I64_EXTEND_I32_S
#define ZX OP_I64_EXTEND_I32_U
#define INT_PAT(name, op64, op32, conv32) \
  [MIR_##name] = {'I', op64, 0}, [MIR_##name##S] = {'S', op32, conv32}
#define FP_PAT(name, op32, op64, conv) \
  [MIR_F##name] = {'F', op32, conv}, [MIR_D##name] = {'D', op64, conv}
#define CMP_PAT(name, op64, op32)                                               \
  [MIR_##name] = {'I', op64, ZX}, [MIR_##name##S] = {'S', op32, ZX}
#define UCMP_PAT(name, op64, op32) \
  CMP_PAT (U##name, op64, op32), CMP_PAT (UB##name, op64, op32)

static const pattern_t patterns[MIR_INSN_BOUND] = {
  [MIR_MOV] = {'I', 0, 0},
  FP_PAT (MOV, 0, 0, 0),
  [MIR_EXT8] = {'I', OP_I64_EXTEND8_S, 0},
  [MIR_EXT16] = {'I', OP_I64_EXTEND16_S, 0},
  [MIR_EXT32] = {'I', OP_I64_EXTEND32_S, 0},
  [MIR_I2F] = {'I', 0xb4, 0},
  [MIR_I2D] = {'I', 0xb9, 0},
  [MIR_UI2F] = {'I', 0xb5, 0},
  [MIR_UI2D] = {'I', 0xba, 0},
  [MIR_F2D] = {'F', 0xbb, 0},
  [MIR_D2F] = {'D', 0xb6, 0},
  FP_PAT (NEG, 0x8c, 0x9a, 0),
  INT_PAT (ADD, OP_I64_ADD, 0x6a, SX),
  INT_PAT (SUB, OP_I64_SUB, 0x6b, SX),
  INT_PAT (MUL, OP_I64_MUL, 0x6c, SX),
  INT_PAT (DIV, 0x7f, 0x6d, SX),
  INT_PAT (UDIV, 0x80, 0x6e, ZX),
  INT_PAT (MOD, 0x81, 0x6f, SX),
  INT_PAT (UMOD, 0x82, 0x70, ZX),
  INT_PAT (AND, OP_I64_AND, 0x71, SX),
  INT_PAT (OR, 0x84, 0x72, SX),
  INT_PAT (XOR, 0x85, 0x73, SX),
  INT_PAT (LSH, 0x86, 0x74, SX),
  INT_PAT (RSH, 0x87, 0x75, SX),
  INT_PAT (URSH, 0x88, 0x76, ZX),
  FP_PAT (ADD, 0x92, 0xa0, 0),
  FP_PAT (SUB, 0x93, 0xa1, 0),
  FP_PAT (MUL, 0x94, 0xa2, 0),
  FP_PAT (DIV, 0x95, 0xa3, 0),
  CMP_PAT (EQ, 0x51, 0x46),
  CMP_PAT (NE, 0x52, 0x47),
  CMP_PAT (LT, 0x53, 0x48),
  CMP_PAT (GT, 0x55, 0x4a),
  CMP_PAT (LE, 0x57, 0x4c),
  CMP_PAT (GE, 0x59, 0x4e),
  CMP_PAT (BEQ, 0x51, 0x46),
  CMP_PAT (BNE, 0x52, 0x47),
  CMP_PAT (BLT, 0x53, 0x48),
  CMP_PAT (BGT, 0x55, 0x4a),
  CMP_PAT (BLE, 0x57, 0x4c),
  CMP_PAT (BGE, 0x59, 0x4e),
  UCMP_PAT (LT, 0x54, 0x49),
  UCMP_PAT (GT, 0x56, 0x4b),
  UCMP_PAT (LE, 0x58, 0x4d),
  UCMP_PAT (GE, 0x5a, 0x4f),
  FP_PAT (EQ, 0x5b, 0x61, ZX),
  FP_PAT (NE, 0x5c, 0x62, ZX),
  FP_PAT (LT, 0x5d, 0x63, ZX),
  FP_PAT (GT, 0x5e, 0x64, ZX),
  FP_PAT (LE, 0x5f, 0x65, ZX),
  FP_PAT (GE, 0x60, 0x66, ZX),
  FP_PAT (BEQ, 0x5b, 0x61, 0),
  FP_PAT (BNE, 0x5c, 0x62, 0),
  FP_PAT (BLT, 0x5d, 0x63, 0),
  FP_PAT (BGT, 0x5e, 0x64, 0),
  FP_PAT (BLE, 0x5f, 0x65, 0),
  FP_PAT (BGE, 0x60, 0x66, 0),
  /* The stack top after BT and BTS patterns is inverted: */
  [MIR_BT] = {'I', OP_I64_EQZ, 0},
  [MIR_BTS] = {'S', OP_I32_EQZ, 0},
  [MIR_BF] = {'I', OP_I64_EQZ, 0},
  [MIR_BFS] = {'S', OP_I32_EQZ, 0},
};

static void out_pattern (wasm_gen_t g, MIR_insn_t insn) {
  pattern_t p = patterns[insn->code];

  for (size_t i = 1; i < insn->nops; i++) {
    out_op (g, &insn->ops[i]);
    if (p.src == 'S') out_byte (g->body, OP_I32_WRAP_I64);
  }
  if (p.opcode != 0) out_byte (g->body, p.opcode);
}

static void out_insn (wasm_gen_t g, MIR_insn_t insn) {
  MIR_op_t *ops = insn->ops;
  uint32_t depth;

  switch (insn->code) {
  case MIR_LABEL: {
    desc_t d;
    find_desc (g, insn, &d);
    if (d.val != g->curr_block) out_byte (g->body, OP_END);
    g->curr_block = (uint32_t) d.val;
    break;
  }
  case MIR_UEXT8:
  case MIR_UEXT16:
  case MIR_UEXT32:
    start_assign (g, &ops[0]);
    out_op (g, &ops[1]);
    out_ext (g, insn->code == MIR_UEXT8    ? MIR_T_U8
                : insn->code == MIR_UEXT16 ? MIR_T_U16
                                           : MIR_T_U32);
    finish_assign (g, &ops[0]);
    break;
  case MIR_NEG:
  case MIR_NEGS:
    start_assign (g, &ops[0]);
    out_i64_const (g, 0);
    out_op (g, &ops[1]);
    out_byte (g->body, OP_I64_SUB);
    if (insn->code == MIR_NEGS) out_ext (g, MIR_T_I32);
    finish_assign (g, &ops[0]);
    break;
  case MIR_F2I:
  case MIR_D2I:
    start_assign (g, &ops[0]);
    out_op (g, &ops[1]);
    out_op1 (g, OP_TRUNC_SAT_PREFIX, insn->code == MIR_F2I ? 4 : 6);
    finish_assign (g, &ops[0]);
    break;
  case MIR_ADDR:
  case MIR_ADDR8:
  case MIR_ADDR16:
  case MIR_ADDR32:
    start_assign (g, &ops[0]);
    out_op1 (g, OP_LOCAL_GET, (uint64_t) g->frame_local);
    out_i64_const (g, get_reg_desc (g, ops[1].u.reg)->slot);
    out_byte (g->body, OP_I64_ADD);
    finish_assign (g, &ops[0]);
    break;
  case MIR_ALLOCA:
    out_op1 (g, OP_GLOBAL_GET, SP_GLOBAL);
    out_op (g, &ops[1]);
    out_byte (g->body, OP_I64_SUB);
    out_i64_const (g, -16);
    out_byte (g->body, OP_I64_AND);
    out_op1 (g, OP_GLOBAL_SET, SP_GLOBAL);
    /* falls through */
  case MIR_BSTART:
    start_assign (g, &ops[0]);
    out_op1 (g, OP_GLOBAL_GET, SP_GLOBAL);
    finish_assign (g, &ops[0]);
    break;
  case MIR_BEND:
    out_op (g, &ops[0]);
    out_op1 (g, OP_GLOBAL_SET, SP_GLOBAL);
    break;
  case MIR_JMP:
    depth = prepare_jump (g, label_block (g, &ops[0]));
    out_op1 (g, OP_BR, depth);
    break;
  case MIR_SWITCH: out_switch (g, insn); break;
  case MIR_CALL:
  case MIR_INLINE:
  case MIR_INLAY: out_call (g, insn); break;
  case MIR_RET:
    for (uint32_t i = 0; i < insn->nops; i++) out_passed_op (g, &ops[i], g->func->res_types[i]);
    out_restore_sp (g);
    out_byte (g->body, OP_RETURN);
    break;
  default:
    if (patterns[insn->code].src == 0) insn_error (g, insn);
    if (MIR_branch_code_p (insn->code)) {
      depth = prepare_jump (g, label_block (g, &ops[0]));
      out_pattern (g, insn);
      if (insn->code == MIR_BT || insn->code == MIR_BTS) out_byte (g->body, OP_I32_EQZ);
      out_op1 (g, OP_BR_IF, depth);
    } else {
      start_assign (g, &ops[0]);
      out_pattern (g, insn);
      if (patterns[insn->code].conv != 0) out_byte (g->body, patterns[insn->code].conv);
      finish_assign (g, &ops[0]);
    }
  }
}

/* Find what blocks, frame, and frame slots the current function needs.  */
static int64_t analyze_func (wasm_gen_t g) {
  int64_t frame_size = 0;
  MIR_insn_t insn, prev = NULL;

  for (insn = DLIST_HEAD (MIR_insn_t, g->func->insns); insn != NULL;
       prev = insn, insn = DLIST_NEXT (MIR_insn_t, insn)) {
    if (insn->code == MIR_LABEL) {
      if (prev == NULL || prev->code != MIR_LABEL) g->last_block++;
      add_desc (g, insn, FALSE, g->last_block, 0);
    } else if (MIR_addr_code_p (insn->code)) {
      reg_desc_t *rd = get_reg_desc (g, insn->ops[1].u.reg);
      if (rd->slot < 0) {
        rd->slot = frame_size;
        frame_size += 16;
      }
      g->frame_p = TRUE;
    } else if (insn->code == MIR_ALLOCA || insn->code == MIR_BSTART || insn->code == MIR_BEND) {
      g->frame_p = TRUE;
    }
  }
  return frame_size;
}

static void out_prologue (wasm_gen_t g, int64_t frame_size) {
  if (g->frame_p) {
    g->saved_sp_local = new_local (g, WASM_I64);
    g->frame_local = new_local (g, WASM_I64);
    out_op1 (g, OP_GLOBAL_GET, SP_GLOBAL);
    out_op1 (g, OP_LOCAL_SET, (uint64_t) g->saved_sp_local);
    out_op1 (g, OP_LOCAL_GET, (uint64_t) g->saved_sp_local);
    out_i64_const (g, frame_size);
    out_byte (g->body, OP_I64_SUB);
    out_op1 (g, OP_LOCAL_SET, (uint64_t) g->frame_local);
    out_op1 (g, OP_LOCAL_GET, (uint64_t) g->frame_local);
    out_op1 (g, OP_GLOBAL_SET, SP_GLOBAL);
  }
  for (uint32_t i = 0; i < g->func->nargs; i++) {
    MIR_var_t var = VARR_GET (MIR_var_t, g->func->vars, i);
    MIR_op_t op = MIR_new_reg_op (g->ctx, MIR_reg (g->ctx, var.name, g->func));
    reg_desc_t *rd = get_reg_desc (g, op.u.reg);

    if (wasm_type (g, var.type) != WASM_I32 && rd->slot < 0) {
      rd->local = i;
    } else {
      out_op1 (g, OP_LOCAL_GET, i);
      assign_stack_top (g, &op, out_received (g, var.type));
    }
  }
}

static void out_func (wasm_gen_t g, MIR_func_t func) {
  buf_t *header;
  size_t nlocals, runs = 0;

  g->func = func;
  g->last_block = g->curr_block = 0;
  g->frame_p = FALSE;
  for (int i = 0; i < 4; i++) g->scratch_locals[i] = NO_LOCAL;
  VARR_TRUNC (uint8_t, g->body, 0);
  VARR_TRUNC (uint8_t, g->locals, 0);
  VARR_TRUNC (reg_desc_t, g->regs, 0);
  for (uint32_t i = 0; i < func->nargs; i++)
    new_local (g, wasm_type (g, VARR_GET (MIR_var_t, func->vars, i).type));
  out_prologue (g, analyze_func (g));
  if (g->last_block != 0) {
    g->pc_local = new_local (g, WASM_I32);
    out_block_start (g, OP_LOOP);
    for (uint32_t i = 0; i <= g->last_block; i++) out_block_start (g, OP_BLOCK);
    out_op1 (g, OP_LOCAL_GET, (uint64_t) g->pc_local);
    out_op1 (g, OP_BR_TABLE, g->last_block);
    for (uint32_t i = 0; i <= g->last_block; i++) out_uint (g->body, i);
    out_byte (g->body, OP_END);
  }
  for (MIR_insn_t insn = DLIST_HEAD (MIR_insn_t, func->insns); insn != NULL;
       insn = DLIST_NEXT (MIR_insn_t, insn))
    out_insn (g, insn);
  if (g->last_block != 0) out_byte (g->body, OP_END);
  if (func->nres != 0)
    out_byte (g->body, OP_UNREACHABLE);
  else
    out_restore_sp (g);
  out_byte (g->body, OP_END);

  /* Local declarations are runs of the same type: */
  VARR_CREATE (uint8_t, header, MIR_get_alloc (g->ctx), 0);
  nlocals = VARR_LENGTH (uint8_t, g->locals);
  for (int out_p = FALSE; out_p <= TRUE; out_p++) {
    if (out_p) out_uint (header, runs);
    for (size_t i = func->nargs, next; i < nlocals; i = next) {
      int type = VARR_GET (uint8_t, g->locals, i);
      for (next = i + 1; next < nlocals && VARR_GET (uint8_t, g->locals, next) == type;) next++;
      runs++;
      if (!out_p) continue;
      out_uint (header, next - i);
      out_byte (header, type);
    }
  }
  out_uint (g->code, VARR_LENGTH (uint8_t, header) + VARR_LENGTH (uint8_t, g->body));
  out_buf (g->code, header);
  out_buf (g->code, g->body);
  VARR_DESTROY (uint8_t, header);
  g->func = NULL;
}

/* Module: */

static void add_called_imports (wasm_gen_t g, MIR_func_t func) {
  desc_t d;

  g->func = func;
  for (MIR_insn_t insn = DLIST_HEAD (MIR_insn_t, func->insns); insn != NULL;
       insn = DLIST_NEXT (MIR_insn_t, insn)) {
    MIR_item_t item;
    uint32_t type;

    if (!MIR_call_code_p (insn->code) || insn->ops[1].mode != MIR_OP_REF) continue;
    item = get_def (g, insn->ops[1].u.ref);
    /* Different types are diagnosed when the call is translated.  */
    if (item->item_type != MIR_import_item || find_desc (g, item, &d)) continue;
    type = proto_type (g, get_def (g, insn->ops[0].u.ref)->u.proto);
    add_desc (g, item, TRUE, g->funcs_num++, type);
    g->imports_num++;
    out_name (g->imports, "env");
    out_name (g->imports, item->u.import_id);
    out_byte (g->imports, 0); /* func */
    out_uint (g->imports, type);
  }
  g->func = NULL;
}

static void add_func (wasm_gen_t g, MIR_item_t item) {
  MIR_func_t func = g->func = item->u.func;
  uint32_t type = func_type (g, func->name, func->nres, func->res_types, func->vars, func->nargs,
                             func->vararg_p);

  g->func = NULL;
  add_desc (g, item, TRUE, g->funcs_num++, type);
  out_uint (g->funcs, type);
}

static void out_export (wasm_gen_t g, const char *name, int kind, uint64_t index) {
  g->exports_num++;
  out_name (g->exports, name);
  out_byte (g->exports, kind);
  out_uint (g->exports, index);
}

static void out_global (wasm_gen_t g, int mutable_p, uint64_t val) {
  g->globals_num++;
  out_byte (g->globals, WASM_I64);
  out_byte (g->globals, mutable_p);
  out_addr_expr (g->globals, val);
}

static void export_item (wasm_gen_t g, MIR_item_t item) {
  const char *name = MIR_item_name (g->ctx, item);
  desc_t d;

  if (strcmp (name, "memory") == 0)
    ERROR (import_export, "can not translate export of %s into wasm: the name is reserved", name);
  find_desc (g, item, &d);
  if (d.func_p) {
    out_export (g, name, 0, d.val);
  } else {
    out_export (g, name, 3, g->globals_num);
    out_global (g, FALSE, d.val);
  }
}

static void out_section (buf_t *out, int id, size_t els_num, buf_t *els) {
  size_t len = 1;

  if (els_num == 0) return;
  for (size_t n = els_num; n >= 0x80; n >>= 7) len++;
  out_byte (out, id);
  out_uint (out, len + VARR_LENGTH (uint8_t, els));
  out_uint (out, els_num);
  out_buf (out, els);
}

void MIR_module2wasm (MIR_context_t ctx, FILE *f, MIR_module_t m) {
  static const uint8_t magic[] = {0, 'a', 's', 'm', 1, 0, 0, 0};
  MIR_alloc_t alloc = MIR_get_alloc (ctx);
  struct wasm_gen gen, *g = &gen;
  buf_t *out, *temp;
  MIR_item_t item, prev;
  uint64_t end;

  memset (g, 0, sizeof (gen));
  g->ctx = ctx;
  HTAB_CREATE (desc_t, g->descs, alloc, 512, desc_hash, desc_eq, NULL);
  buf_t **bufs[] = {&g->types, &g->imports, &g->funcs, &g->globals, &g->exports, &g->code,
                    &g->data,  &g->body,    &g->locals, &out,       &temp};
  for (size_t i = 0; i < sizeof (bufs) / sizeof (bufs[0]); i++)
    VARR_CREATE (uint8_t, *bufs[i], alloc, 0);
  VARR_CREATE (size_t, g->type_starts, alloc, 0);
  VARR_CREATE (reg_desc_t, g->regs, alloc, 0);

  /* Imported funcs should have the first indexes: */
  for (item = DLIST_HEAD (MIR_item_t, m->items); item != NULL; item = DLIST_NEXT (MIR_item_t, item))
    if (item->item_type == MIR_func_item) add_called_imports (g, item->u.func);
  g->data_end = MIR2WASM_STACK_SIZE;
  for (prev = NULL, item = DLIST_HEAD (MIR_item_t, m->items); item != NULL;
       prev = item, item = DLIST_NEXT (MIR_item_t, item))
    if (item->item_type == MIR_func_item) {
      add_func (g, item);
    } else if (data_item_p (item)) {
      /* Unnamed data are placed right after the previous ones: */
      if (MIR_item_name (ctx, item) != NULL || prev == NULL || !data_item_p (prev))
        g->data_end = (g->data_end + 15) / 16 * 16;
      add_desc (g, item, FALSE, g->data_end, 0);
      g->data_end += data_item_size (g, item);
    }
  end = g->data_end;
  out_global (g, TRUE, MIR2WASM_STACK_SIZE);
  out_export (g, "memory", 2, 0);
  for (item = DLIST_HEAD (MIR_item_t, m->items); item != NULL; item = DLIST_NEXT (MIR_item_t, item))
    if (item->item_type == MIR_func_item || data_item_p (item)) {
      if (data_item_p (item)) out_data_item (g, item);
      if (item->export_p) export_item (g, item);
    }
  g->data_end = end; /* strings from the insns are placed after the data items */
  for (item = DLIST_HEAD (MIR_item_t, m->items); item != NULL; item = DLIST_NEXT (MIR_item_t, item))
    if (item->item_type == MIR_func_item) out_func (g, item->u.func);

  VARR_PUSH_ARR (uint8_t, out, magic, sizeof (magic));
  out_section (out, 1, VARR_LENGTH (size_t, g->type_starts), g->types);
  out_section (out, 2, g->imports_num, g->imports);
  out_section (out, 3, g->funcs_num - g->imports_num, g->funcs);
  out_byte (temp, 0x70); /* table of funcref */
  out_byte (temp, 0);    /* there is only minimum */
  out_uint (temp, (uint64_t) g->funcs_num + 1);
  out_section (out, 4, 1, temp);
  VARR_TRUNC (uint8_t, temp, 0);
  out_byte (temp, 4); /* 64-bit memory, there is only minimum */
  out_uint (temp, (g->data_end + WASM_PAGE_SIZE - 1) / WASM_PAGE_SIZE);
  out_section (out, 5, 1, temp);
  out_section (out, 6, g->globals_num, g->globals);
  out_section (out, 7, g->exports_num, g->exports);
  VARR_TRUNC (uint8_t, temp, 0);
  out_byte (temp, 0); /* active segment for the table */
  out_byte (temp, OP_I32_CONST);
  out_int (temp, 1);
  out_byte (temp, OP_END);
  out_uint (temp, g->funcs_num);
  for (uint32_t i = 0; i < g->funcs_num; i++) out_uint (temp, i);
  out_section (out, 9, 1, temp);
  out_section (out, 10, g->funcs_num - g->imports_num, g->code);
  out_section (out, 11, g->data_num, g->data);
  fwrite (VARR_ADDR (uint8_t, out), 1, VARR_LENGTH (uint8_t, out), f);

  VARR_DESTROY (reg_desc_t, g->regs);
  VARR_DESTROY (size_t, g->type_starts);
  for (size_t i = 0; i < sizeof (bufs) / sizeof (bufs[0]); i++) VARR_DESTROY (uint8_t, *bufs[i]);
  HTAB_DESTROY (desc_t, g->descs);
}

/* ------------------------- Small driver ------------------------- */
#if defined(MIR2WASM)

int main (int argc, const char *argv[]) {
  MIR_context_t ctx = MIR_init ();
  FILE *f = stdin;
  buf_t *input;

  if (argc > 2) {
    fprintf (stderr, "usage: %s < file or %s mir-file\n", argv[0], argv[0]);
    exit (1);
  }
  if (argc == 2 && (f = fopen (argv[1], "r")) == NULL) {
    perror (argv[1]);
    exit (1);
  }
  VARR_CREATE (uint8_t, input, MIR_get_alloc (ctx), 0);
  for (int c; (c = getc (f)) != EOF;) VARR_PUSH (uint8_t, input, (uint8_t) c);
  VARR_PUSH (uint8_t, input, 0);
  MIR_scan_string (ctx, (char *) VARR_ADDR (uint8_t, input));
  VARR_DESTROY (uint8_t, input);
  MIR_module2wasm (ctx, stdout, DLIST_TAIL (MIR_module_t, *MIR_get_module_list (ctx)));
  MIR_finish (ctx);
  return 0;
}
#endif
