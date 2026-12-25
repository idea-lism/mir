/* Test of the MIR to wasm translator.  Usage: mir2wasm-test mir-file

   Unsupported MIR should be rejected.  Each exported func of the last module of the MIR file
   should give the same results in the MIR interpreter and as wasm.  The latter is executed by WAMR
   (WebAssembly Micro Runtime) which is optional: only the translation is tested if MIR2WASM_WAMR is
   not defined.  WAMR should be built with 64-bit memory support:

     cmake -S wamr -B build -DCMAKE_INSTALL_PREFIX=<dir> -DWAMR_BUILD_MEMORY64=1 \
           -DWAMR_BUILD_FAST_INTERP=0 -DWAMR_BUILD_AOT=0 -DWAMR_BUILD_SIMD=0 \
           -DWAMR_BUILD_LIBC_WASI=0 -DWAMR_BUILD_LIBC_BUILTIN=0
     cmake --build build && cmake --install build
*/

#include "../mir2wasm/mir2wasm.h"
#include <inttypes.h>
#include <setjmp.h>
#include <stdarg.h>
#include <string.h>

static jmp_buf error_env;

static void MIR_NO_RETURN test_error (MIR_error_type_t type MIR_UNUSED, const char *format, ...) {
  va_list ap;

  va_start (ap, format);
  vfprintf (stderr, format, ap);
  va_end (ap);
  fprintf (stderr, "\n");
  longjmp (error_env, 1);
}

/* Each module should be rejected without any output: */
static void test_rejects (void) {
  static const char *strs[] = {
    "m: module\nf: func\njret 0\nendfunc\nendmodule\n",
    "m: module\nf: func i64\nret 1\nendfunc\ne: expr f\nendmodule\n",
    ("m: module\nimport e\np1: proto i64:a\np2: proto d:a\nf: func\ncall p1, e, 1\n"
     "call p2, e, 1.0\nret\nendfunc\nendmodule\n"),
    "m: module\nexport memory\nmemory: func\nret\nendfunc\nendmodule\n",
    ("m1: module\nexport f\nf: func\nret\nendfunc\nendmodule\n"
     "m2: module\nexport f\nf: func\nret\nendfunc\nendmodule\n"),
    "m: module\nexport table\ntable: func\nret\nendfunc\nendmodule\n",
  };
  for (size_t i = 0; i < sizeof (strs) / sizeof (strs[0]); i++) {
    MIR_context_t ctx = MIR_init ();
    FILE *f = tmpfile ();

    MIR_scan_string (ctx, strs[i]);
    MIR_set_error_func (ctx, test_error);
    if (!setjmp (error_env)) {
      MIR_module2wasm (ctx, f, NULL);
      fprintf (stderr, "module was not rejected:\n%s", strs[i]);
      exit (1);
    }
    if (ftell (f) != 0) {
      fprintf (stderr, "rejected module has an output:\n%s", strs[i]);
      exit (1);
    }
    fclose (f);
  }
}

static void MIR_NO_RETURN fail (const char *what, const char *why) {
  fprintf (stderr, "mir2wasm-test: %s: %s\n", what, why);
  exit (1);
}

/* Return zero terminated contents of F and close it. */
static char *read_file (FILE *f, size_t *len) {
  char *buf;
  long size;

  if (fseek (f, 0, SEEK_END) != 0 || (size = ftell (f)) < 0) fail ("read", "can not get size");
  rewind (f);
  if ((buf = malloc ((size_t) size + 1)) == NULL) fail ("read", "no memory");
  *len = fread (buf, 1, (size_t) size, f);
  buf[*len] = 0;
  fclose (f);
  return buf;
}

static uint8_t *translate (MIR_context_t ctx, size_t *len) {
  FILE *f = tmpfile ();

  if (f == NULL) fail ("tmpfile", "can not create");
  MIR_module2wasm (ctx, f, NULL);
  return (uint8_t *) read_file (f, len);
}

static int32_t ext (int32_t a, double b, int64_t *p) { return a + (int32_t) b + (int32_t) *p; }

#if defined(MIR2WASM_WAMR)

#include <wasm_export.h>

#define MAX_RES 16

static int32_t wasm_ext (wasm_exec_env_t env, int32_t a, double b, int64_t p) {
  wasm_module_inst_t inst = wasm_runtime_get_module_inst (env);

  if (!wasm_runtime_validate_app_addr (inst, (uint64_t) p, 8)) return 0; /* it sets exception */
  return ext (a, b, wasm_runtime_addr_app_to_native (inst, (uint64_t) p));
}

static int same_p (MIR_type_t type, MIR_val_t *v, wasm_val_t *w) {
  switch (type) { /* compare bits of fp values */
  case MIR_T_F: return w->kind == WASM_F32 && memcmp (&v->f, &w->of.f32, sizeof (float)) == 0;
  case MIR_T_D: return w->kind == WASM_F64 && memcmp (&v->d, &w->of.f64, sizeof (double)) == 0;
  default: return w->kind == WASM_I64 && v->i == w->of.i64;
  }
}

/* WAMR can not provide the imported addresses and memory, so only validate the module.  */
static void test_imports (void) {
  char err[200];
  size_t len;
  uint8_t *code;
  MIR_context_t ctx = MIR_init ();

  MIR_scan_string (ctx,
                   "m: module\nimport d, f1, memory\nr: ref d, 4\nexport f\n"
                   "f: func i64\nlocal i64:a\nmov a, f1\nadd a, a, d\nret a\n"
                   "endfunc\nendmodule\n");
  code = translate (ctx, &len);
  MIR_finish (ctx);
  if (wasm_runtime_load (code, (uint32_t) len, err, sizeof (err)) == NULL) fail ("load", err);
}

/* The module should be already linked for the interpreter.  */
static int test_execution (MIR_context_t ctx, MIR_module_t m, uint8_t *code, size_t len) {
  static NativeSymbol natives[] = {{"ext", (void *) wasm_ext, "(iFI)i", NULL}};
  char err[200];
  wasm_module_t module;
  wasm_module_inst_t inst;
  wasm_exec_env_t env;
  wasm_global_inst_t data;
  int32_t *data_addr;
  int funcs_num = 0, failed_num = 0;

  if (!wasm_runtime_init () || !wasm_runtime_register_natives ("env", natives, 1))
    fail ("WAMR", "can not initialize");
  test_imports ();
  if ((module = wasm_runtime_load (code, (uint32_t) len, err, sizeof (err))) == NULL)
    fail ("load", err);
  if ((inst = wasm_runtime_instantiate (module, 1 << 18, 0, err, sizeof (err))) == NULL)
    fail ("instantiate", err);
  if ((env = wasm_runtime_create_exec_env (inst, 1 << 18)) == NULL)
    fail ("WAMR", "can not create env");
  for (MIR_item_t item = DLIST_HEAD (MIR_item_t, m->items); item != NULL;
       item = DLIST_NEXT (MIR_item_t, item)) {
    MIR_val_t res[MAX_RES];
    wasm_val_t wasm_res[MAX_RES];
    wasm_function_inst_t wasm_func;
    MIR_func_t func;

    if (item->item_type != MIR_func_item || !item->export_p) continue;
    func = item->u.func;
    if (func->nres > MAX_RES) fail (func->name, "too many results");
    if ((wasm_func = wasm_runtime_lookup_function (inst, func->name)) == NULL)
      fail (func->name, "it is not exported");
    funcs_num++;
    MIR_interp (ctx, item, res, 0);
    if (!wasm_runtime_call_wasm_a (env, wasm_func, func->nres, wasm_res, 0, NULL))
      fail (func->name, wasm_runtime_get_exception (inst));
    for (uint32_t i = 0; i < func->nres; i++)
      if (!same_p (func->res_types[i], &res[i], &wasm_res[i])) {
        fprintf (stderr, "%s: result %u: expected %" PRIx64 ", got %" PRIx64 "\n", func->name, i,
                 res[i].u, (uint64_t) wasm_res[i].of.i64);
        failed_num++;
      }
  }
  if (!wasm_runtime_get_export_global_inst (inst, "exported_data", &data))
    fail ("exported_data", "it is not exported");
  data_addr = wasm_runtime_addr_app_to_native (inst, *(uint64_t *) data.global_data);
  if (data_addr == NULL || *data_addr != 77) fail ("exported_data", "wrong value");
  wasm_runtime_destroy_exec_env (env);
  wasm_runtime_deinstantiate (inst);
  wasm_runtime_unload (module);
  wasm_runtime_destroy ();
  printf ("mir2wasm: %d funcs, %d wrong results\n", funcs_num, failed_num);
  return funcs_num == 0 || failed_num != 0;
}

#else

static int test_execution (MIR_context_t ctx MIR_UNUSED, MIR_module_t m MIR_UNUSED,
                           uint8_t *code MIR_UNUSED, size_t len) {
  printf ("mir2wasm: translated into %lu bytes, NOT EXECUTED as there is no WAMR\n",
          (unsigned long) len);
  return 0;
}
#endif

/* The tests are called only through MIR_interp.  Some targets can not make the interface for them
   as they return too many values.  */
static void set_interface (MIR_context_t ctx, MIR_item_t item) {
  if (item == NULL || !item->export_p || item->u.func->nres <= 2)
    MIR_set_interp_interface (ctx, item);
}

int main (int argc, const char *argv[]) {
  MIR_context_t ctx = MIR_init ();
  MIR_module_t m;
  FILE *f;
  char *text;
  uint8_t *code;
  size_t len;
  int res;

  if (argc != 2) fail ("usage", "mir2wasm-test mir-file");
  test_rejects ();
  if ((f = fopen (argv[1], "r")) == NULL) fail (argv[1], "can not open");
  text = read_file (f, &len);
  MIR_scan_string (ctx, text);
  free (text);
  m = DLIST_TAIL (MIR_module_t, *MIR_get_module_list (ctx));
  code = translate (ctx, &len);
  for (MIR_module_t m2 = DLIST_HEAD (MIR_module_t, *MIR_get_module_list (ctx)); m2 != NULL;
       m2 = DLIST_NEXT (MIR_module_t, m2))
    MIR_load_module (ctx, m2);
  MIR_load_external (ctx, "ext", ext);
  MIR_link (ctx, set_interface, NULL);
  res = test_execution (ctx, m, code, len);
  free (code);
  MIR_finish (ctx);
  return res;
}
