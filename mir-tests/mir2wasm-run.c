/* Run a C program compiled into binary MIR as wasm by WAMR.  Usage: mir2wasm-run bmir-file ...

   Exit with the program code.  C library functions used by the C tests are implemented by the host
   ones.  WAMR can not provide host data and addresses of host functions, so programs using them
   can not be run.  See mir2wasm-test.c about building WAMR.  */

#define _GNU_SOURCE
#include "../mir2wasm/mir2wasm.h"
#include <ctype.h>
#include <inttypes.h>
#include <math.h>
#include <string.h>
#include <wasm_export.h>

#define STACK_SIZE (1 << 23)
#define HEAP_SIZE (1 << 24)

static void MIR_NO_RETURN fail (const char *why) {
  fflush (stdout);
  fprintf (stderr, "mir2wasm-run: %s\n", why);
  exit (1);
}

/* Return host address of LEN bytes at wasm ADDR.  */
static void *mem (wasm_exec_env_t env, uint64_t addr, uint64_t len) {
  wasm_module_inst_t inst = wasm_runtime_get_module_inst (env);

  if (!wasm_runtime_validate_app_addr (inst, addr, len)) fail ("wrong address in a C library call");
  return wasm_runtime_addr_app_to_native (inst, addr);
}

static char *str (wasm_exec_env_t env, uint64_t addr) { return mem (env, addr, 1); }

static uint64_t double_bits (double d) {
  uint64_t u;
  memcpy (&u, &d, sizeof (u));
  return u;
}

static double bits_double (uint64_t u) {
  double d;
  memcpy (&d, &u, sizeof (d));
  return d;
}

/* Return allocated string formatted by wasm FMT and variable args at wasm address ARGS.  */
static char *format (wasm_exec_env_t env, uint64_t fmt, uint64_t args, size_t *len) {
  char *res;
  FILE *f = open_memstream (&res, len);

#define ARG() (args += 8, *(uint64_t *) mem (env, args - 8, 8))
  for (const char *s = str (env, fmt); *s != '\0'; s++) {
    char spec[100] = "%";
    int n = 1, size = 4; /* size of integer arg */

    if (*s != '%') {
      putc (*s, f);
      continue;
    }
    for (s++; strchr ("-+ #0123456789.*hlLqjzt", *s) != NULL; s++) {
      if (*s == '\0' || n > 50) fail ("wrong printf format");
      if (*s == '*')
        n += snprintf (spec + n, sizeof (spec) - (size_t) n, "%d", (int) ARG ());
      else if (*s == 'h')
        size /= 2;
      else if (strchr ("lqjzt", *s) != NULL)
        size = 8;
      else if (*s != 'L')
        spec[n++] = *s;
    }
    if (strchr ("diouxX", *s) != NULL) {
      int shift = 64 - 8 * size;
      uint64_t v = ARG () << shift;
      snprintf (spec + n, sizeof (spec) - (size_t) n, "ll%c", *s);
      fprintf (f, spec, *s == 'd' || *s == 'i' ? (uint64_t) ((int64_t) v >> shift) : v >> shift);
      continue;
    }
    snprintf (spec + n, sizeof (spec) - (size_t) n, "%c", *s);
    switch (*s) {
    case '%': putc ('%', f); break;
    case 'c': fprintf (f, spec, (int) ARG ()); break;
    case 'p': fprintf (f, spec, (void *) ARG ()); break;
    case 's': fprintf (f, spec, str (env, ARG ())); break;
    default:
      if (strchr ("aAeEfFgG", *s) == NULL) fail ("unsupported printf format");
      fprintf (f, spec, bits_double (ARG ()));
    }
  }
#undef ARG
  fclose (f);
  return res;
}

static uint64_t format_str (wasm_exec_env_t env, uint64_t to, uint64_t size, uint64_t fmt,
                            uint64_t args) {
  size_t len, n;
  char *s = format (env, fmt, args, &len);

  if (size != 0) {
    n = len < size ? len : size - 1;
    memcpy (mem (env, to, n + 1), s, n);
    str (env, to)[n] = '\0';
  }
  free (s);
  return len;
}

static uint64_t print (wasm_exec_env_t env, uint64_t fmt, uint64_t args) {
  size_t len;
  char *s = format (env, fmt, args, &len);

  fwrite (s, 1, len, stdout);
  free (s);
  return len;
}

static uint64_t find_char (wasm_exec_env_t env, uint64_t s, int c) {
  char *start = str (env, s), *res = strchr (start, c);
  return res == NULL ? 0 : s + (uint64_t) (res - start);
}

/* In the following macros A is an array of args.  The result is placed into the first element.  */
#define FUNCS                                                                             \
  F (abort, (abort (), 0))                                                                \
  F (exit, (exit ((int) a[0]), 0))                                                        \
  F (printf, print (env, a[0], a[1]))                                                     \
  F (sprintf, format_str (env, a[0], UINT32_MAX, a[1], a[2]))                             \
  F (snprintf, format_str (env, a[0], a[1], a[2], a[3]))                                  \
  F (puts, (uint64_t) puts (str (env, a[0])))                                             \
  F (putchar, (uint64_t) putchar ((int) a[0]))                                            \
  F (malloc, wasm_runtime_module_malloc (wasm_runtime_get_module_inst (env), a[0], NULL)) \
  F (free, (wasm_runtime_module_free (wasm_runtime_get_module_inst (env), a[0]), 0))      \
  F (memcpy, (memcpy (mem (env, a[0], a[2]), mem (env, a[1], a[2]), a[2]), a[0]))         \
  F (memmove, (memmove (mem (env, a[0], a[2]), mem (env, a[1], a[2]), a[2]), a[0]))       \
  F (memset, (memset (mem (env, a[0], a[2]), (int) a[1], a[2]), a[0]))                    \
  F (memcmp, (uint64_t) memcmp (mem (env, a[0], a[2]), mem (env, a[1], a[2]), a[2]))      \
  F (strcmp, (uint64_t) strcmp (str (env, a[0]), str (env, a[1])))                        \
  F (strncmp, (uint64_t) strncmp (str (env, a[0]), str (env, a[1]), a[2]))                \
  F (strcpy, (strcpy (str (env, a[0]), str (env, a[1])), a[0]))                           \
  F (strlen, strlen (str (env, a[0])))                                                    \
  F (strchr, find_char (env, a[0], (int) a[1]))                                           \
  F (isprint, (uint64_t) isprint ((int) a[0]))                                            \
  F (abs, (uint64_t) abs ((int) a[0]))                                                    \
  F (fabs, double_bits (fabs (bits_double (a[0]))))                                       \
  F (floor, double_bits (floor (bits_double (a[0]))))                                     \
  F (pow, double_bits (pow (bits_double (a[0]), bits_double (a[1]))))                     \
  F (__nan, 0x7fc00000) /* float nan in macOS math.h */

#define F(name, res) \
  static void wasm_##name (wasm_exec_env_t env MIR_UNUSED, uint64_t *a) { a[0] = (res); }
FUNCS
#undef F

int main (int argc, const char *argv[]) {
#define F(name, res) {#name, (void *) wasm_##name, NULL, NULL},
  static NativeSymbol natives[] = {FUNCS};
#undef F
  char err[200];
  uint32_t params[3] = {0, 0, 0}; /* argc and argv */
  MIR_context_t ctx = MIR_init ();
  FILE *f;
  uint8_t *code;
  long len;
  wasm_module_t module;
  wasm_module_inst_t inst;
  wasm_exec_env_t env;
  wasm_function_inst_t func;

  for (int i = 1; i < argc; i++) {
    if ((f = fopen (argv[i], "rb")) == NULL) fail ("can not open bmir file");
    MIR_read (ctx, f);
    fclose (f);
  }
  for (MIR_module_t m = DLIST_HEAD (MIR_module_t, *MIR_get_module_list (ctx)); m != NULL;
       m = DLIST_NEXT (MIR_module_t, m))
    for (MIR_item_t item = DLIST_HEAD (MIR_item_t, m->items); item != NULL;
         item = DLIST_NEXT (MIR_item_t, item))
      if (item->item_type == MIR_func_item && strcmp (item->u.func->name, "main") == 0)
        item->export_p = TRUE;
  if ((f = tmpfile ()) == NULL) fail ("can not create a temporary file");
  MIR_module2wasm (ctx, f, NULL);
  MIR_finish (ctx);
  if ((len = ftell (f)) < 0 || (code = malloc ((size_t) len)) == NULL) fail ("no memory");
  rewind (f);
  if (fread (code, 1, (size_t) len, f) != (size_t) len) fail ("can not read wasm");
  fclose (f);
  if (!wasm_runtime_init ()
      || !wasm_runtime_register_natives_raw ("env", natives,
                                             sizeof (natives) / sizeof (natives[0])))
    fail ("can not initialize WAMR");
  wasm_runtime_set_log_level (WASM_LOG_LEVEL_ERROR); /* no warnings about unknown imports */
  if ((module = wasm_runtime_load (code, (uint32_t) len, err, sizeof (err))) == NULL) fail (err);
  if ((inst = wasm_runtime_instantiate (module, STACK_SIZE, HEAP_SIZE, err, sizeof (err))) == NULL)
    fail (err);
  if ((env = wasm_runtime_create_exec_env (inst, STACK_SIZE)) == NULL) fail ("no memory");
  if ((func = wasm_runtime_lookup_function (inst, "main")) == NULL) fail ("no main");
  if (!wasm_runtime_call_wasm (env, func, wasm_func_get_param_count (func, inst) == 0 ? 0 : 3,
                               params))
    fail (wasm_runtime_get_exception (inst));
  exit (wasm_func_get_result_count (func, inst) == 0 ? 0 : (int) params[0]);
}
