/* Read back, from INSIDE the R process that fits, which OpenBLAS kernel that process loaded.  (PSVR_STATUS.md 22.2.2)
 *
 * Why a shim: openblas_get_corename() returns a char*, which .C/.Call cannot fetch from a foreign symbol; and a
 * separate probe process (or a fresh dlopen of the same file) shares the CPU and the environment with R but is not the
 * process whose kernel selection is being reported (the same CPU model has been seen to load different kernels in
 * different VMs).
 *
 * Primitive: read the exact libopenblas path from /proc/self/maps, then dlopen(path, RTLD_NOLOAD | RTLD_NOW). With
 * RTLD_NOLOAD this returns a handle to the mapping ALREADY loaded in this process if and only if it is loaded, and NULL
 * otherwise: that is precisely "the copy R loaded" versus "a fresh copy". (RTLD_DEFAULT can miss an object loaded with
 * local scope, which is how R loads its BLAS.)
 *
 * THIS SHIM MUST NOT LINK ANY BLAS. It is built with PKG_LIBS=-ldl and nothing else (fit_r.R checks the NEEDED list of the
 * built object and compares /proc/self/maps before and after dyn.load): linking libopenblas could make dyn.load map a
 * second copy and contaminate the very measurement the shim exists to make.
 *
 * Returns a character vector c(path, corename, config) or c("ERROR", message).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <R.h>
#include <Rinternals.h>

static SEXP err(const char *what, const char *detail) {
    char buf[2048];
    snprintf(buf, sizeof buf, "%s%s%s", what, detail ? ": " : "", detail ? detail : "");
    SEXP r = PROTECT(allocVector(STRSXP, 2));
    SET_STRING_ELT(r, 0, mkChar("ERROR"));
    SET_STRING_ELT(r, 1, mkChar(buf));
    UNPROTECT(1);
    return r;
}

SEXP psvr_blas_readback(void) {
    FILE *fh = fopen("/proc/self/maps", "r");
    if (!fh) return err("cannot open /proc/self/maps", strerror(errno));
    char line[4096], path[4096];
    path[0] = 0;
    while (fgets(line, sizeof line, fh)) {
        char *p = strchr(line, '/');                 /* the path column starts at the first '/' */
        if (!p) continue;
        p[strcspn(p, "\n")] = 0;
        char *base = strrchr(p, '/');
        base = base ? base + 1 : p;
        if (strstr(base, "openblas")) { snprintf(path, sizeof path, "%s", p); break; }
    }
    fclose(fh);
    if (!path[0]) return err("no mapping whose file name contains 'openblas' in this process's /proc/self/maps", NULL);

    void *h = dlopen(path, RTLD_NOLOAD | RTLD_NOW);
    if (!h) return err("dlopen(RTLD_NOLOAD) returned NULL for the mapped path (not loaded as such, or not resolvable)", dlerror());
    const char *(*corename)(void) = (const char *(*)(void)) dlsym(h, "openblas_get_corename");
    const char *(*config)(void)   = (const char *(*)(void)) dlsym(h, "openblas_get_config");
    if (!corename) { SEXP r = err("openblas_get_corename not found in the loaded object", dlerror()); dlclose(h); return r; }
    SEXP r = PROTECT(allocVector(STRSXP, 3));
    SET_STRING_ELT(r, 0, mkChar(path));
    SET_STRING_ELT(r, 1, mkChar(corename()));
    SET_STRING_ELT(r, 2, mkChar(config ? config() : "(openblas_get_config not found)"));
    dlclose(h);                                      /* drops the reference NOLOAD took; the library stays loaded for R */
    UNPROTECT(1);
    return r;
}
