/* Build (Linux):  cargo build --release -p verbex-ffi
 *                 cc demo.c -I../include -L../../../target/release -lverbex_c -o demo
 *                 LD_LIBRARY_PATH=../../../target/release ./demo model.vbx
 * Prints the extraction result for a sample invoice; exits non-zero on error. */
#include <stdio.h>
#include <string.h>
#include "verbex.h"

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s MODEL.vbx\n", argv[0]);
        return 2;
    }
    char *err = NULL;
    VerbexExtractor *ex = verbex_extractor_open(argv[1], &err);
    if (!ex) {
        fprintf(stderr, "load failed: %s\n", err);
        verbex_string_free(err);
        return 1;
    }
    const char *text = "Invoice from ACME Corp, total $1,234.50 due 2024-03-12.";
    const char *schema = "{\"type\":\"object\",\"properties\":{"
                         "\"vendor\":{\"type\":\"string\"},\"total\":{\"type\":\"number\"}}}";
    char *json = verbex_extract(ex, (const uint8_t *)text, strlen(text), schema, &err);
    if (!json) {
        fprintf(stderr, "extract failed: %s\n", err);
        verbex_string_free(err);
        verbex_extractor_free(ex);
        return 1;
    }
    printf("verbex %s\n%s\n", verbex_engine_version(), json);
    verbex_string_free(json);
    verbex_extractor_free(ex);
    return 0;
}
