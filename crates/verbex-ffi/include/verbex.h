/*
 * verbex C API - deterministic, hallucination-free text-to-JSON extraction.
 *
 * Link against the `verbex_c` library built from crates/verbex-ffi
 * (verbex_c.dll / libverbex_c.so / libverbex_c.dylib, or the static library).
 *
 * Ownership: every char* returned by this API is owned by the caller and must
 * be released with verbex_string_free(). Extractors are released with
 * verbex_extractor_free(). One extractor may be used from many threads.
 *
 * Errors: functions taking `char **err` return NULL on failure and, when `err`
 * is not NULL, store a message there that the caller frees with
 * verbex_string_free(). On success *err is set to NULL.
 *
 * Example:
 *   char *err = NULL;
 *   VerbexExtractor *ex = verbex_extractor_open("verbex-base.vbx", &err);
 *   const char *text = "Invoice total: $1,234.50";
 *   char *json = verbex_extract(ex, (const uint8_t *)text, strlen(text),
 *       "{\"type\":\"object\",\"properties\":{\"total\":{\"type\":\"number\"}}}", &err);
 *   puts(json);  // {"data":{"total":1234.5},"provenance":[...],...}
 *   verbex_string_free(json);
 *   verbex_extractor_free(ex);
 */
#ifndef VERBEX_H
#define VERBEX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct VerbexExtractor VerbexExtractor;

/* Load a model from memory (bytes are copied). */
VerbexExtractor *verbex_extractor_new(const uint8_t *model, size_t len, char **err);

/* Load a model from a UTF-8 file path. */
VerbexExtractor *verbex_extractor_open(const char *path, char **err);

/* Extract from `text_len` bytes of UTF-8 text with a NUL-terminated JSON Schema.
 * Returns the result as JSON:
 *   {"data":{...},"provenance":[{"path","start","end","text"}],
 *    "warnings":[...],"output_hash":"<sha256>","run_id":"<sha256>"}
 * `data` uses sorted keys and exact decimals; output_hash is identical on every
 * platform for the same model, schema and text. */
char *verbex_extract(const VerbexExtractor *ex, const uint8_t *text, size_t text_len,
                     const char *schema_json, char **err);

/* SHA-256 of the loaded model file (lowercase hex). Caller frees. */
char *verbex_model_hash(const VerbexExtractor *ex);

void verbex_string_free(char *s);
void verbex_extractor_free(VerbexExtractor *ex);

/* Engine version, e.g. "0.2.0" (static; do not free). */
const char *verbex_engine_version(void);

#ifdef __cplusplus
}
#endif

#endif /* VERBEX_H */
