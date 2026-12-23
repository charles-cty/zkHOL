#ifndef HOLTRACE_DICT_H
#define HOLTRACE_DICT_H

#include <stdint.h>
#include <stdlib.h>

// Each tool supplies str, str_hash and str_eq for its own string storage.
// A hash selects the first slot. Only an exact comparison can match a key.
typedef struct {
  str key;
  uint64_t value_plus_one; // Zero marks an empty slot. IDs and arities start at zero.
} dict_entry;

typedef struct {
  dict_entry *entries;
  size_t capacity,used;
} dict;

static dict_entry *dict_slot(dict *d,str key)
{
  size_t mask = d->capacity-1;
  for (size_t i = (size_t)str_hash(key) & mask;;i = (i+1) & mask) {
    dict_entry *entry = &d->entries[i];
    if (!entry->value_plus_one || str_eq(entry->key,key)) return entry;
  }
}

static num dict_lookup(dict *d,str key)
{
  if (!d->used) return -1;
  uint64_t value = dict_slot(d,key)->value_plus_one;
  return value ? (num)(value-1) : -1;
}

static void dict_add(dict *d,str key,num value)
{
  if (value < 0) abort();
  if (d->used >= d->capacity/2) {
    dict_entry *old = d->entries;
    size_t cap = d->capacity;
    if (cap > SIZE_MAX/2/sizeof(dict_entry)) abort();
    d->capacity = cap ? 2*cap : 16;
    d->entries = calloc(d->capacity,sizeof(dict_entry));
    if (!d->entries) abort();
    for (size_t i = 0;i < cap;++i)
      if (old[i].value_plus_one)
        *dict_slot(d,old[i].key) = old[i];
    free(old);
  }
  dict_entry *entry = dict_slot(d,key);
  if (!entry->value_plus_one) ++d->used;
  entry->key = key;
  entry->value_plus_one = (uint64_t)value+1;
}

#endif
