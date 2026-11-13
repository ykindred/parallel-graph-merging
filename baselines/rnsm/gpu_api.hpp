#pragma once
#include <cstdint>
void rn_init();
void rn_prepare(const char *, const char *, unsigned, unsigned, unsigned, unsigned, unsigned);
void rn_self(unsigned *);
void rn_cross(const unsigned *, const unsigned *, unsigned, const unsigned *, const unsigned *,
              unsigned, unsigned *, float *, bool);
void rn_release();
