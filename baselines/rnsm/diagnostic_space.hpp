#pragma once
#include "../../src/diagnostics.hpp"
#include "hnswlib.h"
#ifdef GGM_FORMAL_DIAGNOSTICS
class RnsmDiagnosticSpace final : public hnswlib::L2Space {
    hnswlib::DISTFUNC<float> original_;
    void *param_;
    static float measure(const void *p, const void *q, const void *ctx) {
        const auto *s = static_cast<const RnsmDiagnosticSpace *>(ctx);
        GGM_SCORES(1);
        return s->original_(p, q, s->param_);
    }

  public:
    explicit RnsmDiagnosticSpace(size_t dim)
        : hnswlib::L2Space(dim), original_(hnswlib::L2Space::get_dist_func()),
          param_(hnswlib::L2Space::get_dist_func_param()) {}
    hnswlib::DISTFUNC<float> get_dist_func() override {
        return measure;
    }
    void *get_dist_func_param() override {
        return this;
    }
};
#else
using RnsmDiagnosticSpace = hnswlib::L2Space;
#endif
