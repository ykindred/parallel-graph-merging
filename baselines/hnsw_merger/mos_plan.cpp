#include "mos_plan.hpp"
#include "../rnsm/mos_plan.hpp"

hm::Edges hm::mos_plan(unsigned shards, const std::string &matrix, unsigned degree,
                       unsigned diameter) {
    return official_plan(shards, matrix, degree, diameter);
}
