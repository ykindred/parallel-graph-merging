#pragma once
#include "ggm/merge.hpp"
#include <stdexcept>
#include <string_view>
inline ggm::Nomination parse_nomination(std::string_view s) {
    if (s == "none")
        return ggm::Nomination::none;
    if (s == "all")
        return ggm::Nomination::all_edges;
    if (s == "cross")
        return ggm::Nomination::cross_only;
    if (s == "new")
        return ggm::Nomination::new_only;
    throw std::invalid_argument("expected nomination rule all, cross or new");
}
inline ggm::SourceSharing parse_sharing(std::string_view s) {
    if (s == "default")
        return ggm::SourceSharing::graph_default;
    if (s == "suffix")
        return ggm::SourceSharing::native_suffix;
    if (s == "nearest")
        return ggm::SourceSharing::nearest;
    throw std::invalid_argument("expected source selection default, suffix or nearest");
}
