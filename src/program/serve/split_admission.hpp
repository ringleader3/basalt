#pragma once
#include <string_view>

namespace basalt::program::serve {
// Classify only host-side admission work. The normal parser still validates the request and its context.
inline bool split_match_query(std::string_view line) {
    return line.starts_with("PMATCH ") && line.size() > 7 && line.find_first_not_of("0123456789", 7) == line.npos;
}
inline bool split_text_request(std::string_view line) {
    if (!line.starts_with("BGEN ")) return false;
    line.remove_prefix(5);
    while (!line.empty()) {
        const auto space = line.find(' ');
        const auto word = line.substr(0, space);
        if (!word.empty() && word.find_first_not_of("0123456789,@#+") != word.npos) {
            const auto eq = word.find('=');
            if (eq == word.npos || eq + 1 == word.size()) return false;
            const auto name = word.substr(0, eq);
            if (name != "more" && name != "temperature" && name != "top_p" && name != "top_k" && name != "min_p" &&
                name != "seed" && name != "relax" && name != "penalty_repeat" && name != "penalty_present" &&
                name != "penalty_freq" && name != "penalty_last_n") return false;
            if (word.find_first_not_of("0123456789.+-eE", eq + 1) != word.npos) return false;
        }
        if (space == line.npos) break;
        line.remove_prefix(space + 1);
    }
    return true;
}
}  // namespace basalt::program::serve
