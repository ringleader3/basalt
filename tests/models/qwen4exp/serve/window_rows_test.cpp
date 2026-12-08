#include "models/qwen4exp/serve/window_rows.hpp"
#include <cstdio>

using Rows = basalt::models::qwen4exp::serve::WindowRows<4>;

int main() {
    Rows a, b;
    if (!a.append(0, 2, 90) || !a.append(2, 1, 44) || !b.append(1, 2, 90) || !b.append(3, 1, 44)) return 1;
    const int kept[] = {1, 1};
    const auto from_a = [&](int i) { return a.segments[i]; };
    if (!a.accepts(2, from_a, kept) || b.accepts(2, from_a, kept)) return 2;
    if (a.accepts(2, [&](int i) { return a.segments[1 - i]; }, kept)) return 3;
    Rows next;
    if (!next.append(0, 2, 92) || !next.append(2, 1, 45) || next.accepts(2, from_a, kept)) return 4;
    const int overkeep[] = {1, 2};
    if (a.accepts(2, from_a, overkeep) || a.append(2, 1, 45) || a.append(4, 2, 0)) return 5;
    std::puts("window rows: keep counts match only their ordered slot segments");
}
