#include <exception>
#include <iostream>
namespace ggm {
void exercise_receivers(bool);
}
int main() {
    try {
        ggm::exercise_receivers(false);
        ggm::exercise_receivers(true);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
