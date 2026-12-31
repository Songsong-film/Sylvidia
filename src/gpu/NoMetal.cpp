#include "Backend.h"
namespace sy {
std::unique_ptr<Backend> makeMetalBackend(void*) { throw std::runtime_error("Metal is only available on macOS"); }
}
