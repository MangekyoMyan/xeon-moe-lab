#include "pair-failure.hpp"
#include <cassert>
#include <cstring>
#include <stdexcept>
#include <sys/wait.h>
#include <unistd.h>

int main() {
    int order=0;
    int rc=pair_failure::discard([&]{assert(order++==0);},[&]{
        assert(order++==1);
        throw std::runtime_error("test diagnostic sink");
    });
    assert(rc==-3 && order==2);
    rc=pair_failure::discard([&]{assert(order++==2);},[&]{assert(order++==3);});
    assert(rc==-3 && order==4);
    pid_t child=fork(); assert(child>=0);
    if(!child) {
        pair_failure::discard([]{throw 1;},[]{std::_Exit(61);});
        std::_Exit(62);
    }
    int status; assert(waitpid(child,&status,0)==child);
    assert(WIFEXITED(status) && WEXITSTATUS(status)==EXIT_FAILURE);
    std::puts("cleanup precedes report; throwing and successful reporters return -3; failed cleanup cannot reuse worker");
}
