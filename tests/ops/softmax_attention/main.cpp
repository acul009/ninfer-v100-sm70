#include "core/platform.h"
#include "causal/fixture.h"

void add_plain_attention_cases(ninfer::test::OpSuite&);
void add_context_attention_cases(ninfer::test::OpSuite&);

int main(int argc, char** argv) {
    ninfer::test::OpSuite suite;
#if !NINFER_TARGET_V100
    ninfer::test::causal_attention::add_cases(suite);
#endif
    add_plain_attention_cases(suite);
#if !NINFER_TARGET_V100
    add_context_attention_cases(suite);
#endif
    return suite.main(argc, argv);
}
