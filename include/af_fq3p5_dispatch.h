#pragma once
#include "af_decode_dispatch.h"

namespace nc {

inline bool af_fq3p5_decode(int tp, int rows) {
    return tp == 2 && AfDecodeDispatch::active() && rows >= 1 && rows <= 32;
}

} // namespace nc
