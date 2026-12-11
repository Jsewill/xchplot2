#pragma once

#include <thread>
#ifndef __cpp_lib_jthread
#include "common/thread.hpp"
#endif

namespace pos2gpu {
// The private group and worker headers use distinct reference thread types.
// Ordinary plotting uses pos2-chip's joining fallback on older libc++.
#ifdef __cpp_lib_jthread
using JoiningThread = std::jthread;
#else
using JoiningThread = ::thread;
#endif
}
