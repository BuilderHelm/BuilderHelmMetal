#include <metal_stdlib>

using namespace metal;

// Trivial work that gets an idle GPU going. See GPUWaker.
kernel void wake(device uint *values [[buffer(0)]], uint index [[thread_position_in_grid]]) {
    values[index] += index;
}
