// Picking the most likely token. These kernels run as one threadgroup.

#include <metal_stdlib>

using namespace metal;

constant uint lanes = 32;
// Keep the comment in TokenChoice.swift in step.
constant uint candidatesPerSimdgroup = 4;

// output = the index of the largest `value` of all threads, or the lowest if several are equal.
// `scratch` holds one element for each simdgroup.
static void writeLargest(
    float value, uint index, device int *output, threadgroup float2 *scratch,
    uint simdgroup, uint simdgroups, uint lane)
{
    const float largest = simd_max(value);
    // Indices stay far below 2^24, so float holds them exactly.
    const uint first = simd_min(value == largest ? index : UINT_MAX);
    if (lane == 0) { scratch[simdgroup] = float2(largest, first); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0 && lane == 0) {
        float2 best = scratch[0];
        for (uint i = 1; i < simdgroups; ++i) {
            const float2 other = scratch[i];
            if (other.x > best.x || (other.x == best.x && other.y < best.y)) { best = other; }
        }
        output[0] = int(best.y);
    }
}

// The largest of the values that one thread looks at, and its index.
static float largestOfThread(device const half *values, uint count, uint thread_index, uint threads, thread uint &index)
{
    float best = -INFINITY;
    index = thread_index;
    for (uint i = thread_index; i < count; i += threads) {
        if (float(values[i]) > best) {
            best = values[i];
            index = i;
        }
    }
    return best;
}

struct TokenChoiceParameters {
    uint count;
    uint width;
};

// output = the index of the largest of `count` values
kernel void indexOfLargest(
    device const half *values [[buffer(0)]],
    device int *output [[buffer(1)]],
    constant TokenChoiceParameters &parameters [[buffer(2)]],
    threadgroup float2 *scratch [[threadgroup(0)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    uint index;
    const float value = largestOfThread(values, parameters.count, thread_index, threads, index);
    writeLargest(value, index, output, scratch, simdgroup, simdgroups, lane);
}

// The same for the exact values of input * transpose(weights) * scales, given rough ones. Each
// simdgroup calculates the exact values of its best few candidates only.
//
//   roughValues  count           half
//   input        width           half
//   inputWeight  width           float, multiplied with the input
//   weights      count x width   char
//   scales       count           float
kernel void indexOfLargestProduct(
    device const half *roughValues [[buffer(0)]],
    device const half4 *input [[buffer(1)]],
    device const float4 *inputWeight [[buffer(2)]],
    device const char4 *weights [[buffer(3)]],
    device const float *scales [[buffer(4)]],
    device int *output [[buffer(5)]],
    constant TokenChoiceParameters &parameters [[buffer(6)]],
    threadgroup float2 *scratch [[threadgroup(0)]],
    uint thread_index [[thread_index_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint vectors = parameters.width / 4;
    uint candidate;
    float roughValue = largestOfThread(roughValues, parameters.count, thread_index, threads, candidate);
    float best = -INFINITY;
    uint bestIndex = UINT_MAX;
    for (uint n = 0; n < candidatesPerSimdgroup; ++n) {
        const float largest = simd_max(roughValue);
        if (largest == -INFINITY) { break; }
        const uint index = simd_min(roughValue == largest ? candidate : UINT_MAX);
        if (index == candidate) { roughValue = -INFINITY; }

        device const char4 *row = weights + index * vectors;
        float sum = 0;
        for (uint i = lane; i < vectors; i += lanes) {
            sum += dot(float4(row[i]), inputWeight[i] * float4(input[i]));
        }
        const float value = simd_sum(sum) * scales[index];
        if (value > best || (value == best && index < bestIndex)) {
            best = value;
            bestIndex = index;
        }
    }
    writeLargest(best, bestIndex, output, scratch, simdgroup, simdgroups, lane);
}
