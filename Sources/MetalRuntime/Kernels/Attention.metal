// The steps of multi-head attention around its matrix products.
//
// Each threadgroup is one 32-thread simdgroup. Head widths must be multiples of 32.

#include <metal_stdlib>

using namespace metal;

constant uint lanes = 32;

struct SplitHeadsParameters {
    uint heads;
    uint headWidth;
    uint inputOffset;
    uint inputRowStride;
    uint outputRowStride;
    uint outputHeadStride;
    uint outputElementStride;
    uint firstPosition;
    uint normalizes;
    uint rotates;
    float epsilon;
};

// Copies one of the projections in each input row into separate heads. Optionally normalizes each
// head by its root mean square and applies rotary position embedding.
//
//   rotation  positions x headWidth / 2    cosine and sine
kernel void splitHeads(
    device const half *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device const float2 *rotation [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant SplitHeadsParameters &parameters [[buffer(4)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = group.x, row = group.y;
    const uint width = parameters.headWidth;
    device const half *source =
        input + row * parameters.inputRowStride + parameters.inputOffset + head * width;
    device half *target = output + row * parameters.outputRowStride + head * parameters.outputHeadStride;

    float factor = 1;
    if (parameters.normalizes) {
        float squares = 0;
        for (uint i = lane; i < width; i += lanes) {
            const float value = source[i];
            squares += value * value;
        }
        factor = rsqrt(simd_sum(squares) / width + parameters.epsilon);
    }

    const uint halfWidth = width / 2;
    device const float2 *angles = rotation + (parameters.firstPosition + row) * halfWidth;
    for (uint i = lane; i < width; i += lanes) {
        float value = float(source[i]) * factor;
        if (parameters.normalizes) { value *= weight[i]; }
        if (parameters.rotates) {
            // The two halves of a head are the real and imaginary parts of halfWidth numbers.
            const bool isReal = i < halfWidth;
            const uint other = isReal ? i + halfWidth : i - halfWidth;
            float partner = float(source[other]) * factor;
            if (parameters.normalizes) { partner *= weight[other]; }
            const float2 angle = angles[isReal ? i : other];
            value = isReal ? value * angle.x - partner * angle.y : value * angle.x + partner * angle.y;
        }
        target[i * parameters.outputElementStride] = half(value);
    }
}

struct SoftmaxParameters {
    uint width;
};

kernel void softmax(
    device const float *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    constant SoftmaxParameters &parameters [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = parameters.width;
    device const float *source = input + row * width;
    float largest = -INFINITY;
    for (uint i = lane; i < width; i += lanes) { largest = max(largest, source[i]); }
    largest = simd_max(largest);
    float sum = 0;
    for (uint i = lane; i < width; i += lanes) { sum += exp(source[i] - largest); }
    const float factor = 1 / simd_sum(sum);
    for (uint i = lane; i < width; i += lanes) {
        output[row * width + i] = half(exp(source[i] - largest) * factor);
    }
}

struct CachedAttentionParameters {
    uint heads;
    uint keyValueHeads;
    uint headWidth;
    uint keyCount;
    uint isCausal;
    uint firstPosition;
};

// Keep in step with CachedAttention.maximumKeys.
constant uint maximumKeys = 1024;

// Attention for a few queries over stored keys and values. Query heads share key heads in groups.
//
//   queries       rows x heads x headWidth               half
//   keys, values  keyCount x keyValueHeads x headWidth   half
//   output        rows x (heads * headWidth)             half
kernel void cachedAttention(
    device const half *queries [[buffer(0)]],
    device const half *keys [[buffer(1)]],
    device const half *values [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant CachedAttentionParameters &parameters [[buffer(4)]],
    threadgroup float *scores [[threadgroup(0)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint head = group.x, row = group.y;
    const uint width = parameters.headWidth;
    const uint keyHead = head * parameters.keyValueHeads / parameters.heads;
    const uint stride = parameters.keyValueHeads * width;
    // A causal row sees itself and everything before it.
    const uint count = parameters.isCausal
        ? min(parameters.keyCount, parameters.firstPosition + row + 1) : parameters.keyCount;
    device const half *query = queries + (row * parameters.heads + head) * width;
    const float scale = rsqrt(float(width));

    float largest = -INFINITY;
    for (uint k = lane; k < count; k += lanes) {
        device const half *key = keys + k * stride + keyHead * width;
        float sum = 0;
        for (uint i = 0; i < width; ++i) { sum += float(query[i]) * float(key[i]); }
        scores[k] = sum * scale;
        largest = max(largest, scores[k]);
    }
    largest = simd_max(largest);
    float sum = 0;
    for (uint k = lane; k < count; k += lanes) {
        scores[k] = exp(scores[k] - largest);
        sum += scores[k];
    }
    const float factor = 1 / simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = lane; i < width; i += lanes) {
        float value = 0;
        for (uint k = 0; k < count; ++k) {
            value += scores[k] * float(values[k * stride + keyHead * width + i]);
        }
        output[(row * parameters.heads + head) * width + i] = half(value * factor);
    }
}
