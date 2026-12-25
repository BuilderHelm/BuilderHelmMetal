// The steps of multi-head attention around its matrix products.
//
// Unless noted, each threadgroup is one 32-thread simdgroup. Head widths must be multiples of 32.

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
    const uint vectors = parameters.headWidth / 4;
    device const half4 *source = (device const half4 *)(
        input + row * parameters.inputRowStride + parameters.inputOffset + head * parameters.headWidth);
    device const float4 *weights = (device const float4 *)weight;
    device half *target = output + row * parameters.outputRowStride + head * parameters.outputHeadStride;

    float factor = 1;
    if (parameters.normalizes) {
        float squares = 0;
        for (uint i = lane; i < vectors; i += lanes) {
            const float4 value = float4(source[i]);
            squares += dot(value, value);
        }
        factor = rsqrt(simd_sum(squares) / parameters.headWidth + parameters.epsilon);
    }

    const uint halfVectors = vectors / 2;
    device const float2 *angles = rotation + (parameters.firstPosition + row) * halfVectors * 4;
    for (uint i = lane; i < vectors; i += lanes) {
        float4 value = float4(source[i]) * factor;
        if (parameters.normalizes) { value *= weights[i]; }
        if (parameters.rotates) {
            // The two halves of a head are the real and imaginary parts of headWidth / 2 numbers.
            const bool isReal = i < halfVectors;
            const uint other = isReal ? i + halfVectors : i - halfVectors;
            float4 partner = float4(source[other]) * factor;
            if (parameters.normalizes) { partner *= weights[other]; }
            device const float2 *angle = angles + (isReal ? i : other) * 4;
            const float4 cosine = float4(angle[0].x, angle[1].x, angle[2].x, angle[3].x);
            const float4 sine = float4(angle[0].y, angle[1].y, angle[2].y, angle[3].y);
            value = value * cosine + (isReal ? -partner : partner) * sine;
        }
        const uint stride = parameters.outputElementStride;
        if (stride == 1) {
            *(device half4 *)(target + i * 4) = half4(value);
        } else {
            for (uint k = 0; k < 4; ++k) { target[(i * 4 + k) * stride] = half(value[k]); }
        }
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

// Set for self-attention over one new token. `queries` then holds the whole projected row: the
// queries, keys and values of the token, next to each other. The kernel normalizes and rotates them
// itself and adds the key and value to the stored ones, which saves a pass over the data.
constant bool appends [[function_constant(0)]];

struct CachedAttentionParameters {
    uint heads;
    uint keyValueHeads;
    uint headWidth;
    uint keyCount;
    uint isCausal;
    uint firstPosition;
    uint normalizes;
    float epsilon;
};

// One lane's four elements of a head, normalized by the head's root mean square and rotated. Heads
// are at most 128 wide, so every lane has one vector at most.
static float4 preparedHead(
    device const half4 *source, device const float4 *weight, device const float2 *angles, uint vectors,
    float epsilon, uint lane)
{
    const float4 value = lane < vectors ? float4(source[lane]) : 0;
    const float factor = rsqrt(simd_sum(dot(value, value)) / (vectors * 4) + epsilon);
    if (lane >= vectors) { return 0; }
    // The two halves of a head are the real and imaginary parts of headWidth / 2 numbers.
    const uint halfVectors = vectors / 2;
    const bool isReal = lane < halfVectors;
    const uint other = isReal ? lane + halfVectors : lane - halfVectors;
    const float4 partner = float4(source[other]) * weight[other];
    device const float2 *angle = angles + min(lane, other) * 4;
    const float4 cosine = float4(angle[0].x, angle[1].x, angle[2].x, angle[3].x);
    const float4 sine = float4(angle[0].y, angle[1].y, angle[2].y, angle[3].y);
    return (value * weight[lane] * cosine + (isReal ? -partner : partner) * sine) * factor;
}

// Attention for a few queries over stored keys and values. Query heads share key heads in groups.
//
// Each threadgroup handles one query head and splits the keys between its simdgroups. Every lane
// covers four elements of a head, which must be 128 wide or less.
//
//   queries       rows x heads x headWidth               half, see `appends` for its other use
//   keys, values  keyCount x keyValueHeads x headWidth   half
//   output        rows x (heads * headWidth)             half
//   queryNorm     headWidth, unused unless normalizes    float
//   keyNorm       headWidth, unused unless appends       float
//   rotation      positions x headWidth / 2, the same    cosine and sine
kernel void cachedAttention(
    device const half4 *queries [[buffer(0)]],
    device half4 *keys [[buffer(1)]],
    device half4 *values [[buffer(2)]],
    device half4 *output [[buffer(3)]],
    device const float4 *queryNorm [[buffer(4)]],
    device const float4 *keyNorm [[buffer(5)]],
    device const float2 *rotation [[buffer(6)]],
    constant CachedAttentionParameters &parameters [[buffer(7)]],
    threadgroup float4 *sums [[threadgroup(0)]],
    threadgroup float2 *totals [[threadgroup(1)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint simdgroup [[simdgroup_index_in_threadgroup]],
    uint simdgroups [[simdgroups_per_threadgroup]])
{
    const uint head = group.x, row = group.y;
    const uint vectors = parameters.headWidth / 4;
    const uint keyHead = head * parameters.keyValueHeads / parameters.heads;
    const uint stride = parameters.keyValueHeads * vectors;
    const bool isActive = lane < vectors;
    // A causal row sees itself and everything before it.
    const uint position = parameters.firstPosition + row;
    const uint count = parameters.isCausal ? min(parameters.keyCount, position + 1) : parameters.keyCount;
    // The new key and value aren't in the stored ones yet when this kernel reads those.
    const uint storedCount = appends ? count - 1 : count;

    device const half4 *source = queries + (row * parameters.heads + head) * vectors;
    float scale = rsqrt(float(parameters.headWidth));
    float4 query = 0;
    half4 newKey = 0, newValue = 0;
    if (appends) {
        device const half4 *keySource = queries + (parameters.heads + keyHead) * vectors;
        device const float2 *angles = rotation + position * vectors * 2;
        query = preparedHead(source, queryNorm, angles, vectors, parameters.epsilon, lane);
        newKey = half4(preparedHead(keySource, keyNorm, angles, vectors, parameters.epsilon, lane));
        if (isActive) { newValue = keySource[stride + lane]; }
        // Several query heads share this key, and the first of them stores it.
        if (simdgroup == 0 && isActive && head * parameters.keyValueHeads % parameters.heads == 0) {
            const uint target = position * stride + keyHead * vectors + lane;
            keys[target] = newKey;
            values[target] = newValue;
        }
    } else {
        if (isActive) { query = float4(source[lane]); }
        if (parameters.normalizes) {
            scale *= rsqrt(simd_sum(dot(query, query)) / parameters.headWidth + parameters.epsilon);
            if (isActive) { query *= queryNorm[lane]; }
        }
    }
    query *= scale;

    // Softmax in one pass. Scores are taken relative to the largest so far, so that exp can't
    // overflow, and the sums are scaled down whenever a larger score turns up.
    float4 sum = 0;
    float total = 0, largest = -INFINITY;
    for (uint k = simdgroup; k < count; k += simdgroups) {
        half4 key = newKey, value = newValue;
        if (k < storedCount && isActive) {
            const uint index = k * stride + keyHead * vectors + lane;
            key = keys[index];
            value = values[index];
        }
        const float score = simd_sum(dot(query, float4(key)));
        if (score > largest) {
            const float reduction = exp(largest - score);
            sum *= reduction;
            total *= reduction;
            largest = score;
        }
        const float share = exp(score - largest);
        sum += share * float4(value);
        total += share;
    }

    sums[simdgroup * lanes + lane] = sum;
    if (lane == 0) { totals[simdgroup] = float2(total, largest); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0 && isActive) {
        for (uint i = 1; i < simdgroups; ++i) { largest = max(largest, totals[i].y); }
        sum = 0;
        total = 0;
        for (uint i = 0; i < simdgroups; ++i) {
            const float share = exp(totals[i].y - largest);
            sum += share * sums[i * lanes + lane];
            total += share * totals[i].x;
        }
        output[(row * parameters.heads + head) * vectors + lane] = half4(sum / total);
    }
}
