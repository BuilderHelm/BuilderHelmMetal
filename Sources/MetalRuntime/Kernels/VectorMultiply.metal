// Matrix products for a few input rows, as when a decoder writes one token at a time.
//
// With so few rows the time goes into reading the weights, not into arithmetic, so matmul2d's
// tiles don't help. Each threadgroup is one 32-thread simdgroup that computes `rowsPerGroup`
// output features for all input rows, so the weights are read only once. Every thread covers 32
// consecutive columns at a time.
//
// The GPU takes about 4 microseconds to move from one kernel to the next, which adds up over the
// many small steps of a decoder. The normalization before a product and the gate after it are
// therefore part of this kernel.

#include <metal_stdlib>

using namespace metal;

constant uint lanes = 32;
constant uint chunk = 32;
constant uint chunkVectors = chunk / 4;
// Keep these two in step with VectorMultiply.swift.
constant uint rowsPerGroup = 4;
constant uint maximumRows = 8;

constant bool normalizes [[function_constant(0)]];
constant bool gates [[function_constant(1)]];
constant bool accumulates [[function_constant(2)]];
constant bool isSingleRow [[function_constant(3)]];

struct VectorMultiplyParameters {
    uint rows;
    uint columns;
    uint inner;
    float epsilon;
};

// Each weight format can read 32 consecutive weights, starting at element `first`. The weights are
// multiplied by the scale of their chunk and the scale of their row.
//
// `hasFixedCount` tells the compiler that every group computes `rowsPerGroup` features, so that it
// can unroll the loop over them. On an M5 that makes int2 faster and the larger formats slower.

struct Float16Weights {
    using Storage = half;
    using Scale = float;
    static constexpr constant bool hasFixedCount = false;
    static void read(device const half *weights, uint first, thread float4 *output) {
        device const half4 *source = (device const half4 *)(weights + first);
        for (uint i = 0; i < chunkVectors; ++i) { output[i] = float4(source[i]); }
    }
    static float chunkScale(device const float *, uint) { return 1; }
    static float rowScale(device const float *scales, uint row) { return scales[row]; }
};

struct Int8Weights {
    using Storage = char;
    using Scale = float;
    static constexpr constant bool hasFixedCount = false;
    static void read(device const char *weights, uint first, thread float4 *output) {
        device const char4 *source = (device const char4 *)(weights + first);
        for (uint i = 0; i < chunkVectors; ++i) { output[i] = float4(source[i]); }
    }
    static float chunkScale(device const float *, uint) { return 1; }
    static float rowScale(device const float *scales, uint row) { return scales[row]; }
};

// Two weights per byte, the first in the low four bits, and one scale for every 32 weights.
struct GroupedInt4Weights {
    using Storage = uchar;
    using Scale = half;
    static constexpr constant bool hasFixedCount = false;
    static void read(device const uchar *weights, uint first, thread float4 *output) {
        const uint4 packed = *(device const uint4 *)(weights + first / 2);
        for (uint i = 0; i < 4; ++i) {
            // Move each weight to the top of its byte, so that its sign ends up in the sign bit.
            const char4 low = as_type<char4>((packed[i] << 4) & 0xF0F0F0F0u) >> 4;
            const char4 high = as_type<char4>(packed[i] & 0xF0F0F0F0u) >> 4;
            output[i * 2] = float4(low.x, high.x, low.y, high.y);
            output[i * 2 + 1] = float4(low.z, high.z, low.w, high.w);
        }
    }
    static float chunkScale(device const half *scales, uint first) { return scales[first / chunk]; }
    static float rowScale(device const half *, uint) { return 1; }
};

// Four weights per byte, the first in the lowest bits. The codes 0 to 3 stand for -3, -1, 1 and 3.
struct Int2Weights {
    using Storage = uchar;
    using Scale = float;
    static constexpr constant bool hasFixedCount = true;
    static void read(device const uchar *weights, uint first, thread float4 *output) {
        const uint2 packed = *(device const uint2 *)(weights + first / 4);
        for (uint i = 0; i < chunkVectors; ++i) {
            const uint4 codes = uint4(packed[i / 4]) >> (i % 4 * 8 + uint4(0, 2, 4, 6));
            // The high bit of a code is the sign and the low bit picks the size.
            const bool4 isOdd = bool4(codes & 1), isPositive = bool4(codes & 2);
            output[i] = select(select(float4(-3), float4(-1), isOdd), select(float4(1), float4(3), isOdd), isPositive);
        }
    }
    static float chunkScale(device const float *, uint) { return 1; }
    static float rowScale(device const float *scales, uint row) { return scales[row]; }
};

// source = normalizes ? normWeight * input / rootMeanSquare(input) : input
// value = source * transpose(weights), scaled
// value = gates ? silu(first half of value) * second half : value
// output = accumulates ? output + value : value
//
//   input       rows x inner       half, inner a multiple of 32
//   weights     features x inner   features = gates ? 2 * columns : columns
//   output      rows x columns     half
//   normWeight  inner              float, unused unless normalizes
template <typename Weights>
kernel void vectorMultiply(
    device const half *input [[buffer(0)]],
    device const typename Weights::Storage *weights [[buffer(1)]],
    device const typename Weights::Scale *scales [[buffer(2)]],
    device half *output [[buffer(3)]],
    device const float4 *normWeight [[buffer(4)]],
    constant VectorMultiplyParameters &parameters [[buffer(5)]],
    uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint inner = parameters.inner, columns = parameters.columns;
    const uint firstRow = group.y * maximumRows;
    const uint rows = isSingleRow ? 1 : min(parameters.rows - firstRow, maximumRows);
    device const half4 *source = (device const half4 *)(input + firstRow * inner);

    // With a gate, features i and i + columns are computed together, as neighbors in `features`.
    const uint columnsPerGroup = gates ? rowsPerGroup / 2 : rowsPerGroup;
    const uint firstColumn = group.x * columnsPerGroup;
    uint features[rowsPerGroup];
    for (uint i = 0; i < rowsPerGroup; ++i) {
        features[i] = gates ? firstColumn + i / 2 + (i % 2) * columns : firstColumn + i;
    }
    const uint count = Weights::hasFixedCount
        ? rowsPerGroup : min(columnsPerGroup, columns - firstColumn) * (gates ? 2 : 1);

    float sums[maximumRows][rowsPerGroup] = {{0}};
    float squares[maximumRows] = {0};
    for (uint start = lane * chunk; start < inner; start += lanes * chunk) {
        float4 factors[chunkVectors];
        for (uint i = 0; i < chunkVectors; ++i) {
            factors[i] = normalizes ? normWeight[start / 4 + i] : 1;
        }
        for (uint row = 0; row < rows && normalizes; ++row) {
            for (uint i = 0; i < chunkVectors; ++i) {
                const float4 value = float4(source[(row * inner + start) / 4 + i]);
                squares[row] += dot(value, value);
            }
        }
        // One row fits in registers. More rows are read again for each output feature.
        if (isSingleRow) {
            for (uint i = 0; i < chunkVectors; ++i) { factors[i] *= float4(source[start / 4 + i]); }
        }
        for (uint i = 0; i < count; ++i) {
            const uint first = features[i] * inner + start;
            float4 chunkWeights[chunkVectors];
            Weights::read(weights, first, chunkWeights);
            for (uint k = 0; k < chunkVectors; ++k) { chunkWeights[k] *= factors[k]; }
            const float scale = Weights::chunkScale(scales, first);
            for (uint row = 0; row < rows; ++row) {
                float sum = 0;
                for (uint k = 0; k < chunkVectors; ++k) {
                    const float4 value = isSingleRow ? 1 : float4(source[(row * inner + start) / 4 + k]);
                    sum += dot(chunkWeights[k], value);
                }
                sums[row][i] += sum * scale;
            }
        }
    }

    for (uint row = 0; row < rows; ++row) {
        // The normalization is one factor for the whole row, so it can wait until here.
        const float factor = normalizes ? rsqrt(simd_sum(squares[row]) / inner + parameters.epsilon) : 1;
        float results[rowsPerGroup];
        for (uint i = 0; i < count; ++i) {
            results[i] = simd_sum(sums[row][i]) * factor * Weights::rowScale(scales, features[i]);
        }
        const uint step = gates ? 2 : 1;
        const uint i = lane * step;
        if (i < count) {
            float value = results[i];
            if (gates) { value = value / (1 + exp(-value)) * results[i + 1]; }
            device half &target = output[(firstRow + row) * columns + firstColumn + lane];
            target = half(accumulates ? float(target) + value : value);
        }
    }
}

template [[host_name("vectorMultiplyFloat16")]] kernel void vectorMultiply<Float16Weights>(
    device const half *, device const half *, device const float *, device half *, device const float4 *,
    constant VectorMultiplyParameters &, uint2, uint);
template [[host_name("vectorMultiplyInt8")]] kernel void vectorMultiply<Int8Weights>(
    device const half *, device const char *, device const float *, device half *, device const float4 *,
    constant VectorMultiplyParameters &, uint2, uint);
template [[host_name("vectorMultiplyInt4")]] kernel void vectorMultiply<GroupedInt4Weights>(
    device const half *, device const uchar *, device const half *, device half *, device const float4 *,
    constant VectorMultiplyParameters &, uint2, uint);
template [[host_name("vectorMultiplyInt2")]] kernel void vectorMultiply<Int2Weights>(
    device const half *, device const uchar *, device const float *, device half *, device const float4 *,
    constant VectorMultiplyParameters &, uint2, uint);
