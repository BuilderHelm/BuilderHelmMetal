// Normalization, activations and embedding lookup.
//
// Kernels that take [[thread_index_in_simdgroup]] run as one 32-thread simdgroup per threadgroup.

#include <metal_stdlib>

using namespace metal;

constant uint lanes = 32;

struct NormParameters {
    uint width;
    float epsilon;
};

// output = weight * input / rootMeanSquare(input), for each row.
kernel void rootMeanSquareNorm(
    device const half *input [[buffer(0)]],
    device const float *weight [[buffer(1)]],
    device half *output [[buffer(2)]],
    constant NormParameters &parameters [[buffer(3)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint width = parameters.width;
    device const half4 *source = (device const half4 *)(input + row * width);
    device const float4 *weights = (device const float4 *)weight;
    device half4 *target = (device half4 *)(output + row * width);
    const uint vectors = width / 4;
    float squares = 0;
    for (uint i = lane; i < vectors; i += lanes) {
        const float4 value = float4(source[i]);
        squares += dot(value, value);
    }
    const float factor = rsqrt(simd_sum(squares) / width + parameters.epsilon);
    for (uint i = lane; i < vectors; i += lanes) {
        target[i] = half4(weights[i] * float4(source[i]) * factor);
    }
}

struct WidthParameters {
    uint width;
};

static float4 silu(float4 value) { return value / (1 + exp(-value)); }

// Each input row holds two halves of `width` values, which are multiplied together after one of
// them passes through an activation. Each thread handles four values.

// output = silu(first) * second
kernel void siluGate(
    device const half4 *input [[buffer(0)]],
    device half4 *output [[buffer(1)]],
    constant WidthParameters &parameters [[buffer(2)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint vectors = parameters.width / 4;
    device const half4 *row = input + position.y * vectors * 2;
    output[position.y * vectors + position.x] =
        half4(silu(float4(row[position.x])) * float4(row[position.x + vectors]));
}

// output = first * sigmoid(second)
kernel void sigmoidGate(
    device const half4 *input [[buffer(0)]],
    device half4 *output [[buffer(1)]],
    constant WidthParameters &parameters [[buffer(2)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint vectors = parameters.width / 4;
    device const half4 *row = input + position.y * vectors * 2;
    output[position.y * vectors + position.x] =
        half4(float4(row[position.x]) / (1 + exp(-float4(row[position.x + vectors]))));
}

// values = silu(values)
kernel void siluInPlace(
    device half4 *values [[buffer(0)]],
    constant WidthParameters &parameters [[buffer(1)]],
    uint2 position [[thread_position_in_grid]])
{
    device half4 &value = values[position.y * (parameters.width / 4) + position.x];
    value = half4(silu(float4(value)));
}

// output[n] = the row of the weight matrix for tokens[n], scaled
template <typename Weight>
kernel void embed(
    device const int *tokens [[buffer(0)]],
    device const Weight *weights [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant WidthParameters &parameters [[buffer(4)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint token = uint(tokens[position.y]);
    const float value = float(weights[token * parameters.width + position.x]) * scales[token];
    output[position.y * parameters.width + position.x] = half(value);
}

template [[host_name("embedFloat16")]] kernel void embed<half>(
    device const int *, device const half *, device const float *, device half *,
    constant WidthParameters &, uint2);
template [[host_name("embedInt8")]] kernel void embed<char>(
    device const int *, device const char *, device const float *, device half *,
    constant WidthParameters &, uint2);
