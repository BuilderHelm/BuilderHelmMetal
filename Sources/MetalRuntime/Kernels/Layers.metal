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
    device const half *source = input + row * width;
    float squares = 0;
    for (uint i = lane; i < width; i += lanes) {
        const float value = source[i];
        squares += value * value;
    }
    const float factor = rsqrt(simd_sum(squares) / width + parameters.epsilon);
    for (uint i = lane; i < width; i += lanes) {
        output[row * width + i] = half(weight[i] * float(source[i]) * factor);
    }
}

struct GateParameters {
    uint width;
};

static float silu(float value) { return value / (1 + exp(-value)); }

// Each input row holds two halves of `width` values, which are multiplied together after one of
// them passes through an activation.

// output = silu(first) * second
kernel void siluGate(
    device const half *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    constant GateParameters &parameters [[buffer(2)]],
    uint2 position [[thread_position_in_grid]])
{
    device const half *row = input + position.y * parameters.width * 2;
    const float value = silu(row[position.x]) * float(row[position.x + parameters.width]);
    output[position.y * parameters.width + position.x] = half(value);
}

// output = first * sigmoid(second)
kernel void sigmoidGate(
    device const half *input [[buffer(0)]],
    device half *output [[buffer(1)]],
    constant GateParameters &parameters [[buffer(2)]],
    uint2 position [[thread_position_in_grid]])
{
    device const half *row = input + position.y * parameters.width * 2;
    const float value = float(row[position.x]) / (1 + exp(-float(row[position.x + parameters.width])));
    output[position.y * parameters.width + position.x] = half(value);
}

// values = silu(values)
kernel void siluInPlace(
    device half *values [[buffer(0)]],
    constant GateParameters &parameters [[buffer(1)]],
    uint2 position [[thread_position_in_grid]])
{
    device half &value = values[position.y * parameters.width + position.x];
    value = half(silu(value));
}

// output[n] = the row of the weight matrix for tokens[n], scaled
template <typename Weight>
kernel void embed(
    device const int *tokens [[buffer(0)]],
    device const Weight *weights [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant GateParameters &parameters [[buffer(4)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint token = uint(tokens[position.y]);
    const float value = float(weights[token * parameters.width + position.x]) * scales[token];
    output[position.y * parameters.width + position.x] = half(value);
}

template [[host_name("embedFloat16")]] kernel void embed<half>(
    device const int *, device const half *, device const float *, device half *,
    constant GateParameters &, uint2);
template [[host_name("embedInt8")]] kernel void embed<char>(
    device const int *, device const char *, device const float *, device half *,
    constant GateParameters &, uint2);
