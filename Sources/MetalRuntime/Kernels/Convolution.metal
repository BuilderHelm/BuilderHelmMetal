// Convolutions over activations whose channels are contiguous. Frames outside the input count as zero.
// Each thread handles four channels, so channel counts must be multiples of 4.

#include <metal_stdlib>

using namespace metal;

struct Convolution2DParameters {
    uint height;
    uint width;
    uint channels;
};

constant int kernelSize2D = 3;

// Two 3 x 3 convolutions with stride 2: from one channel to many, followed by SiLU, and then on each
// channel separately.
//
// The result of the first is four times as large as the output, and writing it to memory and
// reading it back would take most of the time. Each threadgroup therefore handles a few channels
// of a block of output positions, and keeps the first result for them in its own memory.
//
//   input         height x width                                  half
//   firstWeights  3 x 3 x channels                                float
//   weights       3 x 3 x channels                                float
//   output        ceil(height / 4) x ceil(width / 4) x channels   half

// Output positions of a block, and channels in units of 4. Keep these in step with Convolution.swift.
constant uint blockChannels = 4;
constant int blockRows = 8;
constant int blockColumns = 8;
constant int middleRows = blockRows * 2 + 1;
constant int middleColumns = blockColumns * 2 + 1;

kernel void convolveInput(
    device const half *input [[buffer(0)]],
    device const float4 *firstWeights [[buffer(1)]],
    device const float4 *firstBias [[buffer(2)]],
    device const float4 *weights [[buffer(3)]],
    device const float4 *bias [[buffer(4)]],
    device half4 *output [[buffer(5)]],
    constant Convolution2DParameters &parameters [[buffer(6)]],
    threadgroup float4 *middle [[threadgroup(0)]],
    uint3 group [[threadgroup_position_in_grid]],
    uint index [[thread_index_in_threadgroup]],
    uint3 groupSize [[threads_per_threadgroup]])
{
    const int height = int(parameters.height), width = int(parameters.width);
    const int middleHeight = (height + 1) / 2, middleWidth = (width + 1) / 2;
    const int outputHeight = (middleHeight + 1) / 2, outputWidth = (middleWidth + 1) / 2;
    const uint vectors = parameters.channels / 4, firstChannel = group.x * blockChannels;
    const uint channels = min(blockChannels, vectors - firstChannel);
    const int firstRow = int(group.z) * blockRows, firstColumn = int(group.y) * blockColumns;
    const int threads = int(groupSize.x);

    // The first convolution, for the positions that the block needs. Those outside stay zero.
    for (int i = int(index); i < middleRows * middleColumns; i += threads) {
        const int row = firstRow * 2 - 1 + i / middleColumns, column = firstColumn * 2 - 1 + i % middleColumns;
        const bool isInside = row >= 0 && row < middleHeight && column >= 0 && column < middleWidth;
        float patch[kernelSize2D * kernelSize2D];
        for (int k = 0; k < kernelSize2D * kernelSize2D; ++k) {
            const int inputRow = row * 2 + k / kernelSize2D - 1, inputColumn = column * 2 + k % kernelSize2D - 1;
            const bool exists = inputRow >= 0 && inputRow < height && inputColumn >= 0 && inputColumn < width;
            patch[k] = exists ? float(input[inputRow * width + inputColumn]) : 0;
        }
        for (uint c = 0; c < channels; ++c) {
            float4 value = firstBias[firstChannel + c];
            for (int k = 0; k < kernelSize2D * kernelSize2D; ++k) {
                value += patch[k] * firstWeights[uint(k) * vectors + firstChannel + c];
            }
            middle[uint(i) * blockChannels + c] = isInside ? value / (1 + exp(-value)) : 0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int i = int(index); i < blockRows * blockColumns; i += threads) {
        const int blockRow = i / blockColumns, blockColumn = i % blockColumns;
        const int row = firstRow + blockRow, column = firstColumn + blockColumn;
        if (row >= outputHeight || column >= outputWidth) { continue; }
        for (uint c = 0; c < channels; ++c) {
            float4 sum = bias[firstChannel + c];
            for (int k = 0; k < kernelSize2D * kernelSize2D; ++k) {
                const int source = (blockRow * 2 + k / kernelSize2D) * middleColumns + blockColumn * 2 + k % kernelSize2D;
                sum += middle[uint(source) * blockChannels + c] * weights[uint(k) * vectors + firstChannel + c];
            }
            output[uint(row * outputWidth + column) * vectors + firstChannel + c] = half4(sum);
        }
    }
}

// A 3 x 3 convolution with stride 2 on each channel separately.
//
//   input    height x width x channels                       half
//   weights  3 x 3 x channels                                float
//   output   ceil(height / 2) x ceil(width / 2) x channels   half
kernel void convolveDepthwise2D(
    device const half4 *input [[buffer(0)]],
    device const float4 *weights [[buffer(1)]],
    device const float4 *bias [[buffer(2)]],
    device half4 *output [[buffer(3)]],
    constant Convolution2DParameters &parameters [[buffer(4)]],
    uint3 position [[thread_position_in_grid]])
{
    const int height = int(parameters.height), width = int(parameters.width);
    const uint channel = position.x, vectors = parameters.channels / 4;
    float4 sum = bias[channel];
    for (int y = 0; y < kernelSize2D; ++y) {
        const int row = int(position.z) * 2 + y - 1;
        if (row < 0 || row >= height) { continue; }
        for (int x = 0; x < kernelSize2D; ++x) {
            const int column = int(position.y) * 2 + x - 1;
            if (column < 0 || column >= width) { continue; }
            sum += float4(input[uint(row * width + column) * vectors + channel])
                * weights[(uint(y * kernelSize2D + x)) * vectors + channel];
        }
    }
    const uint outputWidth = (parameters.width + 1) / 2;
    output[(position.z * outputWidth + position.y) * vectors + channel] = half4(sum);
}

struct Convolution1DParameters {
    uint frames;
    uint channels;
    uint kernelSize;
};

// A centered convolution over frames on each channel separately, followed by SiLU.
//
//   input    frames x channels        half
//   weights  kernelSize x channels    float
//   output   frames x channels        half
kernel void convolveDepthwise1D(
    device const half4 *input [[buffer(0)]],
    device const float4 *weights [[buffer(1)]],
    device const float4 *bias [[buffer(2)]],
    device half4 *output [[buffer(3)]],
    constant Convolution1DParameters &parameters [[buffer(4)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint channel = position.x, vectors = parameters.channels / 4;
    float4 sum = bias[channel];
    for (uint k = 0; k < parameters.kernelSize; ++k) {
        const int frame = int(position.y) + int(k) - int(parameters.kernelSize / 2);
        if (frame < 0 || frame >= int(parameters.frames)) { continue; }
        sum += float4(input[uint(frame) * vectors + channel]) * weights[k * vectors + channel];
    }
    output[position.y * vectors + channel] = half4(sum / (1 + exp(-sum)));
}
