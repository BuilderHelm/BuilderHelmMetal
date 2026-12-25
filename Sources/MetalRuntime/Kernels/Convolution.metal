// Convolutions over activations whose channels are contiguous. Frames outside the input count as zero.

#include <metal_stdlib>

using namespace metal;

struct Convolution2DParameters {
    uint height;
    uint width;
    uint channels;
};

constant int kernelSize2D = 3;

// A 3 x 3 convolution with stride 2 from one channel to many, followed by SiLU.
//
//   input    height x width                                  half
//   weights  3 x 3 x channels                                float
//   output   ceil(height / 2) x ceil(width / 2) x channels   half
kernel void convolveSingleChannel(
    device const half *input [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant Convolution2DParameters &parameters [[buffer(4)]],
    uint3 position [[thread_position_in_grid]])
{
    const int height = int(parameters.height), width = int(parameters.width);
    const uint channel = position.x;
    float sum = bias[channel];
    for (int y = 0; y < kernelSize2D; ++y) {
        const int row = int(position.z) * 2 + y - 1;
        if (row < 0 || row >= height) { continue; }
        for (int x = 0; x < kernelSize2D; ++x) {
            const int column = int(position.y) * 2 + x - 1;
            if (column < 0 || column >= width) { continue; }
            sum += float(input[row * width + column])
                * weights[(uint(y * kernelSize2D + x)) * parameters.channels + channel];
        }
    }
    const uint outputWidth = (parameters.width + 1) / 2;
    output[(position.z * outputWidth + position.y) * parameters.channels + channel] = half(sum / (1 + exp(-sum)));
}

// A 3 x 3 convolution with stride 2 on each channel separately.
//
//   input    height x width x channels                       half
//   weights  3 x 3 x channels                                float
//   output   ceil(height / 2) x ceil(width / 2) x channels   half
kernel void convolveDepthwise2D(
    device const half *input [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant Convolution2DParameters &parameters [[buffer(4)]],
    uint3 position [[thread_position_in_grid]])
{
    const int height = int(parameters.height), width = int(parameters.width);
    const uint channel = position.x;
    float sum = bias[channel];
    for (int y = 0; y < kernelSize2D; ++y) {
        const int row = int(position.z) * 2 + y - 1;
        if (row < 0 || row >= height) { continue; }
        for (int x = 0; x < kernelSize2D; ++x) {
            const int column = int(position.y) * 2 + x - 1;
            if (column < 0 || column >= width) { continue; }
            sum += float(input[uint(row * width + column) * parameters.channels + channel])
                * weights[(uint(y * kernelSize2D + x)) * parameters.channels + channel];
        }
    }
    const uint outputWidth = (parameters.width + 1) / 2;
    output[(position.z * outputWidth + position.y) * parameters.channels + channel] = half(sum);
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
    device const half *input [[buffer(0)]],
    device const float *weights [[buffer(1)]],
    device const float *bias [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant Convolution1DParameters &parameters [[buffer(4)]],
    uint2 position [[thread_position_in_grid]])
{
    const uint channel = position.x;
    float sum = bias[channel];
    for (uint k = 0; k < parameters.kernelSize; ++k) {
        const int frame = int(position.y) + int(k) - int(parameters.kernelSize / 2);
        if (frame < 0 || frame >= int(parameters.frames)) { continue; }
        sum += float(input[uint(frame) * parameters.channels + channel]) * weights[k * parameters.channels + channel];
    }
    output[position.y * parameters.channels + channel] = half(sum / (1 + exp(-sum)));
}
