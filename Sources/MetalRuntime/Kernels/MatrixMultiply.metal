// Matrix products on Metal Performance Primitives' matmul2d, which runs on the GPU's neural
// accelerators where the chip has them. Products accumulate in float: integer weights would
// overflow half before they are scaled.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// Each threadgroup is two simdgroups that compute one tile of the output. Tiles exist in several
// heights, so that the caller can pick one that fits the number of rows. Keep the width and the
// heights in step with MatrixMultiply.swift.
constant int tileColumns = 32;

constexpr matmul2d_descriptor tileDescriptor(int tileRows) {
    return matmul2d_descriptor(
        tileRows, tileColumns, static_cast<int>(dynamic_extent),
        /* transpose_left */ false, /* transpose_right */ true);
}

struct MatrixMultiplyParameters {
    uint rows;
    uint columns;
    uint inner;
    uint hasBias;
    uint accumulates;
    float factor;
};

// value = input * transpose(weights) * scales + bias
// output = accumulates ? output + factor * value : factor * value
//
//   input    rows x inner       half
//   weights  columns x inner    half or int8, one row per output feature
//   scales   columns            float
//   bias     columns            float, read only when hasBias is set
//   output   rows x columns     half
template <typename Weight, int tileRows>
kernel void matrixMultiply(
    device half *inputData [[buffer(0)]],
    device Weight *weightData [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device const float *bias [[buffer(3)]],
    device half *output [[buffer(4)]],
    constant MatrixMultiplyParameters &parameters [[buffer(5)]],
    uint2 tile [[threadgroup_position_in_grid]])
{
    using Extents = dextents<int, 2>;
    const int rows = int(parameters.rows);
    const int columns = int(parameters.columns);
    const int inner = int(parameters.inner);

    // Tensor extents and offsets put the contiguous dimension first.
    auto input = tensor<device half, Extents, tensor_inline>(inputData, Extents(inner, rows));
    auto weights = tensor<device Weight, Extents, tensor_inline>(weightData, Extents(inner, columns));
    matmul2d<tileDescriptor(tileRows), execution_simdgroups<2>> multiply;

    const int firstRow = int(tile.y) * tileRows;
    const int firstColumn = int(tile.x) * tileColumns;
    auto inputTile = input.slice(0, firstRow);
    auto weightTile = weights.slice(0, firstColumn);
    auto product = multiply.template get_destination_cooperative_tensor<
        decltype(inputTile), decltype(weightTile), float>();
    multiply.run(inputTile, weightTile, product);

    #pragma clang loop unroll(full)
    for (ushort i = 0; i < product.get_capacity(); ++i) {
        if (!product.is_valid_element(i)) { continue; }
        const auto position = product.get_multidimensional_index(i);
        const int column = firstColumn + int(position[0]);
        const int row = firstRow + int(position[1]);
        if (row < rows && column < columns) {
            float value = product[i] * scales[column];
            if (parameters.hasBias) { value += bias[column]; }
            value *= parameters.factor;
            device half &target = output[row * columns + column];
            target = half(parameters.accumulates ? float(target) + value : value);
        }
    }
}

#define INSTANTIATE_MULTIPLY(name, weight, tileRows) \
    template [[host_name(name #tileRows)]] kernel void matrixMultiply<weight, tileRows>( \
        device half *, device weight *, device const float *, device const float *, device half *, \
        constant MatrixMultiplyParameters &, uint2);

#define INSTANTIATE_HEIGHT(tileRows) \
    INSTANTIATE_MULTIPLY("matrixMultiplyFloat16x", half, tileRows) \
    INSTANTIATE_MULTIPLY("matrixMultiplyInt8x", int8_t, tileRows)

INSTANTIATE_HEIGHT(32)
INSTANTIATE_HEIGHT(64)
INSTANTIATE_HEIGHT(96)

struct BatchedMultiplyParameters {
    uint rows;
    uint columns;
    uint inner;
    uint outputRowStride;
    uint outputBatchStride;
    float factor;
};

// output = left * transpose(right) * factor for each matrix of a batch. The strides place each
// element of the output, so the matrices of a batch can be written side by side.
//
//   left     batch x rows x inner       half
//   right    batch x columns x inner    half
template <typename OutputElement, int tileRows>
kernel void batchedMultiply(
    device half *leftData [[buffer(0)]],
    device half *rightData [[buffer(1)]],
    device OutputElement *output [[buffer(2)]],
    constant BatchedMultiplyParameters &parameters [[buffer(3)]],
    uint3 tile [[threadgroup_position_in_grid]])
{
    using Extents = dextents<int, 2>;
    const int rows = int(parameters.rows);
    const int columns = int(parameters.columns);
    const int inner = int(parameters.inner);

    auto left = tensor<device half, Extents, tensor_inline>(
        leftData + tile.z * parameters.rows * parameters.inner, Extents(inner, rows));
    auto right = tensor<device half, Extents, tensor_inline>(
        rightData + tile.z * parameters.columns * parameters.inner, Extents(inner, columns));
    matmul2d<tileDescriptor(tileRows), execution_simdgroups<2>> multiply;

    const int firstRow = int(tile.y) * tileRows;
    const int firstColumn = int(tile.x) * tileColumns;
    auto leftTile = left.slice(0, firstRow);
    auto rightTile = right.slice(0, firstColumn);
    auto product = multiply.template get_destination_cooperative_tensor<
        decltype(leftTile), decltype(rightTile), float>();
    multiply.run(leftTile, rightTile, product);

    device OutputElement *matrix = output + tile.z * parameters.outputBatchStride;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < product.get_capacity(); ++i) {
        if (!product.is_valid_element(i)) { continue; }
        const auto position = product.get_multidimensional_index(i);
        const int column = firstColumn + int(position[0]);
        const int row = firstRow + int(position[1]);
        if (row < rows && column < columns) {
            matrix[row * int(parameters.outputRowStride) + column] = OutputElement(product[i] * parameters.factor);
        }
    }
}

template [[host_name("batchedMultiplyFloat16")]] kernel void batchedMultiply<half, 32>(
    device half *, device half *, device half *, constant BatchedMultiplyParameters &, uint3);
template [[host_name("batchedMultiplyFloat32")]] kernel void batchedMultiply<float, 32>(
    device half *, device half *, device float *, constant BatchedMultiplyParameters &, uint3);
