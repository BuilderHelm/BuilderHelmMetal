// output = input * transpose(weights), scaled per output column.
//
//   input    rows x inner       half
//   weights  columns x inner    half, int8 or int4: one row per output feature
//   scales   columns            float
//   output   rows x columns     half
//
// Uses Metal Performance Primitives' matmul2d, which runs on the GPU's neural accelerators where
// the chip has them. Products accumulate in float: integer weights would overflow half before
// they are scaled.

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

struct MatrixMultiplyParameters {
    uint rows;
    uint columns;
    uint inner;
};

// Each threadgroup computes one tile of the output. Keep in step with MatrixMultiply.swift.
constant int tileRows = 64;
constant int tileColumns = 32;

template <typename WeightElement, typename WeightStorage>
kernel void matrixMultiply(
    device half *inputData [[buffer(0)]],
    device WeightStorage *weightData [[buffer(1)]],
    device const float *scales [[buffer(2)]],
    device half *output [[buffer(3)]],
    constant MatrixMultiplyParameters &parameters [[buffer(4)]],
    uint2 tile [[threadgroup_position_in_grid]])
{
    using Extents = dextents<int, 2>;
    const int rows = int(parameters.rows);
    const int columns = int(parameters.columns);
    const int inner = int(parameters.inner);

    // Tensor extents and offsets put the contiguous dimension first.
    auto input = tensor<device half, Extents, tensor_inline>(inputData, Extents(inner, rows));
    auto weights = tensor<device WeightElement, Extents, tensor_inline>(weightData, Extents(inner, columns));

    constexpr auto descriptor = matmul2d_descriptor(
        tileRows, tileColumns, static_cast<int>(dynamic_extent),
        /* transpose_left */ false, /* transpose_right */ true);
    matmul2d<descriptor, execution_simdgroups<4>> multiply;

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
            output[row * columns + column] = half(product[i] * scales[column]);
        }
    }
}

template [[host_name("matrixMultiplyFloat16")]] kernel void matrixMultiply<half, half>(
    device half *, device half *, device const float *, device half *,
    constant MatrixMultiplyParameters &, uint2);
template [[host_name("matrixMultiplyInt8")]] kernel void matrixMultiply<int8_t, int8_t>(
    device half *, device int8_t *, device const float *, device half *,
    constant MatrixMultiplyParameters &, uint2);
template [[host_name("matrixMultiplyInt4")]] kernel void matrixMultiply<int4b_format, uchar>(
    device half *, device uchar *, device const float *, device half *,
    constant MatrixMultiplyParameters &, uint2);
