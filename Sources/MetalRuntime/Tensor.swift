import Accelerate
import Foundation
import Metal

/// How one tensor element is stored.
package enum ElementType: String, CaseIterable, Decodable, Sendable {
    case float32, float16, int32, int8
    /// Signed, two elements per byte, with the lower-indexed element in the low four bits.
    case int4
    /// Four elements per byte, lowest index first. The codes 0 to 3 stand for -3, -1, 1 and 3.
    case int2

    package var bitWidth: Int {
        switch self {
        case .float32, .int32: 32
        case .float16: 16
        case .int8: 8
        case .int4: 4
        case .int2: 2
        }
    }
}

/// A dense, row-major view of GPU memory. The last dimension is contiguous.
package struct Tensor: @unchecked Sendable {
    // Unchecked: a tensor describes memory but does not synchronise access to it. Callers must
    // not touch the contents while a command that uses them is running.
    package let buffer: any MTLBuffer
    package let byteOffset: Int
    package let shape: [Int]
    package let elementType: ElementType

    package var elementCount: Int { shape.reduce(1, *) }
    package var byteCount: Int { elementCount * elementType.bitWidth / 8 }

    package init(buffer: any MTLBuffer, byteOffset: Int = 0, shape: [Int], elementType: ElementType) throws {
        let byteCount = try Self.byteCount(shape: shape, elementType: elementType)
        let alignment = max(1, elementType.bitWidth / 8)
        guard byteOffset >= 0, byteOffset.isMultiple(of: alignment), byteOffset <= buffer.length,
              byteCount <= buffer.length - byteOffset
        else {
            throw MetalRuntimeError.invalidShape(
                "\(shape) \(elementType) at byte \(byteOffset) does not fit a \(buffer.length)-byte buffer")
        }
        self.buffer = buffer
        self.byteOffset = byteOffset
        self.shape = shape
        self.elementType = elementType
    }

    /// The bytes a tensor needs, or an error if the shape can't be stored.
    fileprivate static func byteCount(shape: [Int], elementType: ElementType) throws -> Int {
        guard let rowLength = shape.last, shape.allSatisfy({ $0 > 0 }) else {
            throw MetalRuntimeError.invalidShape("dimensions must be positive, got \(shape)")
        }
        guard (rowLength % 8 * elementType.bitWidth).isMultiple(of: 8) else {
            throw MetalRuntimeError.invalidShape("\(elementType) rows must fill whole bytes, got \(shape)")
        }
        let bits = try shape.reduce(elementType.bitWidth) { bits, dimension in
            let (product, overflow) = bits.multipliedReportingOverflow(by: dimension)
            guard !overflow else { throw MetalRuntimeError.invalidShape("\(shape) is too large") }
            return product
        }
        return bits / 8
    }
}

extension MetalContext {
    /// Allocates a tensor in memory shared by the CPU and GPU. The contents are undefined.
    package func makeTensor(shape: [Int], elementType: ElementType) throws -> Tensor {
        let byteCount = try Tensor.byteCount(shape: shape, elementType: elementType)
        guard byteCount <= device.maxBufferLength,
              let buffer = device.makeBuffer(length: byteCount, options: .storageModeShared)
        else { throw MetalRuntimeError.allocationFailed(byteCount: byteCount) }
        return try Tensor(buffer: buffer, shape: shape, elementType: elementType)
    }

    /// Allocates a tensor and copies `values` into it.
    package func makeTensor<Value: BitwiseCopyable>(
        shape: [Int], elementType: ElementType, values: [Value]
    ) throws -> Tensor {
        let tensor = try makeTensor(shape: shape, elementType: elementType)
        let byteCount = values.count * MemoryLayout<Value>.stride
        guard byteCount == tensor.byteCount else {
            throw MetalRuntimeError.invalidShape(
                "\(shape) \(elementType) needs \(tensor.byteCount) bytes, got \(byteCount)")
        }
        // Not `values.withUnsafeBytes`: in optimized builds, Swift 6.3 lets a closure that ends in this copy
        // overwrite the register that reports errors, and the caller then crashes on an error nobody threw.
        tensor.buffer.contents().copyMemory(from: values, byteCount: byteCount)
        return tensor
    }
}

extension Tensor {
    /// The same memory seen as another shape, starting `offset` elements in. It must fit in this tensor.
    package func view(_ shape: [Int], offset: Int = 0) throws -> Tensor {
        let start = offset * elementType.bitWidth
        let view = try Tensor(
            buffer: buffer, byteOffset: byteOffset + start / 8, shape: shape, elementType: elementType)
        guard offset >= 0, start.isMultiple(of: 8), start / 8 + view.byteCount <= byteCount else {
            throw MetalRuntimeError.invalidShape("\(shape) at \(offset) does not fit in \(self.shape)")
        }
        return view
    }

    func require(_ elementType: ElementType) throws {
        guard self.elementType == elementType else {
            throw MetalRuntimeError.invalidShape("expected \(elementType), got \(self.elementType)")
        }
    }

    func require(shape: [Int]) throws {
        guard self.shape == shape else {
            throw MetalRuntimeError.invalidShape("expected \(shape), got \(self.shape)")
        }
    }

    func require(_ elementType: ElementType, shape: [Int]) throws {
        try require(elementType)
        try require(shape: shape)
    }

    /// Fills a float16 tensor with `values`, rounded to the nearest float16.
    package func store(_ values: [Float]) throws {
        try require(.float16)
        guard values.count == elementCount else {
            throw MetalRuntimeError.invalidShape("\(shape) can't hold \(values.count) values")
        }
        values.withUnsafeBufferPointer { values in
            var source = vImage_Buffer(
                data: UnsafeMutablePointer(mutating: values.baseAddress!), height: 1,
                width: vImagePixelCount(values.count), rowBytes: values.count * MemoryLayout<Float>.stride)
            var target = vImage_Buffer(
                data: buffer.contents() + byteOffset, height: 1, width: source.width, rowBytes: byteCount)
            _ = vImageConvert_PlanarFtoPlanar16F(&source, &target, vImage_Flags(kvImageNoFlags))
        }
    }

    /// Copies the contents out as `Value`, whose size must match the element type.
    package func values<Value: BitwiseCopyable>(as type: Value.Type = Value.self) -> [Value] {
        precondition(byteCount.isMultiple(of: MemoryLayout<Value>.stride))
        let start = buffer.contents().advanced(by: byteOffset).assumingMemoryBound(to: Value.self)
        return Array(UnsafeBufferPointer(start: start, count: byteCount / MemoryLayout<Value>.stride))
    }
}
