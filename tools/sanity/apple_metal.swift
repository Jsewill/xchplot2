// Standalone Metal check for Apple Silicon, including Macs below the SYCL backend's SDK.
import Foundation
import Metal

struct CheckFailure: Error, CustomStringConvertible {
    let description: String
    init(_ message: String) { description = message }
}

func check(_ device: MTLDevice) throws {
    print("Metal device: \(device.name), unified memory: \(device.hasUnifiedMemory), recommended working set: \(device.recommendedMaxWorkingSetSize >> 20) MiB")
    let shader = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void write_ids(device ulong *output [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            output[i] = (ulong(i) << 32) | (i ^ 0xabcd1234u);
        }
        """
    let library = try device.makeLibrary(source: shader, options: nil)
    guard let function = library.makeFunction(name: "write_ids"),
          let queue = device.makeCommandQueue(),
          let command = queue.makeCommandBuffer(),
          let encoder = command.makeComputeCommandEncoder() else {
        throw CheckFailure("Metal could not set up the compute kernel.")
    }
    let pipeline = try device.makeComputePipelineState(function: function)
    let count = 256
    guard let buffer = device.makeBuffer(length: count * MemoryLayout<UInt64>.stride, options: .storageModeShared) else {
        throw CheckFailure("Metal could not allocate a 2 KiB shared result buffer.")
    }
    let values = buffer.contents().bindMemory(to: UInt64.self, capacity: count)
    values.initialize(repeating: 0, count: count)
    encoder.setComputePipelineState(pipeline)
    encoder.setBuffer(buffer, offset: 0, index: 0)
    encoder.dispatchThreads(MTLSize(width: count, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    if let error = command.error { throw error }
    for i in 0..<count {
        let expected = (UInt64(i) << 32) | UInt64(UInt32(i) ^ 0xabcd1234)
        guard values[i] == expected else { throw CheckFailure("Metal returned an unexpected value at index \(i).") }
    }
    print("PASS  Metal compute and shared-memory readback")
}

do {
    let devices = MTLCopyAllDevices()
    guard !devices.isEmpty else { throw CheckFailure("macOS reported no Metal device.") }
    for device in devices { try check(device) }
} catch {
    FileHandle.standardError.write(Data("FAIL  Metal hardware check: \(error)\n".utf8))
    exit(1)
}
